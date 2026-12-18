"""Optional, authenticated one-predecessor membership partitions.

Tokens describe disjoint leaves of the retained merge forest (the common
refinement); composite parents name token sets. They never enter coordinate
identity or assignment revision hashes. No ancestry is inferred from labels.
"""

import copy
import json
import os
import shutil
from pathlib import Path

import numpy as np

from .source import close_array, hash_file, hash_json

DIRECTORY = '_phy_parent_history'
TOKENS = DIRECTORY + '/tokens.npy'
CATALOG = DIRECTORY + '/catalog.json'
MAX_CATALOG = 16777216
MAX_ATOMS = 65535


def _json(path, value):
    path.write_text(json.dumps(value, sort_keys=True) + '\n')


def _round_lineage(unit_ids, events):
    """Retain this round's merges; imported restores start current-round leaves.

    Source ancestry is an opaque boundary here, even when it was inspectable in
    the previous GUI. Imported token masks still define exact row membership.
    """
    from .curation import _flatten_parent_nodes

    active = {int(unit): (int(unit), -1, None) for unit in unit_ids}
    local = {(-1, int(unit)): node for unit, node in active.items()}
    for index, event in enumerate(events):
        operation = event['operation']
        if operation == 'merge':
            parts = tuple(active.pop(parent) for parent in event['parents'])
            active[event['target']] = (event['target'], index, parts)
        elif operation == 'threshold_split':
            active.pop(event['parent'])
            active.update({child: (child, index, None) for child in event['children']})
        elif operation == 'restore_parents':
            target = active.pop(event['target'])
            if event['version'] == 5:
                # Imported components are opaque at this round boundary, but
                # restores of locally created merges retain their local tree.
                # Aliases keep historical node IDs, as the runtime does.
                parts = [
                    local.get((ref['event_index'], ref['unit']), (child, index, None))
                    for child, ref in zip(
                        event['children'], event['parent_references'], strict=True
                    )
                ]
            else:
                parts = target[2]
                if event['version'] == 4:
                    parts = _flatten_parent_nodes(parts)
            active.update(dict(zip(event['children'], parts, strict=True)))
        elif operation not in ('label', 'metadata_policy'):
            raise ValueError('Unsupported parent-history journal operation.')
        if operation in ('merge', 'threshold_split', 'restore_parents'):
            children = [event['target']] if operation == 'merge' else event['children']
            for child in children:
                local[index, child] = active[child]
    return active


def validate_catalog(
    catalog, identity, revision, n_rows, *, memory_bytes=None, metadata_bytes=MAX_CATALOG
):
    """Validate binding and bounded merge topology without reading spike rows."""
    from .curation import _digest
    from .history_memory import history_memory_budget

    memory_bytes = history_memory_budget(memory_bytes)

    if catalog.get('version') == 2:
        from .history_v2 import validate

        return validate(
            catalog,
            identity,
            revision,
            n_rows,
            memory_bytes=memory_bytes,
            metadata_bytes=metadata_bytes,
        )
    from .history_memory import encoded_size, wire_admission

    wire_admission(encoded_size(catalog), memory_bytes)
    value = {k: v for k, v in catalog.items() if k != 'binding'}
    binding = catalog.get('binding')
    if set(value) != {
        'version',
        'coordinate_identity',
        'revision',
        'n_rows',
        'dtype',
        'predecessor_revision',
        'predecessor_units',
        'journal',
        'journal_sha256',
        'tokens_sha256',
        'units',
    }:
        raise ValueError('Malformed parent history catalog.')
    if binding != hash_json(value):
        raise ValueError('Parent history catalog binding mismatch.')
    if (
        type(value.get('version')) is not int
        or value.get('version') != 1
        or value.get('coordinate_identity') != identity
        or value.get('revision') != revision
        or type(value.get('n_rows')) is not int
        or value.get('n_rows') != n_rows
        or not isinstance(value.get('predecessor_revision'), str)
        or not value['predecessor_revision']
        or value.get('journal_sha256') != _digest(value.get('journal'))
    ):
        raise ValueError('Parent history source/revision/predecessor/prefix mismatch.')
    units = value['predecessor_units']
    if (
        not isinstance(units, list)
        or not units
        or len(set(units)) != len(units)
        or any(type(u) is not int or u < 0 for u in units)
    ):
        raise ValueError('Invalid predecessor unit catalog.')
    dtype = np.dtype(value['dtype'])
    if dtype.name not in ('uint8', 'uint16', 'uint32'):
        raise ValueError('Parent history requires compact unsigned tokens.')
    atoms, references = set(), set()
    if len(json.dumps(catalog)) > metadata_bytes:
        raise ValueError('Parent history catalog exceeds budget.')

    def visit(node):
        if set(node) != {'unit', 'index', 'tokens', 'count', 'parts'}:
            raise ValueError('Malformed parent history node.')
        if (
            type(node['unit']) is not int
            or node['unit'] < 0
            or type(node['index']) is not int
            or node['index'] > -1
            or type(node['count']) is not int
            or node['count'] < 0
        ):
            raise ValueError('Invalid historical reference/count.')
        ref = (node['unit'], node['index'])
        if ref in references:
            raise ValueError('Repeated historical reference.')
        references.add(ref)
        tokens = node['tokens']
        if (
            not isinstance(tokens, list)
            or not tokens
            or tokens != sorted(set(tokens))
            or any(type(t) is not int or t <= 0 or t > np.iinfo(dtype).max for t in tokens)
        ):
            raise ValueError('Invalid historical token set.')
        if node['parts'] is None:
            if len(tokens) != 1 or atoms.intersection(tokens):
                raise ValueError('Historical partition atoms overlap.')
            atoms.update(tokens)
        else:
            if len(node['parts']) < 2:
                raise ValueError('Historical merge needs distinct parents.')
            child_tokens = []
            for child in node['parts']:
                visit(child)
                child_tokens.extend(child['tokens'])
            if (
                sorted(child_tokens) != tokens
                or sum(p['count'] for p in node['parts']) != node['count']
            ):
                raise ValueError('Historical parents do not partition target/count.')

    for event in value['journal']:
        if event.get('version') == 5:
            origin = event.get('merge_event_index')
            partition = event.get('partition_binding')
            if (
                type(origin) is not int
                or not isinstance(partition, str)
                or len(partition) != 64
                or any(c not in '0123456789abcdef' for c in partition)
                or event.get('source_revision') != value['predecessor_revision']
                or event.get('merge_prefix_sha256')
                != hash_json(value['journal'][: origin + 1] if origin >= 0 else [])
            ):
                raise ValueError('Inherited history predecessor/prefix binding mismatch.')
    expected = _round_lineage(value['predecessor_units'], value['journal'])
    expected = {str(u): node for u, node in expected.items() if node[2] is not None}
    if set(expected) != set(value['units']):
        raise ValueError('Parent history journal output topology mismatch.')

    def topology(tree):
        return (
            tree['unit'],
            -tree['index'] - 2 if tree['index'] < -1 else -1,
            None if tree['parts'] is None else tuple(topology(p) for p in tree['parts']),
        )

    for unit, tree in value['units'].items():
        if topology(tree) != expected[unit]:
            raise ValueError('Parent history predecessor merge prefix/topology mismatch.')
        if str(int(unit)) != unit:
            raise ValueError('Invalid history source unit.')
        visit(tree)
    if len(atoms) > MAX_ATOMS or atoms != set(range(1, len(atoms) + 1)):
        raise ValueError('Parent history atom budget/alignment mismatch.')
    return catalog


class PreparedHistory:
    """Derived views of one validated catalog, prepared once for one owner.

    A history catalog cannot change while its owner (a summary reader, a
    replay verification pass, a curation session) holds it, yet each uncached
    query re-admits and recompiles the whole catalog. The owner instead keeps
    this object beside its catalog: admission runs once here, against the same
    budget as an uncached query, and the compatibility trees, archived nodes
    and root token sets are built at most once and then reused.

    There is deliberately no process-wide or revision-keyed cache. A view is
    bound to the exact catalog object it was prepared from, and every query
    checks that binding (identity plus a structural signature) before reuse.
    """

    def __init__(self, catalog, memory_bytes=None):
        if not isinstance(catalog, dict) or 'binding' not in catalog:
            raise ValueError('Prepared parent history requires an authenticated catalog.')
        self.catalog = catalog
        self.binding = catalog['binding']
        self.version = catalog['version']
        self._signature = _catalog_signature(catalog)
        self.admitted = None
        if self.version == 2:
            from .history_memory import admission

            self.admitted = admission(catalog, memory_bytes)
        self._trees = None
        self._descendants = None
        self._archived = None
        self._root_tokens = {}

    def check(self, catalog):
        """Refuse reuse for any catalog other than the one prepared."""
        if catalog is not self.catalog or _catalog_signature(catalog) != self._signature:
            raise ValueError('Prepared parent history belongs to a different catalog.')
        return self

    @property
    def trees(self):
        if self._trees is None:
            if self.version == 2:
                from .history_v2 import _trees

                self._trees = _trees(self.catalog, self.descendants)
            else:
                self._trees = self.catalog['units']
        return self._trees

    @property
    def descendants(self):
        if self._descendants is None:
            from .history_v2 import _descendants

            self._descendants = _descendants(self.catalog)
        return self._descendants

    @property
    def archived(self):
        if self._archived is None:
            from .history_restore import _archived_nodes

            self._archived = _archived_nodes(self.catalog, self)
        return self._archived

    def root_tokens(self, unit):
        """The token set of one live root, or None if the unit has no history."""
        key = str(unit)
        if key not in self._root_tokens:
            tree = self.trees.get(key)
            self._root_tokens[key] = None if tree is None else frozenset(tree['tokens'])
        return self._root_tokens[key]


def _catalog_signature(catalog):
    return (
        catalog.get('binding'),
        catalog.get('revision'),
        catalog.get('version'),
        len(catalog.get('atoms', ())),
        len(catalog.get('nodes', ())),
        len(catalog.get('frontier', ())),
        len(catalog.get('roots', catalog.get('units', ()))),
    )


def prepare_history(catalog, memory_bytes=None):
    """A PreparedHistory for an optional catalog (None when there is no history)."""
    return None if catalog is None else PreparedHistory(catalog, memory_bytes)


def unit_trees(catalog, prepared=None):
    if prepared is not None:
        return prepared.check(catalog).trees
    if catalog['version'] == 2:
        from .history_v2 import trees

        return trees(catalog)
    return catalog['units']


def initial_nodes(catalog, unit_ids, counts, prepared=None):
    """Create runtime ancestry whose predicates use current source IDs, not old IDs."""
    from .runtime import Node

    def build(root, node):
        expression = {
            'kind': 'inherited',
            'unit': root,
            'binding': catalog['binding'],
            'tokens': node['tokens'],
        }
        parts = None if node['parts'] is None else tuple(build(root, p) for p in node['parts'])
        return Node(node['unit'], node['index'], parts, expression, node['count'])

    if catalog and catalog['version'] == 2:
        from .history_restore import archived_nodes

        archived = archived_nodes(catalog, prepared=prepared)
        nodes = {}
        from dataclasses import replace

        for unit, count in zip(unit_ids, counts, strict=True):
            node = archived[catalog['roots'][str(unit)]]
            if node.count != int(count):
                raise ValueError('Historical full count disagrees with source catalog.')
            nodes[int(unit)] = replace(node, expression={'kind': 'source', 'unit': int(unit)})
        return nodes
    nodes = {}
    for unit, count in zip(unit_ids, counts, strict=True):
        unit = int(unit)
        tree = unit_trees(catalog, prepared).get(str(unit)) if catalog else None
        nodes[unit] = (
            build(unit, tree)
            if tree
            else Node(unit, -1, None, {'kind': 'source', 'unit': unit}, int(count))
        )
        if tree:
            from dataclasses import replace

            nodes[unit] = replace(nodes[unit], expression={'kind': 'source', 'unit': unit})
        if nodes[unit].count != int(count):
            raise ValueError('Historical full count disagrees with source catalog.')
    if catalog and not set(unit_trees(catalog, prepared)) <= set(map(str, unit_ids)):
        raise ValueError('History references an absent source unit.')
    return nodes


def history_maps(catalog, unit_ids, prepared=None):
    """Independent interpreters consume the same authenticated initial references.

    ``prepared`` is the owner's PreparedHistory of this catalog; without it the
    catalog is admitted and compiled again on every call.
    """
    trees = unit_trees(catalog, prepared) if catalog else {}
    nodes = initial_nodes(
        catalog,
        unit_ids,
        [trees[str(u)]['count'] if str(u) in trees else 0 for u in unit_ids],
        prepared=prepared,
    )
    historical, merges = {}, {}

    visited = set()

    def visit(node):
        pending = [node]
        while pending:
            item = pending.pop()
            key = (item.index, item.unit)
            if key in visited:
                continue
            visited.add(key)
            historical[key] = item.expression
            if item.parts is not None:
                merges[item.index] = tuple(p.lineage() for p in item.parts)
                pending.extend(item.parts)

    if catalog and catalog['version'] == 2:
        from .history_restore import archived_nodes

        for n in archived_nodes(catalog, prepared=prepared).values():
            visit(n)
    for n in nodes.values():
        visit(n)
    return nodes, historical, merges


def stable_reference(catalog, events, unit, index, source_revision):
    """Cycle-free local references during editing; imported identities are immutable."""
    if index >= 0:
        event = events[index]
        outputs = [event['target']] if event['operation'] == 'merge' else event['children']
        return {
            'event_ordinal': index,
            'output_ordinal': outputs.index(unit),
            'kind': event['operation'],
        }
    if catalog and catalog['version'] == 2 and index < -1:
        for ref, node in catalog['nodes'].items():
            if node['index'] == index and node['unit'] == unit:
                return ref
        raise ValueError('Stable history node reference is absent.')
    return hash_json(
        {
            'domain': 'phy-v1-reference' if catalog else 'phy-source-leaf',
            'namespace': catalog['binding'] if catalog else source_revision,
            'unit': unit,
            'event_index': index,
        }
    )


def restore_identities(catalog, events, origin, references, source_revision):
    if origin < 0 and catalog is None:
        raise ValueError('Negative restore origin requires authenticated history.')
    if origin >= 0:
        if origin >= len(events) or events[origin]['operation'] != 'merge':
            raise ValueError('Restore origin must refer to an earlier merge.')
        unit = events[origin]['target']
    elif catalog and catalog['version'] == 2:
        unit = next(n['unit'] for n in catalog['nodes'].values() if n['index'] == origin)
    else:
        unit = next(t['unit'] for t in unit_trees(catalog).values() if t['index'] == origin)
    return {
        'origin_node': stable_reference(catalog, events, unit, origin, source_revision),
        'parent_nodes': [
            stable_reference(catalog, events, r['unit'], r['event_index'], source_revision)
            for r in references
        ],
    }


class MembershipMemo(dict):
    """Mask cache carrying the evaluator's authenticated partition capability."""

    def __init__(self, partition_binding=None):
        super().__init__()
        self.partition_binding = partition_binding


def validate_expression(expression, catalog, prepared=None):
    """Validate token sets against the current source unit and catalog binding.

    Every call checks the expression itself; ``prepared`` only reuses the
    owner's already admitted root token sets instead of recompiling the catalog.
    """
    if (
        catalog is None
        or set(expression) != {'kind', 'unit', 'binding', 'tokens'}
        or expression['kind'] != 'inherited'
        or expression['binding'] != catalog['binding']
        or type(expression['unit']) is not int
    ):
        raise ValueError('Inherited membership partition binding mismatch.')
    if prepared is not None:
        root = prepared.check(catalog).root_tokens(expression['unit'])
    else:
        tree = unit_trees(catalog).get(str(expression['unit']))
        root = None if tree is None else set(tree['tokens'])
    tokens = expression['tokens']
    if (
        root is None
        or not isinstance(tokens, (list, tuple))
        or not tokens
        or any(type(t) is not int for t in tokens)
        or list(tokens) != sorted(set(tokens))
        or not set(tokens) <= root
    ):
        raise ValueError('Inherited membership token set is absent from catalog.')


def inherited_mask(expression, assignments, attributes, binding):
    if expression['binding'] != binding or TOKENS not in attributes:
        raise ValueError('Inherited membership requires its authenticated partition binding.')
    tokens = np.asarray(attributes[TOKENS]).reshape(-1)
    if len(tokens) != len(assignments):
        raise ValueError('Inherited token row alignment mismatch.')
    return (assignments == expression['unit']) & np.isin(tokens, expression['tokens'])


def load_full(
    path,
    identity,
    revision,
    n_rows,
    batch_size=100000,
    cancel=None,
    *,
    memory_bytes=None,
    metadata_bytes=MAX_CATALOG,
):
    """Authenticate a relocatable full attachment, including token/label alignment."""
    from .history_memory import history_memory_budget
    from .streaming import check_cancel

    memory_bytes = history_memory_budget(memory_bytes)

    check_cancel(cancel)
    path = Path(path)
    catalog_path = path / CATALOG
    if not catalog_path.exists():
        if (path / TOKENS).exists():
            raise ValueError('Parent history catalog is missing.')
        return None, None
    from .history_memory import read_json

    if catalog_path.stat().st_size > metadata_bytes:
        raise ValueError('Parent history catalog exceeds budget.')
    raw_catalog = read_json(catalog_path, memory_bytes, metadata_bytes=metadata_bytes)
    if '_tables' in raw_catalog:
        from .history_tables import hydrate

        raw_catalog = hydrate(
            path / DIRECTORY, raw_catalog, memory_bytes=memory_bytes, metadata_bytes=metadata_bytes
        )
    from .history_memory import canonicalize_history_strings

    raw_catalog = canonicalize_history_strings(raw_catalog, memory_bytes)
    catalog = validate_catalog(
        raw_catalog,
        identity,
        revision,
        n_rows,
        memory_bytes=memory_bytes,
        metadata_bytes=metadata_bytes,
    )
    from .history_frames import index_heap_bytes
    from .history_memory import METADATA_FACTOR, admission, encoded_size, object_admission

    extra_wire = (path / '_phy_curation_journal.json').stat().st_size + (
        path / '_phy_curation_lineage.json'
    ).stat().st_size
    object_admission(catalog, memory_bytes, reserved=extra_wire * METADATA_FACTOR)
    if catalog['version'] == 2:
        # These decoded JSON objects coexist with validation memberships, the
        # decoded LRU and the all-row authentication batch until this returns.
        admission(
            catalog,
            memory_bytes,
            reserved=extra_wire * METADATA_FACTOR
            + 8388608
            + min(n_rows, 65536) * 280
            + 16
            + index_heap_bytes(catalog['frames']['count']),
        )
    journal = json.loads((path / '_phy_curation_journal.json').read_text())
    lineage = json.loads((path / '_phy_curation_lineage.json').read_text())
    if (
        journal != catalog['journal']
        or lineage.get('parent_revision') != catalog['predecessor_revision']
        or lineage.get('journal_sha256') != catalog['journal_sha256']
        or lineage.get('parent_history_binding') != catalog['binding']
    ):
        raise ValueError('Parent history predecessor/journal binding mismatch.')
    if catalog['version'] == 2:
        from .history_frames import PACK, HistoryReader

        if hash_file(path / PACK, cancel=cancel) != catalog['tokens_sha256']:
            raise ValueError('Parent history partition digest mismatch.')
        reader = HistoryReader(
            path, catalog, memory_bytes=memory_bytes, reserved_bytes=extra_wire * METADATA_FACTOR
        )
        counts = np.zeros(len(catalog['frontier']), dtype=np.int64)
        labels = np.load(path / 'spike_clusters.npy', mmap_mode='r').reshape(-1)
        owners = np.empty(len(counts), dtype=np.int64)
        for unit, tree in unit_trees(catalog).items():
            owners[tree['tokens']] = int(unit)
        try:
            for start in range(0, n_rows, batch_size):
                check_cancel(cancel)
                ts = reader.read(start, min(start + batch_size, n_rows))
                if not np.array_equal(owners[ts], labels[start : start + len(ts)]):
                    raise ValueError('Parent history token/source row order mismatch.')
                counts += np.bincount(ts.astype(np.intp), minlength=len(counts))
            if 'representatives' in catalog:
                representatives = np.asarray(catalog['representatives'], dtype=np.int64)
                if not np.array_equal(reader.gather(representatives), np.arange(len(counts))):
                    raise ValueError('Historical representative row alignment mismatch.')
            if counts.tolist() != catalog['counts']:
                raise ValueError('Historical all-row count mismatch.')
        except BaseException:
            reader.close()
            raise
        finally:
            close_array(labels)
        return catalog, reader
    token_path = path / TOKENS
    if hash_file(token_path, cancel=cancel) != catalog['tokens_sha256']:
        raise ValueError('Parent history partition digest mismatch.')
    tokens = np.load(token_path, mmap_mode='r', allow_pickle=False)
    labels = None
    try:
        if tokens.shape != (n_rows,) or str(tokens.dtype) != catalog['dtype']:
            raise ValueError('Parent history token row alignment/dtype mismatch.')
        labels = np.load(path / 'spike_clusters.npy', mmap_mode='r', allow_pickle=False).reshape(
            -1
        )
        max_token = max(
            (t for tree in unit_trees(catalog).values() for t in tree['tokens']), default=0
        )
        owners = np.full(max_token + 1, -1, dtype=np.int64)
        for unit, tree in unit_trees(catalog).items():
            owners[tree['tokens']] = int(unit)
        counts = np.zeros(max_token + 1, dtype=np.int64)
        roots = np.array(list(map(int, unit_trees(catalog))), dtype=np.int64)
        for start in range(0, n_rows, batch_size):
            check_cancel(cancel)
            end = min(n_rows, start + batch_size)
            ts, ls = tokens[start:end], labels[start:end]
            if np.any(ts > max_token):
                raise ValueError('Parent history contains an invalid token.')
            selected = ts != 0
            if not np.array_equal(selected, np.isin(ls, roots)) or np.any(
                owners[ts[selected]] != ls[selected]
            ):
                raise ValueError('Parent history token/source row order mismatch.')
            counts += np.bincount(ts.astype(np.intp), minlength=max_token + 1)

        def check(node):
            if sum(counts[t] for t in node['tokens']) != node['count']:
                raise ValueError('Historical all-row count mismatch.')
            for child in node['parts'] or []:
                check(child)

        for tree in unit_trees(catalog).values():
            check(tree)
    except BaseException:
        close_array(tokens)
        raise
    finally:
        close_array(labels)
    return catalog, tokens


def representative_history_rows(source, *, max_bytes=67108864):
    """Preparation rescue hook, BEFORE extracting selected arrays/windows.

    Union these exact global row IDs into the owner's selected rows. Every
    positive frontier atom is then represented, including rare archived parents.
    Legacy inputs compute the same evidence in one explicit offline bounded pass.
    """
    catalog = source.parent_history
    if catalog is None:
        return np.empty(0, dtype=np.int64)
    if catalog['version'] == 2 and 'representatives' in catalog:
        rows = np.asarray(catalog['representatives'], dtype=np.int64)
    else:
        found = {}
        for batch in source.iter_batches():
            tokens = batch[TOKENS]
            for token in np.unique(tokens):
                if int(token) not in found:
                    found[int(token)] = batch['start'] + int(np.flatnonzero(tokens == token)[0])
        rows = np.array(sorted(found.values()), dtype=np.int64)
    if rows.nbytes > max_bytes:
        raise ValueError('Historical representative rescue exceeds selected budget.')
    return rows


def prepare_parent_history(
    source,
    package_dir,
    manifest,
    global_ids,
    *,
    enabled=False,
    max_bytes=67108864,
    final_package_dir=None,
):
    """Owner hook before preparation_identity is computed; copy selected rows only.

    ``final_package_dir`` is the eventual publication path, not its staging path.
    Absence/opt-out preserves legacy indivisible-source behavior.
    """
    if not enabled or source.parent_history is None:
        return
    catalog = source.parent_history
    selected_bytes = len(global_ids) * source.arrays[TOKENS].dtype.itemsize
    if selected_bytes + len(json.dumps(catalog)) > max_bytes:
        raise ValueError('Selected parent history exceeds package budget.')
    package_dir = Path(package_dir)
    if shutil.disk_usage(package_dir).free < selected_bytes + 4096:
        raise OSError('Insufficient disk space for selected parent history.')
    (package_dir / DIRECTORY).mkdir()
    selected = np.lib.format.open_memmap(
        package_dir / TOKENS, mode='w+', dtype=catalog['dtype'], shape=(len(global_ids),)
    )
    try:
        for start in range(0, len(global_ids), source.batch_size):
            rows = global_ids[start : start + source.batch_size]
            selected[start : start + len(rows)] = source.arrays[TOKENS][rows]
        selected.flush()
    finally:
        close_array(selected)
    from .curation import _fsync_directory

    with (package_dir / TOKENS).open('r+b') as stream:
        os.fsync(stream.fileno())
    _fsync_directory(package_dir / DIRECTORY)
    manifest['parent_history'] = {
        'catalog': catalog,
        'selected_sha256': hash_file(package_dir / TOKENS),
        'global_ids_sha256': hash_file(package_dir / manifest['global_spike_ids_file']),
        'full_reference': os.path.relpath(source.path, final_package_dir or package_dir),
    }
    manifest['source_array_inventory'][TOKENS] = {
        'role': 'historical_partition',
        'shape': [source.n_spikes],
        'dtype': catalog['dtype'],
        'bytes': source.n_spikes * np.dtype(catalog['dtype']).itemsize,
    }


def load_selected(package, manifest, global_ids, assignments):
    item = manifest.get('parent_history')
    if item is None:
        return None, None
    from .history_memory import canonicalize_history_strings

    catalog = canonicalize_history_strings(item['catalog'], resident=manifest)
    catalog = validate_catalog(
        catalog,
        manifest['source']['identity'],
        manifest['source']['revision'],
        manifest['num_spikes'],
    )
    if (
        hash_file(Path(package) / manifest['global_spike_ids_file']) != item['global_ids_sha256']
        or hash_file(Path(package) / TOKENS) != item['selected_sha256']
    ):
        raise ValueError('Selected parent history digest/row order mismatch.')
    tokens = np.load(Path(package) / TOKENS, mmap_mode='r', allow_pickle=False)
    try:
        if tokens.shape != (len(global_ids),) or str(tokens.dtype) != catalog['dtype']:
            raise ValueError('Selected history row alignment mismatch.')
        covered = np.zeros(len(tokens), dtype=bool) if catalog['version'] == 2 else tokens == 0
        for unit, tree in unit_trees(catalog).items():
            target = assignments == int(unit)
            if not np.array_equal(target, np.isin(tokens, tree['tokens'])):
                raise ValueError('Selected history token/source alignment mismatch.')
            covered |= target
        if not covered.all():
            raise ValueError('Invalid selected history token.')
    except BaseException:
        close_array(tokens)
        raise
    return catalog, tokens


class LegacyHistoryWriter:
    """Bounded full-output attachment writer; publication belongs to replay."""

    def __init__(
        self,
        source,
        session,
        stage,
        *,
        max_bytes=17179869184,
        max_atoms=MAX_ATOMS,
        memory_bytes=None,
        reserved_bytes=0,
    ):
        from .history_memory import history_memory_budget
        from .live_summaries import membership_expressions

        memory_bytes = history_memory_budget(memory_bytes)
        from .runtime import Node, leaves

        history = {}
        membership_expressions(
            session.unit_ids,
            session.events,
            parent_history=session.parent_history,
            history=history,
        )
        history.update({(-1, int(u)): {'kind': 'source', 'unit': int(u)} for u in source.unit_ids})

        def node(tree):
            unit, index, parts = tree
            return Node(
                unit,
                index,
                None if parts is None else tuple(node(p) for p in parts),
                history[index, unit],
                None,
            )

        self.roots = {
            u: node(tree)
            for u, tree in _round_lineage(source.unit_ids, session.events).items()
            if tree[2] is not None
        }
        self.leaves = {u: leaves(n.parts) for u, n in self.roots.items()}
        n_atoms = sum(map(len, self.leaves.values()))
        if n_atoms > min(max_atoms, MAX_ATOMS):
            raise ValueError('Parent history atom budget exceeded.')
        self.dtype = next(
            np.dtype(d) for d in ('uint8', 'uint16', 'uint32') if n_atoms <= np.iinfo(d).max
        )
        estimate = source.n_spikes * self.dtype.itemsize + MAX_CATALOG + 4096
        if estimate > max_bytes or shutil.disk_usage(stage).free < estimate + reserved_bytes:
            raise ValueError(f'Parent history disk budget exceeded: need {estimate} bytes.')
        # Masks, predicate inputs, indices, memo and token output are all charged.
        row_bytes = 128 + 16 * max(1, n_atoms)
        catalog_bytes = len(json.dumps(session.events)) + max(1, n_atoms) * 2048
        if catalog_bytes > MAX_CATALOG:
            raise ValueError('Parent history catalog budget exceeded.')
        if row_bytes + catalog_bytes > memory_bytes:
            raise ValueError('Parent history batch/membership memory budget exceeded.')
        self.batch_size = min(source.batch_size, (memory_bytes - catalog_bytes) // row_bytes)
        self.stage, self.source, self.session = Path(stage), source, session
        (self.stage / DIRECTORY).mkdir()
        self.tokens = np.lib.format.open_memmap(
            self.stage / (TOKENS + '.pending'),
            mode='w+',
            dtype=self.dtype,
            shape=(source.n_spikes,),
        )
        self.lookup, self.counts = {}, {}
        token = 0
        for u, nodes in self.leaves.items():
            for node in nodes:
                token += 1
                self.lookup[(u, id(node))] = token
                self.counts[token] = 0

    def write(self, batch, projected):
        for start in range(0, len(projected), self.batch_size):
            stop = min(len(projected), start + self.batch_size)
            chunk = {k: v[start:stop] for k, v in batch.items() if isinstance(v, np.ndarray)}
            chunk.update(start=batch['start'] + start, stop=batch['start'] + stop)
            self._write_chunk(chunk, projected[start:stop])

    def _write_chunk(self, batch, projected):
        from .curation import _membership_mask

        values = np.zeros(len(projected), dtype=self.dtype)
        memo = MembershipMemo(
            self.session.parent_history['binding'] if self.session.parent_history else None
        )
        for u, nodes in self.leaves.items():
            target = projected == u
            covered = np.zeros(len(projected), dtype=bool)
            for node in nodes:
                mask = _membership_mask(node.expression, batch['spike_clusters.npy'], batch, memo)
                mask = mask & target
                if np.any(covered & mask):
                    raise ValueError('Historical parent atoms overlap.')
                token = self.lookup[(u, id(node))]
                values[mask] = token
                self.counts[token] += int(mask.sum())
                covered |= mask
            if not np.array_equal(covered, target):
                raise ValueError('Historical parents leave uncovered output rows.')
        self.tokens[batch['start'] : batch['stop']] = values

    def finish(self, revision):
        from .curation import _digest

        self.tokens.flush()
        close_array(self.tokens)
        self.tokens = None
        os.replace(self.stage / (TOKENS + '.pending'), self.stage / TOKENS)

        def tree(u, node):
            parts = None if node.parts is None else [tree(u, p) for p in node.parts]
            tokens = (
                [self.lookup[(u, id(node))]]
                if parts is None
                else sorted(t for p in parts for t in p['tokens'])
            )
            return {
                'unit': node.unit,
                'index': -node.index - 2 if node.index >= 0 else -1,
                'parts': parts,
                'tokens': tokens,
                'count': sum(self.counts[t] for t in tokens),
            }

        catalog = {
            'version': 1,
            'coordinate_identity': self.source.identity,
            'revision': revision,
            'predecessor_revision': self.source.revision,
            'journal': self.session.events,
            'journal_sha256': _digest(self.session.events),
            'predecessor_units': list(map(int, self.source.unit_ids)),
            'n_rows': self.source.n_spikes,
            'dtype': self.dtype.name,
            'tokens_sha256': hash_file(self.stage / TOKENS),
            'units': {str(u): tree(u, n) for u, n in self.roots.items()},
        }
        catalog['binding'] = hash_json(catalog)
        validate_catalog(catalog, self.source.identity, revision, self.source.n_spikes)
        self.catalog = catalog
        _json(self.stage / CATALOG, catalog)
        from .curation import _fsync_directory

        for name in (TOKENS, CATALOG):
            with (self.stage / name).open('r+b') as stream:
                os.fsync(stream.fileno())
        _fsync_directory(self.stage / DIRECTORY)

    def close(self):
        close_array(self.tokens)
        self.tokens = None


from .history_frames import HistoryReader  # noqa: E402
from .history_migration import migrate_parent_history  # noqa: E402
from .history_v2 import CumulativeWriter as HistoryWriter  # noqa: E402
