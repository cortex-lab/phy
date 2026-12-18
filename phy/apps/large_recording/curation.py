"""Semantic bounded curation and crash-consistent, immutable save generations."""

import copy
import hashlib
import json
import os
import shutil
import uuid
import warnings
from collections import OrderedDict
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from ._immutable import freeze, thaw
from .metadata import POLICY, complete_schema, validate_schema
from .source import _time_base, hash_json

MANIFEST = '_phy_curation_manifest.json'
BASE_ASSIGNMENTS = '_phy_spike_clusters_base.npy'
RESTORE_SCRATCH_BYTES = 8 * 1024 * 1024
HISTORY_CACHE_BYTES = 64 * 1024 * 1024
BOOLEAN_CAPABILITIES = (
    'merge',
    'restore_parents',
    'label',
    'split',
    'stored_waveforms',
    'raw_traces',
    'normalized_correlograms',
)


def _json_bytes(value):
    return (
        json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False) + '\n'
    ).encode()


def _digest(value):
    return hashlib.sha256(_json_bytes(value)).hexdigest()


def _hash_file(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _read_json(path):
    with Path(path).open(encoding='utf8') as stream:
        return json.load(stream)


def _write_json(path, value):
    with Path(path).open('wb') as stream:
        stream.write(_json_bytes(value))
        stream.flush()
        os.fsync(stream.fileno())


def _fsync_directory(path):
    if os.name != 'nt':
        descriptor = os.open(path, os.O_RDONLY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)


def _safe_file(root, name):
    if (
        not isinstance(name, str)
        or Path(name).name != name
        or name in ('', '.', '..')
        or any(c in name for c in ('\\', '\0', '\n', '\r'))
    ):
        raise ValueError('Manifest/checkpoint filename must be a plain local filename.')
    path = Path(root) / name
    if path.is_symlink():
        raise ValueError('Manifest/checkpoint files must not be symbolic links.')
    return path


def _validate_digest(value):
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(c not in '0123456789abcdef' for c in value)
    ):
        raise ValueError('Invalid SHA-256 digest.')
    return value


@contextmanager
def _commit_lock(root):
    """Hold a process-safe OS lock; process exit releases it automatically."""
    with _safe_file(root, 'commit.lock').open('a+b') as stream:
        if os.name == 'nt':
            import msvcrt

            # Windows byte-range locking requires at least one byte in the file.
            stream.seek(0, os.SEEK_END)
            if stream.tell() == 0:
                stream.write(b'\0')
                stream.flush()
            stream.seek(0)
            msvcrt.locking(stream.fileno(), msvcrt.LK_LOCK, 1)
            try:
                yield
            finally:
                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(stream.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def _current_pointer(root):
    try:
        return _read_json(root / 'current.json')
    except FileNotFoundError:
        return None


def _integer(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 0:
        raise ValueError(f'{name} must be a nonnegative integer.')
    return int(value)


def _validate_capabilities(manifest):
    capabilities = manifest.get('capabilities', {})
    if not isinstance(capabilities, dict):
        raise ValueError('Bounded capabilities must be a mapping.')
    if (
        set(capabilities)
        - set(BOOLEAN_CAPABILITIES)
        - {
            'full_attributes',
            'predicate_split_attributes',
        }
    ):
        raise ValueError('Unsupported bounded capability declaration.')
    result = {}
    for name in BOOLEAN_CAPABILITIES:
        value = capabilities.get(
            name, capabilities.get('merge', False) if name == 'restore_parents' else False
        )
        if type(value) is not bool:
            raise ValueError(f'Bounded capability {name!r} must be a boolean.')
        result[name] = value
    if result['split']:
        raise ValueError('General selected-row splits are unsupported in bounded mode.')
    for name in ('full_attributes', 'predicate_split_attributes'):
        values = capabilities.get(name, [])
        if (
            not isinstance(values, list)
            or any(not isinstance(value, str) for value in values)
            or len(set(values)) != len(values)
        ):
            raise ValueError(f'Bounded capability {name!r} must be a unique string list.')
        result[name] = list(values)
    if set(result['predicate_split_attributes']) - {'amplitudes.npy'}:
        raise ValueError(
            'Unsupported bounded predicate attribute; only raw amplitudes are supported.'
        )
    return result


def _field_name(field):
    if (
        not isinstance(field, str)
        or not field
        or field in ('.', '..')
        or any(char in field for char in ('/', '\\', '\0', '\n', '\r', '\t'))
    ):
        raise ValueError('Metadata fields must be nonempty safe local field names.')
    return field


def normalize_metadata(metadata):
    """Return JSON-compatible metadata with integer cluster keys."""
    if not isinstance(metadata, dict):
        raise ValueError('Cluster metadata must be a field-to-cluster mapping.')
    result = {}
    for field, values in metadata.items():
        _field_name(field)
        if not isinstance(values, dict):
            raise ValueError('Invalid cluster metadata field.')
        result[field] = {}
        for key, value in values.items():
            try:
                cluster = int(key)
            except (ValueError, TypeError) as error:
                raise ValueError('Invalid metadata cluster ID.') from error
            if str(cluster) != str(key) or cluster < 0:
                raise ValueError('Invalid metadata cluster ID.')
            _json_bytes(value)
            result[field][cluster] = copy.deepcopy(value)
    return result


def validate_predicate(predicate):
    """Validate a threshold on a canonical full-source scalar attribute."""
    if not isinstance(predicate, dict) or set(predicate) != {
        'attribute',
        'operator',
        'threshold',
        'nonfinite',
    }:
        raise ValueError('Threshold requires attribute/operator/threshold/nonfinite.')
    if predicate['attribute'] not in ('amplitudes.npy', 'spike_templates.npy'):
        raise ValueError('Unsupported full-source threshold attribute.')
    if predicate['operator'] not in ('<', '<=', '>', '>='):
        raise ValueError('Unsupported threshold comparator.')
    threshold = predicate['threshold']
    if isinstance(threshold, bool) or not isinstance(threshold, (int, float)):
        raise ValueError('Threshold must be a finite number.')
    if not np.isfinite(threshold) or predicate['nonfinite'] not in ('keep', 'reject'):
        raise ValueError('Threshold needs a finite threshold and explicit nonfinite policy.')
    return copy.deepcopy(predicate)


def evaluate_predicate(values, predicate):
    values = np.asarray(values).reshape(-1)
    finite = np.isfinite(values)
    if predicate['nonfinite'] == 'reject' and not finite.all():
        raise ValueError('Nonfinite source values violate threshold policy.')
    operators = {'<': np.less, '<=': np.less_equal, '>': np.greater, '>=': np.greater_equal}
    return finite & operators[predicate['operator']](values, predicate['threshold'])


def _flatten_parent_nodes(nodes):
    """Expand recorded merge nodes, stopping at source/split boundaries."""
    pending = list(reversed(nodes))
    leaves, seen = [], set()
    while pending:
        node = pending.pop()
        unit, created, parts = node
        if parts is not None:
            pending.extend(reversed(parts))
            continue
        reference = (unit, created)
        if reference in seen:
            raise ValueError('Recorded restoration contains a repeated historical component.')
        seen.add(reference)
        leaves.append(node)
    return leaves


def _parent_references(nodes):
    return [{'unit': unit, 'event_index': created} for unit, created, _ in nodes]


def _merge_lineage(unit_ids, events):
    """Historical merge topology; split children deliberately start new leaves.

    Restore aliases retain the original node rather than inventing new ancestry.
    The caller must validate the journal before using the resulting graph.
    """
    active = {int(unit): (int(unit), -1, None) for unit in unit_ids}
    merges = {}
    for index, event in enumerate(events):
        operation = event['operation']
        if operation == 'merge':
            parts = tuple(active.pop(parent) for parent in event['parents'])
            node = (event['target'], index, parts)
            merges[index] = parts
            active[event['target']] = node
        elif operation == 'threshold_split':
            active.pop(event['parent'])
            active.update({child: (child, index, None) for child in event['children']})
        elif operation == 'restore_parents':
            active.pop(event['target'])
            parts = merges[event['merge_event_index']]
            if event['version'] == 4:
                parts = _flatten_parent_nodes(parts)
            active.update(dict(zip(event['children'], parts, strict=True)))
    return active, merges


def interpret_events(unit_ids, metadata, events, parent_history=None):
    """Validate event intent and resolve the final catalog and metadata."""
    if any(e.get('version') == 7 for e in events):
        from .identity_restore import interpret

        return interpret(list(unit_ids), normalize_metadata(metadata), events, parent_history)
    active = set(map(int, unit_ids))
    if not active or any(i < 0 for i in active):
        raise ValueError('Full source unit catalog must contain nonnegative IDs.')
    allocated = set(active)
    origins = dict.fromkeys(active)
    merge_parents = {}
    lineage = {unit: (unit, -1, None) for unit in active}
    from .parent_history import history_maps

    merge_nodes = {}
    if parent_history is not None:
        nodes, _, merge_nodes = history_maps(parent_history, list(active))
        lineage = {u: n.lineage() for u, n in nodes.items()}
        origins = {u: n.index if n.parts is not None else None for u, n in nodes.items()}
        merge_parents = {i: [p[0] for p in parts] for i, parts in merge_nodes.items()}
    metadata = normalize_metadata(metadata)
    if not isinstance(events, list):
        raise ValueError('Semantic journal must be an ordered event list.')
    next_id = max(active) + 1
    for event_index, event in enumerate(events):
        if not isinstance(event, dict) or event.get('version') not in (1, 2, 3, 4, 5, 6):
            raise ValueError('Unsupported semantic journal event version.')
        operation = event.get('operation')
        if event['version'] in (3, 4, 5, 6) and operation != 'restore_parents':
            raise ValueError('Version 3 requires a restore-parents event.')
        if operation == 'metadata_policy':
            if (
                set(event) != {'version', 'operation', 'policy', 'schema'}
                or event['version'] != 2
                or event['policy'] != POLICY
            ):
                raise ValueError('Malformed metadata policy migration event.')
            validate_schema(event['schema'])
            # Old resolved values have no reliable curator intent. Preserve only
            # explicit label events on the current membership scope.
            derived = set()
            labels = {}
            for previous in events[:event_index]:
                op = previous['operation']
                if op == 'merge':
                    derived.add(previous['target'])
                elif op == 'threshold_split' or op == 'restore_parents':
                    derived.update(previous['children'])
                elif op == 'label':
                    for unit in previous['ids']:
                        labels[(previous['field'], unit)] = previous['value']
            for field, values in metadata.items():
                for unit in derived & active:
                    values[unit] = copy.deepcopy(labels.get((field, unit)))
        elif operation == 'merge':
            if set(event) != {'version', 'operation', 'parents', 'target', 'metadata'}:
                raise ValueError('Malformed merge event.')
            parents = [_integer(i, 'Parent ID') for i in event['parents']]
            target = _integer(event['target'], 'Target ID')
            if target > np.iinfo(np.int32).max:
                raise ValueError('Target cluster ID exceeds the current Phy loader namespace.')
            if len(parents) < 2 or len(set(parents)) != len(parents):
                raise ValueError('Merge requires at least two distinct complete units.')
            if not set(parents) <= active or target in allocated or target < next_id:
                raise ValueError('Merge references inactive units or colliding target ID.')
            resolved = event['metadata']
            if not isinstance(resolved, dict) or any(not isinstance(f, str) for f in resolved):
                raise ValueError('Merge metadata must contain resolved field values.')
            if event['version'] == 2:
                expected = dict.fromkeys(set(metadata) | {'group'})
                if resolved != expected:
                    raise ValueError('New membership must clear producer metadata and quality.')
            _json_bytes(resolved)
            for field in resolved:
                _field_name(field)
            active.difference_update(parents)
            active.add(target)
            merge_parents[event_index] = [(parent, origins.pop(parent)) for parent in parents]
            origins[target] = event_index
            parts = tuple(lineage.pop(parent) for parent in parents)
            merge_nodes[event_index] = parts
            lineage[target] = (target, event_index, parts)
            allocated.add(target)
            next_id = target + 1
            for values in metadata.values():
                for parent in parents:
                    values.pop(parent, None)
            for field, value in resolved.items():
                metadata.setdefault(field, {})[target] = copy.deepcopy(value)
        elif operation == 'label':
            if set(event) != {'version', 'operation', 'field', 'ids', 'value'}:
                raise ValueError('Malformed label event.')
            ids = [_integer(i, 'Label ID') for i in event['ids']]
            field = event['field']
            _field_name(field)
            if not ids or len(set(ids)) != len(ids) or not set(ids) <= active:
                raise ValueError('Label references inactive units or invalid metadata field.')
            _json_bytes(event['value'])
            values = metadata.setdefault(field, {})
            for cluster in ids:
                values[cluster] = copy.deepcopy(event['value'])
        elif operation == 'threshold_split':
            if set(event) != {
                'version',
                'operation',
                'parent',
                'children',
                'predicate',
                'metadata',
            }:
                raise ValueError('Malformed threshold split event.')
            parent = _integer(event['parent'], 'Parent ID')
            children = [_integer(i, 'Child ID') for i in event['children']]
            if any(child > np.iinfo(np.int32).max for child in children):
                raise ValueError('Child cluster ID exceeds the current Phy loader namespace.')
            validate_predicate(event['predicate'])
            if parent not in active or len(children) != 2 or len(set(children)) != 2:
                raise ValueError('Threshold split requires an active parent and two children.')
            if any(i in allocated or i < next_id for i in children):
                raise ValueError('Threshold split child ID collision.')
            resolved = normalize_metadata(event['metadata'])
            if event['version'] == 2:
                expected = {field: dict.fromkeys(children) for field in set(metadata) | {'group'}}
                if resolved != expected:
                    raise ValueError('New membership must clear producer metadata and quality.')
            if any(not set(v) <= set(children) for v in resolved.values()):
                raise ValueError('Split metadata must refer only to explicit children.')
            active.remove(parent)
            active.update(children)
            origins.pop(parent)
            origins.update(dict.fromkeys(children))
            lineage.pop(parent)
            lineage.update({child: (child, event_index, None) for child in children})
            allocated.update(children)
            next_id = max(children) + 1
            for values in metadata.values():
                values.pop(parent, None)
            for field, values in resolved.items():
                metadata.setdefault(field, {}).update(values)
        elif operation == 'restore_parents':
            if parent_history is not None and event['version'] not in (5, 6):
                raise ValueError('Inherited ancestry requires restore event version 5.')
            if set(event) != (
                {
                    'version',
                    'operation',
                    'target',
                    'children',
                    'merge_event_index',
                    'merge_prefix_sha256',
                    'source_revision',
                    'metadata',
                }
                | ({'parent_references'} if event['version'] in (4, 5, 6, 7) else set())
                | ({'partition_binding', 'recursive'} if event['version'] in (5, 6) else set())
                | ({'origin_node', 'parent_nodes'} if event['version'] == 6 else set())
                | (
                    {'earlier_origin'}
                    if 'earlier_origin' in event and event['version'] == 6
                    else set()
                )
            ) or event['version'] not in (3, 4, 5, 6):
                raise ValueError('Malformed restore-parents event.')
            if event['version'] in (5, 6):
                if (
                    (event['version'] == 5 and parent_history is None)
                    or event['partition_binding']
                    != (parent_history['binding'] if parent_history else None)
                    or type(event['recursive']) is not bool
                ):
                    raise ValueError('Inherited restore partition binding mismatch.')
            target = _integer(event['target'], 'Restore target ID')
            origin = event['merge_event_index']
            if type(origin) is not int or (origin < 0 and event['version'] not in (5, 6)):
                raise ValueError('Invalid merge event index.')
            if 'earlier_origin' in event:
                if target not in active:
                    raise ValueError('Earlier restore target is absent.')
                from .history_restore import choose
                from .live_summaries import membership_expressions

                expression = membership_expressions(
                    unit_ids, events[:event_index], parent_history=parent_history
                )[target]
                chosen = choose(parent_history, expression, event['earlier_origin'])
                origins[target] = chosen.index
            children = [_integer(i, 'Restored child ID') for i in event['children']]
            if (
                target not in active
                or origins.get(target) != origin
                or origin not in merge_parents
            ):
                raise ValueError('Restore requires an unchanged live recorded merge membership.')
            if event['merge_prefix_sha256'] != hash_json(
                events[: origin + 1] if origin >= 0 else []
            ):
                raise ValueError('Restore merge prefix binding is invalid.')
            if not isinstance(event['source_revision'], str) or not event['source_revision']:
                raise ValueError('Restore requires a source revision binding.')
            parts = merge_nodes[origin]
            if event.get('recursive', event['version'] == 4):
                parts = _flatten_parent_nodes(parts)
            if event['version'] == 6:
                from .parent_history import restore_identities

                identities = restore_identities(
                    parent_history,
                    events[:event_index],
                    origin,
                    event['parent_references'],
                    event['source_revision'],
                )
                if any(event[k] != v for k, v in identities.items()):
                    raise ValueError('Stable restore identities disagree with recorded ancestry.')
            if event['version'] in (4, 5, 6, 7):
                references = event['parent_references']
                if not isinstance(references, list) or any(
                    not isinstance(ref, dict)
                    or set(ref) != {'unit', 'event_index'}
                    or type(ref['unit']) is not int
                    or ref['unit'] < 0
                    or type(ref['event_index']) is not int
                    or (ref['event_index'] < -1 and event['version'] not in (5, 6))
                    for ref in references
                ):
                    raise ValueError('Malformed recursive restore parent references.')
                if references != _parent_references(parts):
                    raise ValueError(
                        'Recursive restore parent references disagree with merge ancestry.'
                    )
            if len(children) != len(parts) or len(set(children)) != len(children):
                raise ValueError('Restore requires one distinct child for every resolved parent.')
            if any(i in allocated or i < next_id or i > np.iinfo(np.int32).max for i in children):
                raise ValueError('Restored child ID collision or unsupported namespace.')
            resolved = normalize_metadata(event['metadata'])
            expected = {field: dict.fromkeys(children) for field in set(metadata) | {'group'}}
            if resolved != expected:
                raise ValueError('Restored membership must clear producer metadata and quality.')
            active.remove(target)
            active.update(children)
            origins.pop(target)
            origins.update(
                {
                    child: node[1] if node[2] is not None else None
                    for child, node in zip(children, parts, strict=True)
                }
            )
            lineage.pop(target)
            lineage.update(dict(zip(children, parts, strict=True)))
            allocated.update(children)
            next_id = max(children) + 1
            for values in metadata.values():
                values.pop(target, None)
            for field, values in resolved.items():
                metadata.setdefault(field, {}).update(values)
        else:
            raise ValueError(f'Unsupported semantic operation: {operation!r}.')
    return active, metadata, next_id


def project_assignments(
    assignments,
    events,
    attributes=None,
    parent_history=None,
    *,
    prepared=None,
    restore_expressions=None,
):
    """Interpret a validated journal against a bounded array or full-source batch.

    ``prepared`` is the caller's PreparedHistory of ``parent_history``.
    ``restore_expressions`` are this interpreter's restore memberships, resolved
    once by the caller with :func:`reference_restore_expressions` for a pass
    over many batches; without them each call resolves them again.
    """
    output = np.asarray(assignments, dtype=np.int64).reshape(-1).copy()
    attributes = attributes or {}
    from .parent_history import TOKENS, MembershipMemo

    predicate_names = {
        event['predicate']['attribute']
        for event in events
        if event['operation'] == 'threshold_split'
    }
    if parent_history is not None:
        predicate_names.add(TOKENS)
    restores = {}
    restore_indices = {i for i, e in enumerate(events) if e['operation'] == 'restore_parents'}
    if restore_expressions is not None:
        if set(restore_expressions) != restore_indices:
            raise ValueError('Prepared restore memberships do not match the journal.')
        restores = restore_expressions
    elif restore_indices:
        from .live_summaries import membership_expressions

        # Infer the initial catalog for a source batch, including units absent
        # from this batch. The validated journal never recycles allocated IDs.
        initial, produced = set(map(int, np.unique(output))), set()
        for event in events:
            op = event['operation']
            parents = (
                event['parents']
                if op == 'merge'
                else [event['parent']]
                if op == 'threshold_split'
                else [event['target']]
                if op == 'restore_parents'
                else []
            )
            initial.update(p for p in parents if p not in produced)
            produced.update([event['target']] if op == 'merge' else event.get('children', []))
        if parent_history is not None:
            from .parent_history import unit_trees

            initial.update(map(int, unit_trees(parent_history, prepared)))
        membership_expressions(
            initial,
            events,
            restore_sources=restores,
            parent_history=parent_history,
            prepared=prepared,
        )
    for event_index, event in enumerate(events):
        if event['operation'] == 'merge':
            output[np.isin(output, event['parents'])] = event['target']
        elif event['operation'] == 'threshold_split':
            predicate = event['predicate']
            attribute = predicate['attribute']
            if attribute not in attributes:
                raise ValueError(f'Full-source threshold attribute is unavailable: {attribute}.')
            mask = output == event['parent']
            values = np.asarray(attributes[attribute]).reshape(-1)
            if len(values) != len(output):
                raise ValueError('Threshold attribute is not a scalar per-spike array.')
            selected = np.zeros(len(output), dtype=bool)
            selected[mask] = evaluate_predicate(values[mask], predicate)
            output[mask & ~selected] = event['children'][0]
            output[mask & selected] = event['children'][1]
        elif event['operation'] == 'restore_parents':
            rows = np.flatnonzero(output == event['target'])
            expressions = restores[event_index]
            size = _restore_batch_size(expressions, len(predicate_names))
            for start in range(0, len(rows), size):
                chunk = rows[start : start + size]
                base = np.asarray(assignments).reshape(-1)[chunk]
                values = {
                    name: np.asarray(attributes[name]).reshape(-1)[chunk]
                    for name in predicate_names
                    if name in attributes
                }
                covered = np.zeros(len(chunk), dtype=bool)
                memo = MembershipMemo(parent_history['binding'] if parent_history else None)
                for child, expression in zip(event['children'], expressions, strict=True):
                    mask = _membership_mask(
                        expression,
                        base,
                        values,
                        memo,
                    )
                    if np.any(covered & mask):
                        raise ValueError('Restored source parent memberships overlap.')
                    output[chunk[mask]] = child
                    covered |= mask
                if not covered.all():
                    raise ValueError('Restored source parents do not partition the target.')
        elif event['operation'] not in ('label', 'metadata_policy'):
            raise ValueError('Unsupported semantic projection operation.')
    return output


def reference_restore_expressions(unit_ids, events, parent_history=None, *, prepared=None):
    """Resolve the reference interpreter's restore memberships once, for many batches.

    Rooted in the full source unit catalog, which contains every batch's
    inferred initial catalog (its units, journal parents and history roots), so
    passing the result to :func:`project_assignments` gives each batch the same
    restores as resolving them per batch. This is the sequential reference
    resolution; the compiled AssignmentProgram is not involved.
    """
    restores = {}
    if any(event['operation'] == 'restore_parents' for event in events):
        from .live_summaries import membership_expressions

        membership_expressions(
            [int(u) for u in unit_ids],
            events,
            restore_sources=restores,
            parent_history=parent_history,
            prepared=prepared,
        )
    return restores


def _restore_batch_size(expressions, attribute_count):
    """Bound historical mask memoization even for many or deeply nested parents."""
    pending, seen = list(expressions), set()
    while pending:
        expression = pending.pop()
        identity = id(expression)
        if identity in seen:
            continue
        seen.add(identity)
        if expression['kind'] == 'union':
            pending.extend(expression['parts'])
        elif expression['kind'] == 'split':
            pending.append(expression['parent'])
    return max(1, RESTORE_SCRATCH_BYTES // (len(seen) + 8 * attribute_count + 64))


def _membership_mask(expression, assignments, attributes, memo):
    """Evaluate an authenticated historical parent on one bounded batch."""
    visiting, pending = set(), [(expression, False)]
    while pending:
        node, ready = pending.pop()
        key = id(node)
        if key in memo:
            continue
        kind = node['kind']
        if not ready:
            if key in visiting:
                raise ValueError('Cyclic historical membership expression.')
            if len(visiting) > 1024:
                raise ValueError('Historical membership expression depth budget exceeded.')
            visiting.add(key)
            pending.append((node, True))
            if kind == 'union':
                pending.extend((part, False) for part in reversed(node['parts']))
            elif kind == 'split':
                pending.append((node['parent'], False))
            continue
        if kind == 'source':
            mask = assignments == node['unit']
        elif kind == 'inherited':
            from .parent_history import inherited_mask

            mask = inherited_mask(
                node, assignments, attributes, getattr(memo, 'partition_binding', None)
            )
        elif kind == 'union':
            mask = np.zeros(len(assignments), dtype=bool)
            for part in node['parts']:
                mask |= memo[id(part)]
        elif kind == 'split':
            parent = memo[id(node['parent'])]
            predicate = node['predicate']
            if predicate['attribute'] not in attributes:
                raise ValueError(
                    'Historical parent requires an unavailable full-source attribute.'
                )
            selected = evaluate_predicate(attributes[predicate['attribute']][parent], predicate)
            mask = parent.copy()
            mask[parent] = selected if node['selected'] else ~selected
        else:
            raise ValueError('Unsupported historical membership expression.')
        memo[key] = mask
        visiting.remove(key)
    return memo[id(expression)]


def merge_origins(unit_ids, events):
    """Resolve live equivalent-merge origins in an already validated journal."""
    active, _ = _merge_lineage(unit_ids, events)
    return {unit: node[1] if node[2] is not None else None for unit, node in active.items()}


class BoundedSession:
    """Bounded semantic state; reopen establishes a new undo baseline.

    Snapshot/restore integrate with the controller's undo stack. Saving publishes
    one pointer after every generation file has been flushed and verified.
    """

    def __init__(self, dataset_path):
        self.global_ids = None
        self.base_assignments = None
        self.attributes = {}
        try:
            self._initialize(dataset_path)
        except BaseException:
            self.close()
            raise

    def _initialize(self, dataset_path):
        self.path = Path(dataset_path)
        if self.path.is_file():
            self.path = self.path.parent
        # The selected history catalog is embedded in this JSON. Admit its wire
        # container before json.load can materialize it (including validation and
        # immutable/runtime copies); output/selected-array caps stay separate.
        from .history_memory import read_manifest

        self.manifest = read_manifest(self.path / MANIFEST)
        manifest = self.manifest
        required = {
            'source',
            'sample_rate',
            'num_samples',
            'valid_intervals',
            'num_spikes',
            'bounded_num_spikes',
            'unit_ids',
            'counts',
            'next_cluster_id',
            'global_spike_ids_file',
            'windows_file',
        }
        if manifest.get('format') != 'phy_bounded_curation' or manifest.get('format_version') != 1:
            raise ValueError('Unsupported bounded curation manifest version.')
        if not required <= set(manifest):
            raise ValueError(
                'Incomplete bounded curation manifest; regenerate with prepare-large.'
            )
        source = manifest['source']
        if not isinstance(source, dict) or not {'identity', 'revision', 'path'} <= set(source):
            raise ValueError('Bounded manifest needs source identity and assignment revision.')
        if not isinstance(source['identity'], dict) or not isinstance(source['revision'], str):
            raise ValueError('Invalid source identity or revision.')
        identity = source['identity']
        identity_fields = {'format_version', 'acquisition', 'time_base', 'arrays', 'sha256'}
        if (
            not identity_fields <= set(identity)
            or identity.get('format_version') != 1
            or identity['sha256']
            != hash_json({k: v for k, v in identity.items() if k != 'sha256'})
            or len(source['revision']) != 64
            or any(c not in '0123456789abcdef' for c in source['revision'])
        ):
            raise ValueError('Invalid source coordinate identity or assignment revision digest.')
        n = _integer(manifest['bounded_num_spikes'], 'Bounded spike count')
        full_n = _integer(manifest['num_spikes'], 'Full spike count')
        samples = _integer(manifest['num_samples'], 'Recording sample count')
        if not n or n > full_n or not samples or not np.isfinite(manifest['sample_rate']):
            raise ValueError('Invalid bounded counts or recording duration.')
        if manifest['sample_rate'] <= 0:
            raise ValueError('Sampling rate must be positive.')
        expected_time_base = {
            'sample_rate': manifest['sample_rate'],
            'num_samples': samples,
            'valid_intervals': manifest['valid_intervals'],
        }
        if manifest.get('time_base') is not None:
            contract = _time_base(manifest['time_base'])
            if contract['ticks_per_second'] != manifest['sample_rate']:
                raise ValueError('Bounded tick frequency disagrees with sampling rate.')
            expected_time_base['contract'] = contract
            timestamps_hash = identity['time_base'].get('timestamps_sha256')
            if timestamps_hash is not None:
                if (
                    not isinstance(timestamps_hash, str)
                    or len(timestamps_hash) != 64
                    or any(c not in '0123456789abcdef' for c in timestamps_hash)
                ):
                    raise ValueError('Invalid source timestamps digest.')
                expected_time_base['timestamps_sha256'] = timestamps_hash
        if identity['time_base'] != expected_time_base:
            raise ValueError('Bounded time base disagrees with immutable source identity.')
        self.capabilities = _validate_capabilities(manifest)
        self.unit_ids = [_integer(i, 'Unit ID') for i in manifest['unit_ids']]
        if any(unit > np.iinfo(np.int32).max for unit in self.unit_ids):
            raise ValueError('Unit IDs exceed the current Phy loader namespace.')
        if not self.unit_ids or len(set(self.unit_ids)) != len(self.unit_ids):
            raise ValueError('Full unit catalog must contain distinct unit IDs.')
        counts = np.asarray(manifest['counts'])
        if (
            counts.shape != (len(self.unit_ids),)
            or counts.dtype.kind not in 'iu'
            or np.any(counts < 0)
            or sum(map(int, counts)) != full_n
        ):
            raise ValueError('Full unit counts do not match the source spike count/catalog.')
        from phy.cluster._propositions import MergePropositionCatalog

        MergePropositionCatalog((), (), retired_units=manifest.get('retired_units', {}))
        if set(manifest.get('retired_units', {})) & set(map(str, self.unit_ids)):
            raise ValueError('Retired units cannot remain in the active source catalog.')
        self.base_next_cluster_id = _integer(manifest['next_cluster_id'], 'Next cluster ID')
        if self.base_next_cluster_id <= max(self.unit_ids):
            raise ValueError('Cluster allocator collides with the complete source catalog.')
        intervals = np.asarray(manifest['valid_intervals'])
        if (
            intervals.ndim != 2
            or intervals.shape[1] != 2
            or not len(intervals)
            or intervals.dtype.kind not in 'iu'
        ):
            raise ValueError('Valid acquisition intervals must be integer [start, end) pairs.')
        if (
            np.any(intervals[:, 0] < 0)
            or np.any(intervals[:, 1] > samples)
            or np.any(intervals[:, 1] <= intervals[:, 0])
            or np.any(intervals[1:, 0] < intervals[:-1, 1])
        ):
            raise ValueError('Invalid or overlapping acquisition intervals.')
        self.global_ids = np.load(
            _safe_file(self.path, manifest['global_spike_ids_file']), mmap_mode='r'
        )
        if self.global_ids.dtype != np.int64 or self.global_ids.shape != (n,):
            raise ValueError('Global spike IDs must be a one-dimensional int64 mapping.')
        if (
            np.any(self.global_ids < 0)
            or np.any(self.global_ids >= full_n)
            or np.any(self.global_ids[1:] <= self.global_ids[:-1])
        ):
            raise ValueError('Global spike IDs must be sorted, unique source row indices.')
        windows = np.load(_safe_file(self.path, manifest['windows_file']), mmap_mode='r')
        if (
            windows.ndim != 2
            or windows.shape[1] != 2
            or not len(windows)
            or windows.dtype != np.int64
        ):
            raise ValueError('Evidence windows must be int64 sample intervals.')
        if (
            np.any(windows[:, 0] < 0)
            or np.any(windows[:, 1] > samples)
            or np.any(windows[:, 1] <= windows[:, 0])
            or np.any(windows[1:, 0] < windows[:-1, 1])
        ):
            raise ValueError('Invalid or overlapping evidence windows.')
        for start, stop in windows:
            if not any(left <= start and stop <= right for left, right in intervals):
                raise ValueError('Evidence windows cross unsupported acquisition gaps.')
        for name, digest in manifest.get('bounded_files', {}).items():
            _validate_digest(digest)
            if _hash_file(_safe_file(self.path, name)) != digest:
                raise ValueError(f'Bounded package integrity check failed: {name}.')
        hashed_files = manifest.get('bounded_files', {})
        if not {
            BASE_ASSIGNMENTS,
            manifest['global_spike_ids_file'],
            manifest['windows_file'],
            'spike_times.npy',
        } <= set(hashed_files):
            raise ValueError('Bounded manifest lacks required immutable array digests.')
        self.base_assignments = np.load(self.path / BASE_ASSIGNMENTS, mmap_mode='r')
        if (
            self.base_assignments.shape != (n,)
            or self.base_assignments.dtype.kind not in 'iu'
            or not set(np.unique(self.base_assignments)) <= set(self.unit_ids)
        ):
            raise ValueError('Immutable bounded assignments do not match the full catalog.')
        self.metadata_schema = validate_schema(
            manifest.get('metadata_schema', {'version': 1, 'tables': []})
        )
        if manifest.get('metadata_policy') not in (None, POLICY):
            raise ValueError('Unsupported bounded metadata policy.')
        self.base_metadata = normalize_metadata(
            manifest.get('base_metadata', manifest.get('metadata', {}))
        )
        if any(not set(values) <= set(self.unit_ids) for values in self.base_metadata.values()):
            raise ValueError('Base metadata refers to units outside the full source catalog.')
        bounded_times = np.load(self.path / 'spike_times.npy', mmap_mode='r').reshape(-1)
        if (
            bounded_times.shape != (n,)
            or bounded_times.dtype.kind not in 'iu'
            or np.any(bounded_times[1:] < bounded_times[:-1])
        ):
            raise ValueError('Bounded spike sample coordinates have invalid alignment/order.')
        window_ids = np.searchsorted(windows[:, 0], bounded_times, side='right') - 1
        if np.any(window_ids < 0) or np.any(bounded_times >= windows[window_ids, 1]):
            raise ValueError('Bounded spikes lie outside the recorded evidence windows.')
        self.attributes = {}
        from .parent_history import TOKENS, load_selected

        self.parent_history, tokens = load_selected(
            self.path, manifest, self.global_ids, self.base_assignments
        )
        if tokens is not None:
            self.attributes[TOKENS] = tokens
        for name in ('amplitudes.npy', 'spike_templates.npy'):
            if (self.path / name).exists():
                self.attributes[name] = np.load(self.path / name, mmap_mode='r')
        for name in self.capabilities['predicate_split_attributes']:
            array = self.attributes.get(name)
            if (
                array is None
                or name not in identity['arrays']
                or not (array.ndim == 1 or array.shape[1:] == (1,))
                or len(array) != n
                or array.dtype.kind not in 'iuf'
            ):
                raise ValueError(
                    f'Bounded predicate attribute is not available as a source scalar: {name}.'
                )
        self.assignments = np.asarray(self.base_assignments, dtype=np.int64).copy()
        self.metadata = copy.deepcopy(self.base_metadata)
        self._events = freeze([])
        self.extra_documents = {}
        if 'proposition_documents' not in manifest and any(
            (self.path / name).exists() for name in ('curation.json', 'curation_review.json')
        ):
            raise ValueError(
                'Legacy bounded propositions have no preparation binding; reprepare the source.'
            )
        self.proposition_documents = manifest.get('proposition_documents', {})
        if not isinstance(self.proposition_documents, dict) or set(self.proposition_documents) - {
            'curation.json',
            'curation_review.json',
        }:
            raise ValueError('Invalid bounded proposition document inventory.')
        for name, item in self.proposition_documents.items():
            expected_name = (
                '_phy_curation_review_base.json' if name == 'curation_review.json' else name
            )
            if (
                not isinstance(item, dict)
                or set(item) != {'filename', 'sha256'}
                or item['filename'] != expected_name
                or hashed_files.get(expected_name) != item['sha256']
            ):
                raise ValueError('Proposition documents must have immutable preparation digests.')
            _validate_digest(item['sha256'])
            value = _read_json(_safe_file(self.path, expected_name))
            if not isinstance(value, dict):
                raise ValueError('Proposition documents must contain JSON objects.')
            if name == 'curation_review.json':
                self.extra_documents[name] = value
        if (
            'curation.json' in self.proposition_documents
            and 'curation_review.json' not in self.extra_documents
        ):
            from phy.cluster._propositions import encode_review_mapping

            self.extra_documents['curation_review.json'] = encode_review_mapping(
                {}, source_sha256=self.proposition_documents['curation.json']['sha256']
            )
        self.validate_proposition_documents()
        self.next_cluster_id = self.base_next_cluster_id
        self.checkpoint_path = None
        self._expected_pointer = None
        pointer_path = self.path / '.phy-curation' / 'current.json'
        if pointer_path.exists():
            self._load_checkpoint(pointer_path)
        if self.metadata_policy is None:
            warnings.warn(
                'Legacy bounded metadata preserves inherited values; use '
                'migrate_metadata() to adopt membership-scoped metadata.',
                UserWarning,
                stacklevel=2,
            )

        self._reset_runtime()

    def _reset_runtime(self):
        from phylib.io.array import _spikes_per_cluster

        from .runtime import SemanticState

        self._runtime = SemanticState.from_session(self)
        self.metadata = self._runtime.metadata
        self._assignment_groups = _spikes_per_cluster(self.assignments)
        for rows in self._assignment_groups.values():
            rows.flags.writeable = False
        self._transitions = OrderedDict()
        self._transition_bytes = 0
        self.history_cache_bytes = getattr(self, 'history_cache_bytes', HISTORY_CACHE_BYTES)
        self._prepared = None
        self._catalog_cache = None
        self.last_changed_groups = {}

    def validate_proposition_documents(self):
        """Keep producer input and its inherited ledger bound to preparation."""
        for name, item in self.proposition_documents.items():
            path = _safe_file(self.path, item['filename'])
            if not path.is_file() or _hash_file(path) != item['sha256']:
                raise ValueError(f'Bounded proposition document changed: {name}.')
        if 'proposition_documents' in self.manifest:
            for name in ('curation.json',):
                if name not in self.proposition_documents and (self.path / name).exists():
                    raise ValueError('Unbound bounded proposition document.')
        review = self.extra_documents.get('curation_review.json')
        has_review = 'curation_review.json' in self.extra_documents
        if has_review and 'proposition_documents' not in self.manifest:
            raise ValueError(
                'Legacy bounded reviews have no preparation binding; reprepare the source.'
            )
        if 'curation.json' in self.proposition_documents and not isinstance(review, dict):
            raise ValueError('Bounded proposition checkpoints require a review ledger mapping.')
        if has_review:
            from phy.cluster._propositions import decode_review_mapping

            source, _ = decode_review_mapping(review)
            expected = self.proposition_documents.get('curation.json', {}).get('sha256')
            if (
                source.get('filename') != 'curation.json'
                or expected is None
                or source.get('sha256') != expected
            ):
                raise ValueError('Bounded review source filename/hash does not match preparation.')

    @property
    def retired_units(self):
        """Cumulative retirement history, without retargeting source suggestions."""
        result = copy.deepcopy(self.manifest.get('retired_units', {}))
        # Events have already passed the complete-unit journal validator.
        if hasattr(self, '_runtime'):
            return copy.deepcopy(self._catalog_projection()[0])
        interpret_events(self.unit_ids, self.base_metadata, self.events, self.parent_history)
        for event in self.events:
            if event['operation'] == 'merge':
                for parent in event['parents']:
                    result[str(parent)] = {'operation': 'merge', 'replacements': [event['target']]}
            elif event['operation'] == 'threshold_split':
                result[str(event['parent'])] = {
                    'operation': 'threshold_split',
                    'replacements': list(event['children']),
                }
            elif event['operation'] == 'restore_parents':
                result[str(event['target'])] = {
                    'operation': 'restore_parents',
                    'replacements': list(event['children']),
                }
        return result

    @property
    def restored_parent_ids(self):
        """Display origins for fresh restored identities still in the live catalog."""
        if hasattr(self, '_runtime'):
            return dict(self._catalog_projection()[1])
        active, _, _ = interpret_events(
            self.unit_ids, self.base_metadata, self.events, self.parent_history
        )
        result = {}
        for event in self.events:
            if event['operation'] == 'restore_parents':
                original = (
                    [ref['unit'] for ref in event['parent_references']]
                    if event['version'] in (4, 5, 6, 7)
                    else self.events[event['merge_event_index']]['parents']
                )
                result.update(dict(zip(event['children'], original, strict=True)))
        return {child: parent for child, parent in result.items() if child in active}

    def _catalog_projection(self):
        key = self._runtime.membership_key
        if self._catalog_cache is not None and self._catalog_cache[0] is key:
            return self._catalog_cache[1:]
        retired = copy.deepcopy(self.manifest.get('retired_units', {}))
        origins = {}
        for event in self.events:
            operation = event['operation']
            parents = (
                event['parents']
                if operation == 'merge'
                else [event['parent']]
                if operation == 'threshold_split'
                else [event['target']]
                if operation == 'restore_parents'
                else []
            )
            children = [event['target']] if operation == 'merge' else event.get('children', [])
            for parent in parents:
                retired[str(parent)] = {'operation': operation, 'replacements': list(children)}
            if operation == 'restore_parents':
                original = (
                    [ref['unit'] for ref in event['parent_references']]
                    if event['version'] in (4, 5, 6, 7)
                    else self.events[event['merge_event_index']]['parents']
                )
                origins.update(dict(zip(children, original, strict=True)))
        for unit in self._runtime.active:
            retired.pop(str(unit), None)
        origins = {
            child: parent
            for child, parent in origins.items()
            if child in self._runtime.active and child != parent
        }
        self._catalog_cache = (key, retired, origins)
        return retired, origins

    @staticmethod
    def _assignments_sha256(values):
        """SHA-256 of a 1-D assignment array as canonical little-endian int64 bytes.

        A contiguous native little-endian int64 array (the validated projection) is
        hashed in place through a memoryview; any other layout is converted in
        bounded chunks, never as a second full-size array.
        """
        values = np.asarray(values)
        if values.ndim != 1 or values.dtype.kind not in 'iu':
            raise ValueError('Assignment digests require a one-dimensional integer array.')
        digest = hashlib.sha256()
        if values.dtype == np.dtype('<i8') and values.flags.c_contiguous:
            digest.update(memoryview(values).cast('B'))
            return digest.hexdigest()
        if values.dtype.kind == 'u' and values.size and int(values.max()) > np.iinfo(np.int64).max:
            raise ValueError('Assignment values exceed the canonical int64 range.')
        step = 1 << 20
        for start in range(0, len(values), step):
            chunk = np.ascontiguousarray(values[start : start + step], dtype='<i8')
            digest.update(memoryview(chunk).cast('B'))
        return digest.hexdigest()

    def _validated_state(
        self, assignments, metadata, events, next_cluster_id, *, assignments_sha256=None
    ):
        """Project the journal once and check it against stored state.

        Full (v1) checkpoints pass ``assignments``; compact (v2) checkpoints pass
        ``assignments=None`` and the canonical digest of the saved projection.
        """
        self._validate_event_capabilities(events)
        _, projected_metadata, minimum = interpret_events(
            self.unit_ids, self.base_metadata, events, self.parent_history
        )
        if assignments is None and assignments_sha256 is None:
            raise ValueError('Checkpoint has neither assignments nor an assignment digest.')
        if assignments_sha256 is not None:
            _validate_digest(assignments_sha256)
        projected = project_assignments(
            self.base_assignments, events, self.attributes, self.parent_history
        )
        if assignments is not None:
            values = np.asarray(assignments)
            if values.dtype.kind not in 'iu' or values.shape != projected.shape:
                raise ValueError('Checkpoint assignments have invalid shape or dtype.')
            if not np.array_equal(values, projected):
                raise ValueError(
                    'Checkpoint assignments disagree with semantic journal projection.'
                )
        if (
            assignments_sha256 is not None
            and self._assignments_sha256(projected) != assignments_sha256
        ):
            raise ValueError(
                'Checkpoint assignment digest disagrees with semantic journal projection.'
            )
        if normalize_metadata(metadata) != projected_metadata:
            raise ValueError('Checkpoint metadata disagrees with semantic journal projection.')
        minimum = max(minimum, self.base_next_cluster_id)
        next_cluster_id = _integer(next_cluster_id, 'Next cluster ID')
        if next_cluster_id < minimum:
            raise ValueError('Checkpoint allocator collides with journal IDs.')
        return projected, projected_metadata, next_cluster_id

    def _load_checkpoint(self, pointer_path):
        pointer = _read_json(pointer_path)
        generation = _safe_file(pointer_path.parent / 'generations', pointer['generation'])
        descriptor = _read_json(generation / 'checkpoint.json')
        if _digest(descriptor) != pointer['sha256']:
            raise ValueError('Checkpoint commit pointer digest is invalid.')
        if not isinstance(descriptor, dict):
            raise ValueError('Checkpoint descriptor must be a JSON object.')
        version = descriptor.get('version')
        # Version 2 (compact) stores no assignment array; readers predating it
        # reject any version other than 1, so they fail closed on compact saves.
        if type(version) is not int or version not in (1, 2):
            raise ValueError('Unsupported checkpoint descriptor version.')
        if descriptor.get('manifest_sha256') != _digest(self.manifest):
            raise ValueError('Checkpoint belongs to a different bounded manifest.')
        files = descriptor.get('files')
        if not isinstance(files, dict):
            raise ValueError('Incomplete checkpoint file inventory.')
        for name, digest in files.items():
            _validate_digest(digest)
            if _hash_file(_safe_file(generation, name)) != digest:
                raise ValueError(f'Checkpoint corruption: {name}.')
        required = {'journal.json', 'metadata.json'}
        assignments_sha256 = None
        if version == 1:
            required.add('spike_clusters.npy')
        else:
            stored = descriptor.get('assignments')
            if (
                not isinstance(stored, dict)
                or set(stored) != {'encoding', 'dtype', 'shape', 'sha256'}
                or stored['encoding'] != 'journal_projection'
                or stored['dtype'] != '<i8'
                or stored['shape'] != [len(self.base_assignments)]
            ):
                raise ValueError('Compact checkpoint assignment record is invalid.')
            assignments_sha256 = _validate_digest(stored['sha256'])
            if 'spike_clusters.npy' in files:
                raise ValueError('Compact checkpoints must not inventory an assignment array.')
            if not {'metadata_policy', 'metadata_schema', 'metadata_provenance'} <= set(
                descriptor
            ):
                raise ValueError('Compact checkpoint lacks metadata policy/schema/provenance.')
        if not required <= set(files):
            raise ValueError('Incomplete checkpoint file inventory.')
        events = _read_json(generation / 'journal.json')
        for event in events:
            if event.get('operation') in ('threshold_split', 'restore_parents'):
                event['metadata'] = normalize_metadata(event['metadata'])
        metadata = _read_json(generation / 'metadata.json')
        assignments = (
            np.load(generation / 'spike_clusters.npy', mmap_mode='r') if version == 1 else None
        )
        values, metadata, next_id = self._validated_state(
            assignments,
            metadata,
            events,
            descriptor['next_cluster_id'],
            assignments_sha256=assignments_sha256,
        )
        self.assignments, self.metadata = values, metadata
        self._events = freeze(events)
        if 'metadata_policy' in descriptor and (
            descriptor['metadata_policy'] != self.metadata_policy
            or descriptor.get('metadata_schema') != self.effective_metadata_schema
            or descriptor.get('metadata_provenance') != self.metadata_provenance
        ):
            raise ValueError(
                'Checkpoint metadata policy/schema/provenance disagrees with journal.'
            )
        self.next_cluster_id = next_id
        self.checkpoint_path = generation
        self._expected_pointer = copy.deepcopy(pointer)
        documents = descriptor.get('extra_documents', [])
        if (
            not isinstance(documents, list)
            or any(not isinstance(name, str) for name in documents)
            or len(set(documents)) != len(documents)
            or not set(documents) <= set(descriptor['files'])
            or set(documents)
            & {'checkpoint.json', 'spike_clusters.npy', 'journal.json', 'metadata.json'}
        ):
            raise ValueError('Extra checkpoint documents must be in the hash inventory.')
        self.extra_documents = {
            name: _read_json(_safe_file(generation, name)) for name in documents
        }
        self.validate_proposition_documents()

    @property
    def events(self):
        """Immutable JSON-compatible journal records, safe to share in history."""
        return self._events

    def snapshot(self):
        return {
            'assignments': self.assignments.copy(),
            'metadata': thaw(self.metadata),
            'events': thaw(self.events),
            'next_cluster_id': self.next_cluster_id,
        }

    def journal_state(self):
        """Return a compact history prefix without copying bounded spike arrays.

        Commands append event dictionaries and never modify earlier events. The
        tuple shares those immutable event records between history entries.
        """
        return {'events': tuple(self.events), 'next_cluster_id': self.next_cluster_id}

    def restore_journal(self, state):
        """Apply cached inverse/forward patches; validate unknown prefixes in full."""
        events = list(state['events'])
        next_id = _integer(state['next_cluster_id'], 'Next cluster ID')
        common = 0
        for previous, following in zip(self.events, events):
            if previous is not following:
                break
            common += 1
        steps = [(event, False) for event in reversed(self.events[common:])]
        steps += [(event, True) for event in events[common:]]
        transitions, semantic = [], self._runtime
        for event, forward in steps:
            transition = self._transitions.get(id(event))
            if transition is None or transition.event is not event:
                break
            expected = transition.before if forward else transition.after
            if semantic is not expected:
                break
            semantic = transition.after if forward else transition.before
            transitions.append((transition, forward))
        else:
            if next_id < max(semantic.next_id, self.base_next_cluster_id):
                raise ValueError('History allocator collides with semantic journal IDs.')
            changed = set()
            for transition, forward in transitions:
                self._apply_transition(transition, forward)
                changed.update(transition.old_groups)
                changed.update(transition.new_groups)
            self.last_changed_groups = {
                cluster: self._assignment_groups[cluster]
                for cluster in changed
                if cluster in self._assignment_groups
            }
            self._events = freeze(events)
            self.next_cluster_id = max(self.next_cluster_id, next_id)
            self._prepared = None
            return
        # Eviction, deserialized history, and arbitrary externally supplied states
        # retain the independent replay path. Nothing is mutated until it succeeds.
        self._validate_event_capabilities(events)
        _, metadata, minimum = interpret_events(
            self.unit_ids, self.base_metadata, events, self.parent_history
        )
        if next_id < max(minimum, self.base_next_cluster_id):
            raise ValueError('History allocator collides with semantic journal IDs.')
        assignments = project_assignments(
            self.base_assignments, events, self.attributes, self.parent_history
        )
        self.assignments, self.metadata = assignments, metadata
        self._events = freeze(events)
        self.next_cluster_id = max(self.next_cluster_id, next_id)
        self._reset_runtime()
        self.last_changed_groups = self._assignment_groups

    def close(self):
        """Release file-backed bounded readers independently of the GUI model."""
        for array in (self.global_ids, self.base_assignments, *self.attributes.values()):
            mapping = getattr(array, '_mmap', None)
            if mapping is not None and not mapping.closed:
                mapping.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def restore(self, snapshot):
        assignments, metadata, next_id = self._validated_state(**snapshot)
        self.assignments, self.metadata = assignments, metadata
        self._events = freeze(snapshot['events'])
        self.next_cluster_id = next_id
        self._reset_runtime()

    @property
    def membership_revision(self):
        """Opaque identity shared by metadata-only transitions and their undo."""
        return self._runtime.membership_key

    def membership_snapshot(self, unit_ids=None):
        """Return authoritative immutable expressions without replaying the journal."""
        if unit_ids is None:
            unit_ids = self._runtime.active
        return {
            int(unit): self._runtime.active[int(unit)].expression
            for unit in unit_ids
            if int(unit) in self._runtime.active
        }

    def membership_counts(self, unit_ids=None):
        """Known all-row counts, including inherited parents; genuine new splits are unknown."""
        if unit_ids is None:
            unit_ids = self._runtime.active
        return {
            int(unit): self._runtime.active[int(unit)].count
            for unit in unit_ids
            if int(unit) in self._runtime.active
        }

    def _prepare_event(self, event):
        from .parent_history import MembershipMemo
        from .runtime import Transition

        prepared = self._prepared
        if (
            prepared is not None
            and prepared.before is self._runtime
            and prepared.allocator == self.next_cluster_id
            and prepared.event == event
        ):
            return prepared
        # Own a detached event before retaining its immutable dictionaries in
        # expression/lineage nodes; caller mutation must never change committed state.
        # Reject cyclic/non-JSON payloads before recursively freezing records.
        _json_bytes(event)
        event = freeze(copy.deepcopy(event))
        if (
            event.get('operation') == 'restore_parents'
            and self.parent_history is not None
            and event.get('version') != 7
        ):
            self.restore_parent_groups(
                event['target'],
                recursive=event.get('recursive', False),
                origin_node=event.get('earlier_origin'),
            )
        semantic = self._runtime.advance(
            self, event, len(self.events), self.events, allocator=self.next_cluster_id
        )
        operation = event['operation']
        parents = (
            event['parents']
            if operation == 'merge'
            else [event['parent']]
            if operation == 'threshold_split'
            else [event['target']]
            if operation == 'restore_parents'
            else []
        )
        empty = np.empty(0, dtype=np.int64)
        old = {parent: self._assignment_groups.get(parent, empty) for parent in parents}
        new = {}
        if operation == 'merge':
            rows = np.concatenate(list(old.values()))
            rows.sort()
            new[event['target']] = rows
        elif operation == 'threshold_split':
            rows = old[event['parent']]
            predicate = event['predicate']
            values = self.attributes.get(predicate['attribute'])
            if values is None:
                raise ValueError('Full-source threshold attribute is unavailable.')
            selected = evaluate_predicate(np.asarray(values).reshape(-1)[rows], predicate)
            new = dict(zip(event['children'], (rows[~selected], rows[selected]), strict=True))
        elif operation == 'restore_parents':
            if event['version'] == 7:
                from .identity_restore import plan

                _, parts = plan(self._runtime, event['target'], self.parent_history)
            else:
                _, parts = self._runtime.restore_nodes(
                    event['target'],
                    event.get('recursive', event['version'] == 4),
                    catalog=self.parent_history,
                    origin_node=event.get('earlier_origin'),
                )
            expressions = [part.expression for part in parts]
            rows = old[event['target']]
            gathered = [[] for _ in parts]
            size = _restore_batch_size(expressions, len(self.attributes))
            for start in range(0, len(rows), size):
                chunk = rows[start : start + size]
                base = self.base_assignments[chunk]
                values = {
                    name: np.asarray(attribute).reshape(-1)[chunk]
                    for name, attribute in self.attributes.items()
                }
                covered = np.zeros(len(chunk), dtype=bool)
                memo = MembershipMemo(
                    self.parent_history['binding'] if self.parent_history else None
                )
                for i, expression in enumerate(expressions):
                    mask = _membership_mask(
                        expression,
                        base,
                        values,
                        memo,
                    )
                    if np.any(covered & mask):
                        raise ValueError('Restored source parent memberships overlap.')
                    covered |= mask
                    gathered[i].append(chunk[mask])
                if not covered.all():
                    raise ValueError('Restored source parents do not partition the target.')
            new = {
                child: np.concatenate(parts) if parts else empty
                for child, parts in zip(event['children'], gathered, strict=True)
            }
        for rows in new.values():
            rows.flags.writeable = False
        prepared = Transition(event, self._runtime, semantic, old, new, self.next_cluster_id)
        self._prepared = prepared
        return prepared

    def _apply_transition(self, transition, forward=True):
        old, new = (
            (transition.old_groups, transition.new_groups)
            if forward
            else (transition.new_groups, transition.old_groups)
        )
        for cluster, rows in new.items():
            self.assignments[rows] = cluster
        for cluster in old:
            self._assignment_groups.pop(cluster, None)
        self._assignment_groups.update(
            {cluster: rows for cluster, rows in new.items() if len(rows)}
        )
        self._runtime = transition.after if forward else transition.before
        self.metadata = self._runtime.metadata

    def _append(self, event):
        transition = self._prepare_event(event)
        self._apply_transition(transition)
        self._events = freeze(self.events + [transition.event])
        self.next_cluster_id = max(self.next_cluster_id, transition.after.next_id)
        self._transitions[id(transition.event)] = transition
        self._transition_bytes += transition.nbytes
        while self._transitions and self._transition_bytes > self.history_cache_bytes:
            _, discarded = self._transitions.popitem(last=False)
            self._transition_bytes -= discarded.nbytes
        self._prepared = None
        self.last_changed_groups = transition.new_groups
        return thaw(transition.event)

    def _require_capability(self, operation, predicate=None):
        if operation == 'threshold_split':
            predicate = validate_predicate(predicate)
            if predicate['attribute'] not in self.capabilities['predicate_split_attributes']:
                raise ValueError(
                    'Predicate split capability is unavailable in this bounded package.'
                )
        elif not self.capabilities.get(operation, False):
            raise ValueError(
                f'{operation.capitalize()} capability is disabled in this bounded package.'
            )

    def _validate_event_capabilities(self, events):
        policy = self.manifest.get('metadata_policy') == POLICY
        for event in events:
            if isinstance(event, dict):
                operation = event.get('operation')
                if operation == 'metadata_policy':
                    if policy:
                        raise ValueError('Metadata policy migration has already been applied.')
                    policy = True
                elif operation in ('merge', 'label', 'threshold_split'):
                    if event.get('version') != (2 if policy else 1):
                        raise ValueError('Semantic event version disagrees with metadata policy.')
                    self._require_capability(operation, event.get('predicate'))
                elif operation == 'restore_parents':
                    self._require_capability(operation)
                    if not policy or event.get('version') not in (3, 4, 5, 6, 7):
                        raise ValueError(
                            'Restore parents requires current metadata policy/version.'
                        )
                    if event.get('source_revision') != self.manifest['source']['revision']:
                        raise ValueError('Restore source revision disagrees with preparation.')

    @property
    def metadata_policy(self):
        return (
            self._runtime.policy
            if hasattr(self, '_runtime')
            else self._metadata_policy(self.events)
        )

    def _metadata_policy(self, events):
        return (
            POLICY
            if (
                self.manifest.get('metadata_policy') == POLICY
                or any(e['operation'] == 'metadata_policy' for e in events)
            )
            else None
        )

    @property
    def effective_metadata_schema(self):
        if hasattr(self, '_runtime'):
            return complete_schema(self._runtime.schema, self.metadata)
        return self._metadata_schema(self.events, self.metadata)

    def _metadata_schema(self, events, metadata):
        schema = self.metadata_schema
        for event in events:
            if event['operation'] == 'metadata_policy':
                schema = event['schema']
        return complete_schema(schema, metadata)

    @property
    def metadata_provenance(self):
        return self._metadata_provenance(self.events)

    def _metadata_provenance(self, events):
        result = copy.deepcopy(self.manifest.get('metadata_provenance', {'history': []}))
        metadata = copy.deepcopy(self.base_metadata)
        for index, event in enumerate(events):
            operation = event['operation']
            if operation in ('merge', 'threshold_split', 'restore_parents'):
                parents = (
                    event['parents']
                    if operation == 'merge'
                    else [event['target'] if operation == 'restore_parents' else event['parent']]
                )
                children = [event['target']] if operation == 'merge' else event['children']
                result.setdefault('history', []).append(
                    {
                        'operation': operation,
                        'source_revision': self.manifest['source']['revision'],
                        'event_index': index,
                        **(
                            {'predicate': copy.deepcopy(event['predicate'])}
                            if operation == 'threshold_split'
                            else {}
                        ),
                        'parents': parents,
                        'children': children,
                        'parent_metadata': {
                            field: {str(unit): values.get(unit) for unit in parents}
                            for field, values in metadata.items()
                        },
                        **(
                            {
                                key: copy.deepcopy(event[key])
                                for key in (
                                    'merge_event_index',
                                    'merge_prefix_sha256',
                                    'source_revision',
                                )
                            }
                            if operation == 'restore_parents'
                            else {}
                        ),
                        **(
                            {'parent_references': copy.deepcopy(event['parent_references'])}
                            if operation == 'restore_parents' and event['version'] in (4, 5, 6, 7)
                            else {}
                        ),
                        'policy': POLICY if event['version'] >= 2 else 'legacy_inherited',
                    }
                )
            elif operation == 'label' or operation == 'metadata_policy':
                result.setdefault('history', []).append(copy.deepcopy(event))
            # Event metadata is already resolved and validated. Scan it once
            # instead of replaying every prefix of a potentially long journal.
            if operation in ('merge', 'threshold_split', 'restore_parents'):
                for values in metadata.values():
                    for parent in parents:
                        values.pop(parent, None)
                for field, resolved in event['metadata'].items():
                    values = {event['target']: resolved} if operation == 'merge' else resolved
                    metadata.setdefault(field, {}).update(copy.deepcopy(values))
            elif operation == 'label':
                values = metadata.setdefault(event['field'], {})
                for unit in event['ids']:
                    values[unit] = copy.deepcopy(event['value'])
            elif operation == 'metadata_policy':
                _, metadata, _ = interpret_events(
                    self.unit_ids, self.base_metadata, events[: index + 1], self.parent_history
                )
        return result

    def migrate_metadata(self, source_params=None):
        """Explicitly clear ambiguous inherited values; retain label journal intent.

        The original manifest and generations remain immutable. Saving commits a
        policy transition and schema in the same atomic generation as assignments.
        Reopen a supervisor after migrating an already-open GUI session.
        """
        if self.metadata_policy == POLICY:
            return None
        from .source import Source

        source_params = source_params or self.manifest.get('source', {}).get('path')
        if not source_params:
            raise ValueError('Migration requires source_params to recover original table names.')
        with Source(
            source_params,
            duration_seconds=self.manifest['num_samples'] / self.manifest['sample_rate'],
            valid_intervals=self.manifest['valid_intervals'],
        ) as source:
            if source.identity != self.manifest['source']['identity']:
                raise ValueError('Migration source identity does not match preparation.')
            if source.revision != self.manifest['source']['revision']:
                raise ValueError('Migration source revision does not match preparation.')
            if source.metadata != self.base_metadata:
                raise ValueError('Migration base metadata does not match source metadata.')
            schema = source.metadata_schema
        return self._append(
            {'version': 2, 'operation': 'metadata_policy', 'policy': POLICY, 'schema': schema}
        )

    def preflight_merge(self, parents, target, metadata=None):
        self._require_capability('merge')
        event = {
            'version': 2 if self.metadata_policy else 1,
            'operation': 'merge',
            'parents': [int(i) for i in parents],
            'target': _integer(target, 'Target ID'),
            'metadata': (
                dict.fromkeys(set(self.metadata) | {'group'})
                if self.metadata_policy
                else copy.deepcopy(metadata or {})
            ),
        }
        if event['target'] < self.next_cluster_id:
            raise ValueError('Merge target is below the complete catalog allocator.')
        self._prepare_event(event)
        return event

    def record_merge(self, parents, target, metadata=None):
        return self._append(self.preflight_merge(parents, target, metadata))

    def earlier_parent_partitions(self, target):
        """Ordered, provenance-bearing choices; uncertified predicate cuts return none."""
        from .history_restore import alternatives

        return alternatives(self.parent_history, self._runtime.active[int(target)].expression)

    def restore_parent_plan(self, target, *, recursive=False, origin_node=None, original=False):
        """Return authenticated historical parent references and exact expressions."""
        target = _integer(target, 'Restore target ID')
        if original:
            from .identity_restore import plan

            index, nodes = plan(self._runtime, target, self.parent_history)
        else:
            index, nodes = self._runtime.restore_nodes(
                target, recursive, catalog=self.parent_history, origin_node=origin_node
            )
        if original or recursive or index < 0 or self.parent_history is not None:
            refs = [{'unit': node.unit, 'event_index': node.index} for node in nodes]
        else:
            # Legacy immediate aliases use their then-live IDs in this public API.
            from .live_summaries import membership_expressions

            historical = {}
            membership_expressions(self.unit_ids, self.events[: index + 1], history=historical)
            created = {unit: event_index for event_index, unit in historical}
            refs = [
                {'unit': parent, 'event_index': created[parent]}
                for parent in self.events[index]['parents']
            ]
        return index, refs, thaw([node.expression for node in nodes])

    def restore_parent_groups(self, target, *, recursive=False, origin_node=None, original=False):
        """Resolve all parents, including leaves with no retained evidence.

        Legacy callers retain immediate-parent semantics. Recursive restoration
        expands recorded merges only; source units and threshold-split children
        remain indivisible historical components.
        """
        from .parent_history import MembershipMemo

        index, refs, expressions = self.restore_parent_plan(
            target, recursive=recursive, origin_node=origin_node, original=original
        )
        rows = self._assignment_groups.get(target, np.empty(0, dtype=np.int64))
        parents = [ref['unit'] for ref in refs]
        if len(set(parents)) != len(parents):
            raise ValueError('Repeated historical parent identity in restoration.')
        gathered = {parent: [] for parent in parents}
        size = _restore_batch_size(expressions, len(self.attributes))
        for start in range(0, len(rows), size):
            chunk = rows[start : start + size]
            base = self.base_assignments[chunk]
            attributes = {name: values[chunk] for name, values in self.attributes.items()}
            memo = MembershipMemo(self.parent_history['binding'] if self.parent_history else None)
            covered = np.zeros(len(chunk), dtype=bool)
            for parent, expression in zip(parents, expressions, strict=True):
                mask = _membership_mask(
                    expression,
                    base,
                    attributes,
                    memo,
                )
                if np.any(mask & covered):
                    raise ValueError('Recorded parents overlap in target membership.')
                covered |= mask
                gathered[parent].append(chunk[mask])
            if not covered.all():
                raise ValueError(
                    'Recorded parents do not exactly partition the target membership.'
                )
        groups = {
            parent: np.concatenate(parts) if parts else np.empty(0, dtype=np.int64)
            for parent, parts in gathered.items()
        }
        if self.parent_history is not None:
            for parent, group in groups.items():
                if not len(group):
                    raise ValueError(
                        f'Historical parent {parent} has no retained evidence; '
                        're-prepare with suitable evidence.'
                    )
        return index, groups

    def restore_parent_counts(self, target, *, recursive=False, origin_node=None):
        """Known full-source historical counts; split scopes stay explicitly unknown."""
        _, refs, _ = self.restore_parent_plan(target, recursive=recursive, origin_node=origin_node)
        _, nodes = self._runtime.restore_nodes(
            target, recursive, catalog=self.parent_history, origin_node=origin_node
        )
        return {ref['unit']: node.count for ref, node in zip(refs, nodes, strict=True)}

    def preflight_restore_original_parents(self, target, *, allocator=None):
        from .identity_restore import event_for

        self._require_capability('restore_parents')
        if not self.metadata_policy:
            raise ValueError('Migrate metadata before restoring merge parents.')
        event = event_for(
            self._runtime,
            self,
            target,
            self.events,
            allocator=max(self.next_cluster_id, allocator or 0),
        )
        self._prepare_event(event)
        return event

    def record_restore_original_parents(self, target):
        return self._append(self.preflight_restore_original_parents(target))

    def preflight_restore_parents(self, target, children, *, recursive=False, origin_node=None):
        self._require_capability('restore_parents')
        if not self.metadata_policy:
            raise ValueError('Migrate metadata before restoring merge parents.')
        index, references, _ = self.restore_parent_plan(
            target, recursive=recursive, origin_node=origin_node
        )
        inherited = self.parent_history is not None
        if inherited:
            self.restore_parent_groups(target, recursive=recursive, origin_node=origin_node)
        children = [_integer(child, 'Restored child ID') for child in children]
        if any(child < self.next_cluster_id for child in children):
            raise ValueError('Restored children collide with the complete catalog allocator.')
        event = {
            'version': 6,
            'operation': 'restore_parents',
            'target': int(target),
            'children': children,
            'merge_event_index': index,
            'merge_prefix_sha256': hash_json(self.events[: index + 1] if index >= 0 else []),
            'source_revision': self.manifest['source']['revision'],
            'metadata': {
                field: dict.fromkeys(children) for field in set(self.metadata) | {'group'}
            },
        }
        event['parent_references'] = references
        event['partition_binding'] = self.parent_history['binding'] if inherited else None
        event['recursive'] = recursive
        from .parent_history import restore_identities

        event.update(
            restore_identities(
                self.parent_history,
                self.events,
                index,
                references,
                self.manifest['source']['revision'],
            )
        )
        if origin_node is not None:
            event['earlier_origin'] = origin_node
        self._prepare_event(event)
        return event

    def record_restore_parents(self, target, children, *, recursive=False, origin_node=None):
        return self._append(
            self.preflight_restore_parents(
                target, children, recursive=recursive, origin_node=origin_node
            )
        )

    def preflight_label(self, field, ids, value):
        self._require_capability('label')
        complete_schema(self.effective_metadata_schema, {**self.metadata, field: {}})
        event = {
            'version': 2 if self.metadata_policy else 1,
            'operation': 'label',
            'field': field,
            'ids': [int(i) for i in ids],
            'value': copy.deepcopy(value),
        }
        self._prepare_event(event)
        return event

    def record_label(self, field, ids, value):
        return self._append(self.preflight_label(field, ids, value))

    def record_threshold_split(self, parent, children, predicate, metadata=None):
        """Apply an explicitly enabled full-source scalar predicate."""
        self._require_capability('threshold_split', predicate)
        children = [int(i) for i in children]
        if any(i < self.next_cluster_id for i in children):
            raise ValueError('Threshold children collide with the complete catalog allocator.')
        return self._append(
            {
                'version': 2 if self.metadata_policy else 1,
                'operation': 'threshold_split',
                'parent': int(parent),
                'children': children,
                'predicate': validate_predicate(predicate),
                'metadata': (
                    {field: dict.fromkeys(children) for field in set(self.metadata) | {'group'}}
                    if self.metadata_policy
                    else normalize_metadata(metadata or {})
                ),
            }
        )

    def preflight_split(self, parent, selected_id, remainder_id, predicate, metadata=None):
        self._require_capability('threshold_split', predicate)
        children = [int(remainder_id), int(selected_id)]
        if any(i < self.next_cluster_id for i in children):
            raise ValueError('Threshold children collide with the complete catalog allocator.')
        event = {
            'version': 2 if self.metadata_policy else 1,
            'operation': 'threshold_split',
            'parent': int(parent),
            'children': children,
            'predicate': validate_predicate(predicate),
            'metadata': (
                {field: dict.fromkeys(children) for field in set(self.metadata) | {'group'}}
                if self.metadata_policy
                else normalize_metadata(metadata or {})
            ),
        }
        self._prepare_event(event)
        return event

    def record_split(self, parent, selected_id, remainder_id, predicate, metadata=None):
        return self._append(
            self.preflight_split(parent, selected_id, remainder_id, predicate, metadata)
        )

    def save(
        self,
        assignments=None,
        metadata=None,
        events=None,
        next_cluster_id=None,
        extra_documents=None,
    ):
        """Validate, flush a generation, then atomically replace its commit pointer."""
        self.validate_proposition_documents()
        live_prefix = self.events if events is None else None
        assignments = self.assignments if assignments is None else assignments
        metadata = self.metadata if metadata is None else metadata
        events = self.events if events is None else events
        next_cluster_id = self.next_cluster_id if next_cluster_id is None else next_cluster_id
        values, metadata, next_id = self._validated_state(
            assignments, metadata, events, next_cluster_id
        )
        if extra_documents is not None and not isinstance(extra_documents, dict):
            raise ValueError('Extra checkpoint documents must be a filename-to-JSON mapping.')
        documents = copy.deepcopy(self.extra_documents)
        if extra_documents is not None:
            documents.update(copy.deepcopy(extra_documents))
        if not isinstance(documents, dict):
            raise ValueError('Extra checkpoint documents must be a filename-to-JSON mapping.')
        for name, value in documents.items():
            _safe_file(self.path, name)
            if name in ('checkpoint.json', 'spike_clusters.npy', 'journal.json', 'metadata.json'):
                raise ValueError('Extra document collides with a checkpoint state file.')
            _json_bytes(value)
        previous_documents = self.extra_documents
        try:
            self.extra_documents = documents
            self.validate_proposition_documents()
        finally:
            self.extra_documents = previous_documents
        root = self.path / '.phy-curation'
        generations = root / 'generations'
        generations.mkdir(parents=True, exist_ok=True)
        _fsync_directory(root)
        _fsync_directory(self.path)
        with _commit_lock(root):
            if _current_pointer(root) != self._expected_pointer:
                raise ValueError(
                    'Bounded curation checkpoint changed in another session; '
                    'reopen the dataset before saving to avoid losing its changes.'
                )
            return self._save_generation(
                generations, values, metadata, events, next_id, documents, live_prefix=live_prefix
            )

    def _save_generation(
        self, generations, values, metadata, events, next_id, documents, live_prefix=None
    ):
        root = generations.parent
        identifier = uuid.uuid4().hex
        stage = generations / f'.{identifier}.tmp'
        final = generations / identifier
        stage.mkdir()
        pointer_tmp = root / f'.current-{identifier}.tmp'
        # Opt-in compact generations (descriptor version 2) store only the journal
        # and the canonical digest of its validated projection; reopening replays
        # the journal from the immutable base assignments. Version 1 stays default.
        compact = os.environ.get('PHY_COMPACT_CHECKPOINTS', '').strip() == '1'
        try:
            state_files = ['journal.json', 'metadata.json']
            if not compact:
                np.save(stage / 'spike_clusters.npy', values)
                # Windows _commit (os.fsync) requires a writable descriptor.
                with (stage / 'spike_clusters.npy').open('r+b') as stream:
                    os.fsync(stream.fileno())
                state_files.insert(0, 'spike_clusters.npy')
            _write_json(stage / 'journal.json', events)
            _write_json(stage / 'metadata.json', metadata)
            for name, value in documents.items():
                _write_json(stage / name, value)
            descriptor = {
                'version': 2 if compact else 1,
                'manifest_sha256': _digest(self.manifest),
                'next_cluster_id': next_id,
                'metadata_policy': self._metadata_policy(events),
                'metadata_schema': self._metadata_schema(events, metadata),
                'metadata_provenance': self._metadata_provenance(events),
                'files': {name: _hash_file(stage / name) for name in (*state_files, *documents)},
                'extra_documents': sorted(documents),
            }
            if compact:
                descriptor['assignments'] = {
                    'encoding': 'journal_projection',
                    'dtype': '<i8',
                    'shape': [len(values)],
                    'sha256': self._assignments_sha256(values),
                }
            _write_json(stage / 'checkpoint.json', descriptor)
            _fsync_directory(stage)
            os.replace(stage, final)
            _fsync_directory(generations)
            pointer = {'generation': identifier, 'sha256': _digest(descriptor)}
            _write_json(pointer_tmp, pointer)
            self.validate_proposition_documents()
            os.replace(pointer_tmp, root / 'current.json')
            _fsync_directory(root)
        except BaseException:
            shutil.rmtree(stage, ignore_errors=True)
            pointer_tmp.unlink(missing_ok=True)
            raise
        newer_edit = live_prefix is not None and self.events is not live_prefix
        same_prefix = events is self.events
        if not newer_edit:
            self.assignments = values
            self.metadata = self._runtime.metadata if same_prefix else metadata
            self.next_cluster_id = next_id
            if not same_prefix:
                self._events = freeze(events)
                self._reset_runtime()
        else:
            self.next_cluster_id = max(self.next_cluster_id, next_id)
        self.checkpoint_path = final
        self.extra_documents = documents
        self._expected_pointer = pointer
        return final
