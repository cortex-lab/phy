"""Explicit, offline backfill from a verified, available revision chain.

Each input is a full sorting, oldest first. Missing baselines or revision links
refuse; journals alone never stand in for row evidence. Originals are read only.
"""

import copy
import json
import shutil
import tempfile
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from .history_frames import FRAME_ROWS, PACK, FrameWriter
from .history_memory import admission, encoded_size, require, wire_admission
from .history_v2 import MAX_METADATA, MAX_RECORDS, validate
from .source import Source, hash_file, hash_json, publish_directory


def migrate_parent_history(
    ancestor_params,
    output_dir,
    *,
    batch_size=65536,
    max_bytes=17179869184,
    memory_bytes=67108864,
    cancel=None,
):
    """Produce a NEW self-contained cumulative sorting from exact ancestor evidence.

    This is an explicit offline operation, with one bounded pass per input plus
    source authentication. No predecessor directory is retained in the output.
    """
    from .curation import POLICY, _digest, _membership_mask, interpret_events, project_assignments
    from .metadata import complete_schema
    from .parent_history import CATALOG, DIRECTORY, MembershipMemo, _json
    from .runtime import SemanticState
    from .streaming import check_cancel

    params = list(ancestor_params)
    if len(params) > 1024:
        raise ValueError('Migration input descriptor budget exceeded.')
    if len(params) < 2:
        raise ValueError('Migration requires available baseline and successor evidence.')
    output = Path(output_dir)
    if output.exists():
        raise FileExistsError(output)
    if memory_bytes < MAX_METADATA + 4096:
        raise ValueError('Migration working memory budget exceeded.')
    batch_size = min(batch_size, FRAME_ROWS, (memory_bytes - MAX_METADATA) // 256)
    temporary = None
    with ExitStack() as stack:
        # Admit ancestor headers/pages cumulatively BEFORE opening another Source.
        # Closing decoded LRUs avoids carrying one 8 MiB cache per ancestor.
        sources, ancestor_wire = [], 0
        from .history_tables import input_size

        for param in params:
            root = Path(param).parent if Path(param).is_file() else Path(param)
            history = root / CATALOG
            if history.exists():
                wire_admission(history.stat().st_size, memory_bytes)
                header = json.loads(history.read_text())
                ancestor_wire += (
                    input_size(header) if '_tables' in header else encoded_size(header)
                )
            wire_admission(ancestor_wire, memory_bytes, reserved=MAX_METADATA)
            source = stack.enter_context(Source(param, batch_size=batch_size))
            from .parent_history import TOKENS

            reader = source.arrays.get(TOKENS)
            if hasattr(reader, 'cache_bytes'):
                reader.cache.clear()
                reader.cached_bytes = reader.cache_bytes = 0
            sources.append(source)
        from ._immutable import retained_bytes

        if retained_bytes(*(s.parent_history for s in sources)) > memory_bytes // 2:
            raise ValueError('Migration ancestor metadata exceeds working budget.')
        ancestor_work = sum(
            admission(s.parent_history, memory_bytes) if s.parent_history else 0 for s in sources
        )
        require(ancestor_work + MAX_METADATA, memory_bytes)
        if any(s.identity != sources[0].identity for s in sources):
            raise ValueError('Migration ancestor row coordinate identity mismatch.')
        journals = []
        nodes, node_runtime, leaves, root_maps = {}, {}, [], []
        journal_fingerprints = [
            hash_file(s.path / '_phy_curation_journal.json')
            if (s.path / '_phy_curation_journal.json').exists()
            else None
            for s in sources
        ]
        round_id = hash_json(
            {
                'domain': 'phy-history-migration-v2',
                'journals': journal_fingerprints,
                'revisions': [s.revision for s in sources],
                'bindings': [
                    s.parent_history['binding'] if s.parent_history else None for s in sources
                ],
            }
        )

        cumulative = [
            (i, s.parent_history)
            for i, s in enumerate(sources)
            if s.parent_history and s.parent_history['version'] == 2
        ]
        base_evidence, base_catalog = cumulative[-1] if cumulative else (None, None)
        retained_rounds = copy.deepcopy(base_catalog['rounds']) if base_catalog else []
        if base_catalog:
            nodes.update(copy.deepcopy(base_catalog['nodes']))
            if any(not set(c['nodes']).issubset(nodes) for _, c in cumulative):
                raise ValueError(
                    'Migration cumulative identity chain is incomplete; provide its missing evidence.'
                )
        imported_maps = [
            {(n['index'], n['unit']): ref for ref, n in s.parent_history['nodes'].items()}
            if s.parent_history and s.parent_history['version'] == 2
            else {}
            for s in sources
        ]

        def register(node, evidence):
            key = (evidence, id(node))
            if key in node_runtime:
                return node_runtime[key]
            imported = imported_maps[evidence].get((node.index, node.unit))
            if imported in nodes:
                retained_nodes.append(node)
                node_runtime[key] = imported
                return imported
            parts = None if node.parts is None else [register(p, evidence) for p in node.parts]
            ref = imported or round_id + ':n:' + str(len(nodes))
            retained_nodes.append(node)
            record = {
                'unit': node.unit,
                'birth_unit': node.unit,
                'birth_event': node.index,
                'index': -2 - len(nodes),
                'parts': parts,
                'atoms': [],
                'count': 0,
            }
            nodes[ref] = record
            node_runtime[key] = ref
            if parts is None:
                leaves.append((ref, evidence, node.expression))
            return ref

        retained_nodes = []
        final_roots = None
        for i, source in enumerate(sources):
            journal = []
            if i + 1 < len(sources):
                successor = sources[i + 1]
                lineage = json.loads((successor.path / '_phy_curation_lineage.json').read_text())
                journal = json.loads((successor.path / '_phy_curation_journal.json').read_text())
                if lineage['parent_revision'] != source.revision or lineage[
                    'journal_sha256'
                ] != _digest(journal):
                    raise ValueError('Migration revision chain or journal binding mismatch.')
                interpret_events(source.unit_ids, source.metadata, journal, source.parent_history)
            journals.append(journal)
            lineage_path = source.path / '_phy_curation_lineage.json'
            lineage = json.loads(lineage_path.read_text()) if lineage_path.exists() else {}
            session = SimpleNamespace(
                parent_history=source.parent_history,
                unit_ids=source.unit_ids,
                manifest={
                    'counts': source.counts,
                    'metadata_policy': lineage.get('metadata_policy', POLICY),
                    'source': {'revision': source.revision},
                },
                base_metadata=source.metadata,
                base_next_cluster_id=source.next_cluster_id,
                metadata_schema=complete_schema(source.metadata_schema, source.metadata),
                _require_capability=lambda *args: None,
                _validate_event_capabilities=lambda *args: None,
            )
            state = SemanticState.initial(session)
            if source.parent_history and source.parent_history['version'] == 2:
                from .history_restore import archived_nodes

                for node in archived_nodes(source.parent_history).values():
                    register(node, i)
            for node in state.active.values():
                register(node, i)
            prefix = []
            for ordinal, event in enumerate(journal):
                state = state.advance(session, event, ordinal, prefix)
                prefix.append(event)
                for node in state.active.values():
                    register(node, i)
            root_maps.append({str(u): register(n, i) for u, n in state.active.items()})
            if i + 1 == len(sources):
                final_roots = root_maps[-1]
        if len(leaves) > 1024 or len(nodes) > MAX_RECORDS:
            raise ValueError('Migration compilation/depth budget exceeded.')
        batch_size = min(
            batch_size,
            max(
                1,
                (memory_bytes - ancestor_work - MAX_METADATA)
                // (512 * len(sources) + 32 * max(1, len(leaves))),
            ),
        )
        row_work = batch_size * (512 * len(sources) + 32 * max(1, len(leaves)))
        require(ancestor_work + row_work, memory_bytes)
        for source in sources:
            source.batch_size = batch_size
        if any(
            output.resolve() == source.path.resolve()
            or source.path.resolve() in output.resolve().parents
            for source in sources
        ):
            raise ValueError('Migration output must be outside all ancestor folders.')
        output.parent.mkdir(parents=True, exist_ok=True)
        temporary = Path(
            tempfile.mkdtemp(prefix='.' + output.name + '.migration-', dir=output.parent)
        )
        try:
            latest = sources[-1]
            copy_bytes = entries = 0
            for source_path in latest.path.rglob('*'):
                if DIRECTORY in source_path.relative_to(latest.path).parts:
                    continue
                entries += 1
                if entries > MAX_RECORDS or source_path.is_symlink():
                    raise ValueError(
                        'Migration copy inventory exceeds bounds or contains a symlink.'
                    )
                if source_path.is_file():
                    copy_bytes += source_path.stat().st_size
            history_upper = min(max_bytes, latest.n_spikes * 2 + MAX_METADATA)
            if shutil.disk_usage(temporary).free < copy_bytes + history_upper:
                raise OSError('Insufficient disk space for admitted migration output and history.')
            shutil.copytree(
                latest.path,
                temporary,
                dirs_exist_ok=True,
                ignore=shutil.ignore_patterns(DIRECTORY),
            )
            (temporary / DIRECTORY).mkdir()
            frames = FrameWriter(
                temporary / PACK,
                max_bytes=max_bytes,
                metadata_reserve=MAX_METADATA,
                memory_bytes=memory_bytes,
            )
            stack.callback(frames.close)
            atoms, keys, frontier, slots, counts = (
                (copy.deepcopy(base_catalog['atoms']) if base_catalog else {}),
                {},
                [],
                {},
                [],
            )
            memberships = {ref: set() for ref, _, _ in leaves}
            batches = [s.iter_batches() for s in sources]
            for start in range(0, latest.n_spikes, batch_size):
                check_cancel(cancel)
                bs = [next(b) for b in batches]
                size = len(bs[-1]['spike_clusters.npy'])
                for i, journal in enumerate(journals[:-1]):
                    projected = project_assignments(
                        bs[i]['spike_clusters.npy'], journal, bs[i], sources[i].parent_history
                    )
                    if not np.array_equal(projected, bs[i + 1]['spike_clusters.npy']):
                        raise ValueError(
                            'Migration ancestor journal does not reproduce successor assignments.'
                        )
                from .parent_history import TOKENS

                if base_catalog:
                    paths = [base_catalog['frontier'][int(t)] for t in bs[base_evidence][TOKENS]]
                else:
                    root = round_id + ':base'
                    atoms.setdefault(root, {'parent': None, 'children': [], 'decision': None})
                    paths = [root] * size
                masks = []
                for ordinal, (ref, evidence, expression) in enumerate(leaves):
                    source = sources[evidence]
                    mask = _membership_mask(
                        expression,
                        bs[evidence]['spike_clusters.npy'],
                        bs[evidence],
                        MembershipMemo(
                            source.parent_history['binding'] if source.parent_history else None
                        ),
                    )
                    masks.append(mask)
                    for row, branch in enumerate(mask):
                        key = (paths[row], ordinal, bool(branch))
                        if key not in keys:
                            if len(atoms) >= MAX_RECORDS:
                                raise ValueError('Migration atom budget exceeded.')
                            wire_admission(
                                encoded_size([atoms, nodes, retained_rounds]) + 4096,
                                memory_bytes,
                                reserved=ancestor_work
                                + row_work
                                + (len(atoms) + 1) * max(1, len(leaves)) * 2048,
                            )
                            atom = round_id + ':a:' + str(len(keys))
                            atoms[atom] = {
                                'parent': paths[row],
                                'children': [],
                                'decision': {
                                    'round': round_id,
                                    'evidence_membership': ordinal,
                                    'branch': int(branch),
                                },
                            }
                            keys[key] = atom
                            if paths[row] is not None:
                                atoms[paths[row]]['children'].append(atom)
                        paths[row] = keys[key]
                values = np.empty(size, dtype=np.uint32)
                for row, atom in enumerate(paths):
                    if atom not in slots:
                        slots[atom] = len(frontier)
                        frontier.append(atom)
                        counts.append(0)
                    values[row] = slots[atom]
                    counts[slots[atom]] += 1
                for (ref, _, _), mask in zip(leaves, masks, strict=True):
                    memberships[ref].update(paths[row] for row in np.flatnonzero(mask))
                metadata_bytes = encoded_size(
                    [atoms, nodes, {r: sorted(m) for r, m in memberships.items()}]
                )
                if metadata_bytes > MAX_METADATA or len(atoms) > MAX_RECORDS:
                    raise ValueError('Migration atom/metadata budget exceeded.')
                frames.write(
                    values,
                    {
                        'spike_clusters.npy': bs[-1]['spike_clusters.npy'].reshape(-1),
                        'spike_templates.npy': bs[-1]['spike_templates.npy'].reshape(-1),
                    },
                )
            frames.close()
            from .history_v2 import descendants, node_order

            resolved_atoms = descendants({'atoms': atoms, 'frontier': frontier})
            for ref in node_order(nodes):
                node = nodes[ref]
                if ref in memberships:
                    node['atoms'] = sorted(memberships[ref])
                node['count'] = (
                    sum(nodes[p]['count'] for p in node['parts'])
                    if node['parts']
                    else sum(counts[t] for a in node['atoms'] for t in resolved_atoms[a])
                )
            last_lineage = json.loads((latest.path / '_phy_curation_lineage.json').read_text())
            last_journal = json.loads((latest.path / '_phy_curation_journal.json').read_text())
            catalog = {
                'version': 2,
                'coordinate_identity': latest.identity,
                'revision': latest.revision,
                'predecessor_revision': last_lineage['parent_revision'],
                'journal': last_journal,
                'journal_sha256': _digest(last_journal),
                'n_rows': latest.n_spikes,
                'dtype': 'uint16',
                'atoms': atoms,
                'frontier': frontier,
                'counts': counts,
                'nodes': nodes,
                'roots': final_roots,
                'rounds': retained_rounds
                + [
                    {
                        'id': round_id,
                        'evidence_revisions': [s.revision for s in sources],
                        'evidence_journal_sha256': journal_fingerprints,
                        'refinement_memberships': [ref for ref, _, _ in leaves],
                        'journals': journals,
                    }
                ],
                'unknown_boundaries': [
                    {
                        'revision': sources[0].revision,
                        'reason': 'Ancestry before available baseline is unknown',
                    }
                ],
                'frames': frames.frames,
                'payload_bytes': (temporary / PACK).stat().st_size,
                'anchors': {
                    name: hash_file(temporary / name)
                    for name in ('spike_clusters.npy', 'spike_templates.npy')
                },
                'tokens_sha256': hash_file(temporary / PACK),
            }
            from .history_restore import equivalence_index

            admission(catalog, memory_bytes, reserved=ancestor_work + row_work)
            catalog['equivalence'] = equivalence_index(catalog)
            catalog['binding'] = hash_json(catalog)
            validate(
                catalog,
                latest.identity,
                latest.revision,
                latest.n_spikes,
                memory_bytes=memory_bytes,
            )
            if len(json.dumps(catalog)) + catalog['payload_bytes'] > max_bytes:
                raise ValueError('Migration output history exceeds disk budget.')
            from .history_tables import persist

            metadata_bytes = persist(temporary / DIRECTORY, catalog)
            if metadata_bytes + catalog['payload_bytes'] > max_bytes:
                raise ValueError('Migration paged history exceeds disk budget.')
            last_lineage['parent_history_binding'] = catalog['binding']
            _json(temporary / '_phy_curation_lineage.json', last_lineage)
            import os

            from .curation import _fsync_directory

            for path in temporary.rglob('*'):
                if path.is_file():
                    with path.open('r+b') as stream:
                        os.fsync(stream.fileno())
            _fsync_directory(temporary / DIRECTORY)
            _fsync_directory(temporary)
            check_cancel(cancel)
            publish_directory(temporary, output)
            temporary = None
            return output
        finally:
            if temporary is not None:
                shutil.rmtree(temporary)
