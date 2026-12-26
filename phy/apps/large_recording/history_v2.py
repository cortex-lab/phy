"""Cumulative atom refinement and immutable membership DAG construction.

All metadata is charged to the catalog cap. The row stream is staged only in
independent compact frames; there is no dense full-source staging assignment.
"""

import copy
import os
import shutil
from pathlib import Path

import numpy as np

from ._immutable import thaw
from .history_frames import (
    FRAME_ROWS,
    PACK,
    BufferedFrames,
    FrameWriter,
    HistoryReader,
    index_heap_bytes,
)
from .history_memory import (
    admission,
    encoded_size,
    history_memory_budget,
    object_admission,
    wire_admission,
)
from .source import close_array, hash_file, hash_json

MAX_DEPTH = 1024
MAX_RECORDS = 65535
MAX_EDGES = 262140
MAX_METADATA = 16777216


def _first_occurrence(values):
    """Distinct values (rows, for 2-D input) in order of first occurrence.

    Returns the values, the index of each one's first occurrence, each input
    row's position among them, and each one's count.
    """
    values = np.asarray(values)
    if len(values) == 0:
        empty = np.zeros(0, dtype=np.int64)
        return values[:0], empty, empty, empty
    unique, first, inverse, counts = np.unique(
        values,
        axis=0 if values.ndim > 1 else None,
        return_index=True,
        return_inverse=True,
        return_counts=True,
    )
    order = np.argsort(first, kind='stable')
    rank = np.empty(len(order), dtype=np.int64)
    rank[order] = np.arange(len(order))
    return unique[order], first[order], rank[inverse.reshape(-1)], counts[order]


def _size(value):
    return encoded_size(value)


def ordered(records, dependencies):
    """Iterative topological order; JSON object key order has no semantics."""
    from collections import deque

    remaining, children = {}, {}
    for key, record in records.items():
        deps = dependencies(record)
        if any(d not in records for d in deps) or len(deps) != len(set(deps)):
            raise ValueError('History missing or repeated graph reference.')
        remaining[key] = len(deps)
        for dep in deps:
            children.setdefault(dep, []).append(key)
    ready = deque(sorted(k for k, n in remaining.items() if not n))
    result = []
    while ready:
        key = ready.popleft()
        result.append(key)
        for child in children.get(key, []):
            remaining[child] -= 1
            if not remaining[child]:
                ready.append(child)
    if len(result) != len(records):
        raise ValueError('History graph contains a cycle.')
    return result


def atom_order(atoms):
    return ordered(atoms, lambda r: [] if r['parent'] is None else [r['parent']])


def node_order(nodes):
    return ordered(nodes, lambda r: r['parts'] or [])


def descendants(catalog):
    """Resolve atom descendants once, bounded by the authenticated metadata cap."""
    admission(catalog)
    return _descendants(catalog)


def _descendants(catalog):
    atoms = catalog['atoms']
    result = {}
    slots = {atom: i for i, atom in enumerate(catalog['frontier'])}
    charged = 0
    for atom in reversed(atom_order(atoms)):
        children = atoms[atom]['children']
        charged += 32 * (sum(len(result[c]) for c in children) if children else 1)
        if charged > MAX_METADATA:
            raise ValueError('History descendant compilation budget exceeded.')
        result[atom] = (
            sorted(t for c in children for t in result[c])
            if children
            else ([slots[atom]] if atom in slots else [])
        )
    return result


def trees(catalog):
    """Bounded compatibility view for legacy semantic interpreters (not persisted)."""
    admission(catalog)
    return _trees(catalog)


def _trees(catalog, sets=None):
    sets = _descendants(catalog) if sets is None else sets
    built = {}
    charged = 0
    for ref in node_order(catalog['nodes']):
        node = catalog['nodes'][ref]
        parts = None if node['parts'] is None else [built[p] for p in node['parts']]
        charged += 64 * (
            sum(len(sets[a]) for a in node['atoms'])
            if parts is None
            else sum(len(p['tokens']) for p in parts)
        )
        if charged > MAX_METADATA:
            raise ValueError('History compatibility view exceeds compilation budget.')
        tokens = (
            sorted({t for a in node['atoms'] for t in sets[a]})
            if parts is None
            else (sorted(t for p in parts for t in p['tokens']))
        )
        built[ref] = {
            'unit': node['unit'],
            'index': node['index'],
            'parts': parts,
            'tokens': tokens,
            'count': node['count'],
        }
    return {u: built[ref] for u, ref in catalog['roots'].items()}


def validate(
    catalog, identity, revision, n_rows, *, memory_bytes=None, metadata_bytes=MAX_METADATA
):
    memory_bytes = history_memory_budget(memory_bytes)
    admission(catalog, memory_bytes)
    value = {k: v for k, v in catalog.items() if k != 'binding'}
    binding = catalog.get('binding')
    if binding != hash_json(value) or _size(catalog) > metadata_bytes:
        raise ValueError('Parent history binding/metadata budget mismatch.')
    if (
        catalog['version'] != 2
        or catalog['dtype'] != 'uint16'
        or catalog['coordinate_identity'] != identity
        or catalog['revision'] != revision
        or catalog['n_rows'] != n_rows
    ):
        raise ValueError('Parent history source/revision mismatch.')
    from .curation import _digest

    if catalog['journal_sha256'] != _digest(catalog['journal']):
        raise ValueError('History journal digest mismatch.')
    for round_record in catalog['rounds']:
        if 'evidence_revisions' not in round_record and 'legacy_binding' not in round_record:
            inputs = {
                k: round_record[k]
                for k in (
                    'coordinate_identity',
                    'predecessor_binding',
                    'source_revision',
                    'revision',
                    'journal_sha256',
                )
            }
            if 'input_roots' in round_record:
                inputs['input_roots'] = round_record['input_roots']
            if round_record['id'] != hash_json(
                {'domain': 'phy-history-round-v2', **inputs}
            ) or inputs['journal_sha256'] != hash_json(round_record['journal']):
                raise ValueError('History round identity/journal mismatch.')
    if len(catalog['frontier']) > MAX_RECORDS or len(set(catalog['frontier'])) != len(
        catalog['frontier']
    ):
        raise ValueError('History frontier budget/uniqueness mismatch.')
    atoms, seen = catalog['atoms'], set()
    if len(atoms) > MAX_RECORDS or len(catalog['nodes']) > MAX_RECORDS:
        raise ValueError('History record budget exceeded.')
    parents = {}
    for atom in atom_order(atoms):
        record = atoms[atom]
        if record['parent'] is not None:
            if record['parent'] not in seen:
                raise ValueError('History atom cycle or forward reference.')
            parents[atom] = record['parent']
        seen.add(atom)
        for child in record['children']:
            if child not in atoms or atoms[child]['parent'] != atom:
                raise ValueError('History atom refinement edge mismatch.')
        depth, cursor = 0, atom
        while cursor in parents:
            depth += 1
            cursor = parents[cursor]
        if depth > MAX_DEPTH:
            raise ValueError('History refinement depth exceeded.')
    if any(a not in atoms or atoms[a]['children'] for a in catalog['frontier']):
        raise ValueError('History frontier contains an internal atom.')
    sets = _descendants(catalog)
    if sum(len(n['parts'] or []) for n in catalog['nodes'].values()) > MAX_EDGES:
        raise ValueError('History graph edge budget exceeded.')
    if len(catalog['counts']) != len(catalog['frontier']) or any(
        type(c) is not int or c <= 0 for c in catalog['counts']
    ):
        raise ValueError('History frontier count dictionary mismatch.')
    if 'representatives' in catalog and (
        len(catalog['representatives']) != len(catalog['frontier'])
        or any(type(r) is not int or not 0 <= r < n_rows for r in catalog['representatives'])
    ):
        raise ValueError('History representative row dictionary mismatch.')
    memberships, seen = {}, set()
    indices = set()
    charged = 0
    for ref in node_order(catalog['nodes']):
        node = catalog['nodes'][ref]
        if node['unit'] != node['birth_unit']:
            raise ValueError('History node birth identity mismatch.')
        if node['index'] >= -1 or node['index'] in indices:
            raise ValueError('History node identity collision.')
        indices.add(node['index'])
        prospective = (
            sum(len(sets.get(a, [])) for a in node['atoms'])
            if node['parts'] is None
            else sum(len(memberships.get(p, [])) for p in node['parts'])
        )
        charged += prospective * 64
        if charged > MAX_METADATA:
            raise ValueError('History validation compilation budget exceeded.')
        if node['parts'] is None:
            if any(a not in atoms for a in node['atoms']):
                raise ValueError('History node refers to absent atom.')
            tokens = [t for a in node['atoms'] for t in sets[a]]
        else:
            if len(node['parts']) < 2 or any(p not in seen for p in node['parts']):
                raise ValueError('History merge cycle, forward reference or missing parent.')
            tokens = [t for p in node['parts'] for t in memberships[p]]
            if node['count'] != sum(catalog['nodes'][p]['count'] for p in node['parts']):
                raise ValueError('History immediate-parent count mismatch.')
        if len(tokens) != len(set(tokens)):
            raise ValueError('History immediate-parent memberships overlap.')
        memberships[ref] = set(tokens)
        if node['count'] != sum(catalog['counts'][t] for t in tokens):
            raise ValueError('History exact node count mismatch.')
        seen.add(ref)
    from .history_validation import validate_rounds

    validate_rounds(catalog, memberships, sets)
    if 'equivalence' in catalog:
        expected = {}
        for ref, slots in memberships.items():
            if catalog['nodes'][ref]['parts']:
                expected.setdefault(hash_json(sorted(slots)), []).append(ref)
        if {k: sorted(v) for k, v in expected.items()} != {
            k: sorted(v) for k, v in catalog['equivalence'].items()
        }:
            raise ValueError('History exact equivalence index mismatch.')
    live = [t for ref in catalog['roots'].values() for t in memberships[ref]]
    if sorted(live) != list(range(len(catalog['frontier']))) or sum(catalog['counts']) != n_rows:
        raise ValueError('History live roots do not partition all rows.')
    frames = catalog['frames']
    if (
        not isinstance(frames, dict)
        or frames['file'] != '_phy_parent_history/frames.idx'
        or frames['record_bytes'] != 96
        or type(frames['count']) is not int
        # Frames hold 1 to FRAME_ROWS rows; an empty history has none.
        or not -(-n_rows // FRAME_ROWS) <= frames['count'] <= n_rows
        or frames['rows'] != n_rows
        or frames['payload_bytes'] != catalog['payload_bytes']
    ):
        raise ValueError('History fixed frame index descriptor mismatch.')
    return catalog


def writer_reserve(batch_size, n_spikes, prior, memory_bytes):
    """The writer's batch and frame sizes and its fixed row-buffer reservation."""
    batch = min(batch_size, max(1, n_spikes), FRAME_ROWS, (memory_bytes // 2) // 512)
    frame_rows = max(1, min(n_spikes, FRAME_ROWS))
    previous_frames = (
        prior.get('frames', {}).get('count', 0) if prior and prior['version'] == 2 else 0
    )
    reserve = batch * 128 + frame_rows * 276 + 8388608 + index_heap_bytes(previous_frames)
    return batch, frame_rows, reserve


def writer_admission(prior, events, row_reserve, memory_bytes, metadata_bytes=MAX_METADATA):
    """The writer's starting charge: row buffers, the prior history and the journal."""
    object_admission([prior, events], memory_bytes, reserved=row_reserve)
    if prior and prior['version'] == 2:
        admission(prior, memory_bytes, reserved=metadata_bytes)
    else:
        wire_admission(_size(prior), memory_bytes, reserved=metadata_bytes)


def preflight_writer(
    session, batch_size, n_spikes, memory_bytes=None, metadata_bytes=MAX_METADATA
):
    """Check the writer's starting charge before any pass over the source.

    Returns the resolved budget. The writer still admits its growth while the
    replay records new history, which depends on the source rows.
    """
    memory_bytes = history_memory_budget(memory_bytes)
    if memory_bytes < metadata_bytes + 4096:
        raise ValueError('Parent history batch/membership memory budget exceeded.')
    prior = session.parent_history
    _, _, reserve = writer_reserve(batch_size, n_spikes, prior, memory_bytes)
    writer_admission(prior, session.events, reserve, memory_bytes, metadata_bytes)
    return memory_bytes


class CumulativeWriter:
    def __init__(
        self,
        source,
        session,
        stage,
        *,
        max_bytes=17179869184,
        max_atoms=MAX_RECORDS,
        memory_bytes=None,
        reserved_bytes=0,
        metadata_bytes=MAX_METADATA,
    ):
        from .runtime import SemanticState

        memory_bytes = history_memory_budget(memory_bytes)

        self.source, self.session, self.stage = source, session, Path(stage)
        self.metadata_bytes = metadata_bytes
        self.max_atoms = min(max_atoms, MAX_RECORDS)
        self.max_bytes, self.memory_bytes = max_bytes, memory_bytes
        # All codec memory and current metadata share the explicit working cap.
        if memory_bytes < self.metadata_bytes + 4096:
            raise ValueError('Parent history batch/membership memory budget exceeded.')
        self.batch_size, self.frame_rows, self.row_reserve = writer_reserve(
            source.batch_size, source.n_spikes, source.parent_history, memory_bytes
        )
        if shutil.disk_usage(stage).free < max(4096, reserved_bytes):
            raise ValueError('Parent history disk budget exceeded.')
        self.atoms, self.nodes, self.rounds = {}, {}, []
        self.unknown = []
        self.keys, self.depths, self.frontier, self.slots, self.counts = {}, {}, [], {}, []
        self.representatives = []
        self.pending = []
        self._program = None
        self.pending_lookup = {}
        self.retained_nodes = []
        self.node_ids = {}
        self.birth_node_ids = {}
        self.new_leaves = []
        prior = session.parent_history
        writer_admission(
            prior, session.events, self.row_reserve, memory_bytes, self.metadata_bytes
        )
        state = SemanticState.initial(session)
        if prior and prior['version'] == 2:
            self.atoms = copy.deepcopy(prior['atoms'])
            self.nodes = copy.deepcopy(prior['nodes'])
            self.rounds = copy.deepcopy(prior['rounds'])
            self.unknown = copy.deepcopy(prior['unknown_boundaries'])
            self.input_atoms = prior['frontier']

            def bind(runtime, ref):
                pending = [(runtime, ref)]
                while pending:
                    node, reference = pending.pop()
                    if id(node) in self.node_ids:
                        if self.node_ids[id(node)] != reference:
                            raise ValueError('History alias has conflicting immutable identities.')
                        continue
                    self.node_ids[id(node)] = reference
                    self.birth_node_ids[node.index, node.unit] = reference
                    self.retained_nodes.append(node)
                    if node.parts:
                        pending.extend(
                            zip(node.parts, self.nodes[reference]['parts'], strict=True)
                        )

            for unit, runtime in state.active.items():
                bind(runtime, prior['roots'][str(unit)])
        else:
            self.input_atoms = None
            self.unknown = (
                [{'binding': prior['binding'], 'reason': 'v1 earlier ancestry unavailable'}]
                if prior
                else []
            )
        if prior and prior['version'] == 1:
            self.rounds.append(
                {
                    'id': prior['binding'],
                    'legacy_binding': prior['binding'],
                    'journal': prior['journal'],
                    'revision': prior['revision'],
                }
            )
        # Import every available v1 node, with token zero separated by baseline unit.
        self.legacy_atoms = {}

        imported_refs = (
            {(n['index'], n['unit']): ref for ref, n in self.nodes.items()}
            if prior and prior['version'] == 2
            else {}
        )

        def register(node):
            if id(node) in self.node_ids:
                return self.node_ids[id(node)]
            previous_ref = self.birth_node_ids.get((node.index, node.unit))
            if previous_ref is not None:
                self.node_ids[id(node)] = previous_ref
                self.retained_nodes.append(node)
                previous = self.pending_lookup.get(previous_ref, self.nodes.get(previous_ref))
                if node.metadata is not None:
                    previous['metadata'] = thaw(node.metadata)
                return previous_ref
            if node.index < -1 and (node.index, node.unit) in imported_refs:
                self.node_ids[id(node)] = imported_refs[node.index, node.unit]
                if node.metadata is not None:
                    self.nodes[self.node_ids[id(node)]]['metadata'] = thaw(node.metadata)
                self.retained_nodes.append(node)
                return self.node_ids[id(node)]
            parts = [register(p) for p in node.parts] if node.parts is not None else None
            ref = (
                prior['binding']
                + ':v1:'
                + ('merge' if node.parts is not None else 'leaf')
                + ':'
                + str(node.unit)
                + ':'
                + str(node.index)
                if prior and prior['version'] == 1 and node.index < 0
                else 'local:' + str(len(self.pending))
            )
            from .parent_history import stable_reference

            if prior is None and node.index == -1:
                ref = stable_reference(
                    None, session.events, node.unit, node.index, source.revision
                )
            self.node_ids[id(node)] = ref
            self.birth_node_ids[node.index, node.unit] = ref
            previous = self.pending_lookup.get(ref)
            if previous is not None:
                if node.metadata is not None:
                    previous['metadata'] = thaw(node.metadata)
                return ref

            self.retained_nodes.append(node)
            record = {
                'unit': node.unit,
                'index': 0,
                'parts': parts,
                'atoms': [],
                'count': 0,
                'metadata': thaw(node.metadata),
                'reusable': node.reusable,
                'birth_unit': node.unit,
                'birth_event': node.index,
                'origin_reference': stable_reference(
                    prior, session.events, node.unit, node.index, source.revision
                ),
            }
            self.pending.append((ref, record))
            self.pending_lookup[ref] = record
            if parts is None:
                self.new_leaves.append((ref, node.expression))
            return ref

        for node in state.active.values():
            register(node)
        self.initial_roots = {str(u): self.node_ids[id(n)] for u, n in state.active.items()}
        prefix = []
        for index, event in enumerate(session.events):
            prior_archive_length = len(state.archive)
            state = state.advance(session, event, index, prefix)
            for node in state.archive[prior_archive_length:]:
                register(node)
            prefix.append(event)
            for node in state.active.values():
                register(node)
        self.roots = {str(u): self.node_ids[id(n)] for u, n in state.active.items()}
        self.members = {r: set() for r, _ in self.new_leaves}
        for atom in atom_order(self.atoms):
            parent = self.atoms[atom]['parent']
            self.depths[atom] = self.depths.get(parent, -1) + 1
        self.prefix = 'pending:'
        (self.stage / '_phy_parent_history').mkdir()
        self.frames = BufferedFrames(
            FrameWriter(
                self.stage / PACK,
                max_bytes=max_bytes,
                metadata_reserve=self.metadata_bytes,
                memory_bytes=memory_bytes,
            ),
            self.frame_rows,
        )
        self._check_budget()

    def _check_budget(self):
        if (
            len(self.frontier) > self.max_atoms
            or len(self.atoms) > self.max_atoms
            or len(self.pending) + len(self.nodes) > MAX_RECORDS
        ):
            raise ValueError('Parent history atom/node budget exceeded.')
        size = _size(
            [
                self.atoms,
                self.nodes,
                self.pending,
                self.rounds,
                {r: sorted(m) for r, m in self.members.items()},
                self.keys,
            ]
        )
        edges = sum(len(n['parts'] or []) for n in self.nodes.values()) + sum(
            len(n['parts'] or []) for _, n in self.pending
        )
        if edges > MAX_EDGES:
            raise ValueError('History graph edge budget exceeded.')
        # Includes prior catalog still held by the session, writer copies,
        # runtime state and finalization serialization. Further insertions spend
        # conservative memory and wire reservations before mutating any set.
        required = object_admission(
            [
                self.atoms,
                self.nodes,
                self.pending,
                self.rounds,
                self.members,
                self.keys,
                self.depths,
                self.frontier,
                self.counts,
                self.representatives,
                self.session.parent_history,
                self.retained_nodes,
                self.pending_lookup,
                self.birth_node_ids,
            ],
            self.memory_bytes,
            reserved=self.row_reserve,
            wire_bytes=size + _size(self.session.parent_history),
        )
        self._growth_remaining = self.memory_bytes - required
        self._wire_remaining = self.metadata_bytes - size - len(self.retained_nodes) * 512
        if self._wire_remaining < 0:
            raise ValueError('Parent history metadata budget exceeded.')

    def _spend_growth(self, memory, wire):
        # Reserve conservative insertion costs; rescan the object graph only
        # when this reservation is exhausted, rather than once per atom/unit.
        if memory > self._growth_remaining or wire > self._wire_remaining:
            self._check_budget()
        if memory > self._growth_remaining or wire > self._wire_remaining:
            raise ValueError('Parent history insertion memory/metadata budget exceeded.')
        self._growth_remaining -= memory
        self._wire_remaining -= wire

    def _remember(self, ref, atoms):
        additions = set(atoms).difference(self.members[ref])
        if additions:
            self._spend_growth(2048 * len(additions), 128 * len(additions))
            self.members[ref].update(additions)

    def _atom(self, key, parent=None, decision=None):
        if key in self.keys:
            return self.keys[key]
        self._spend_growth(8192, 1024)
        if len(self.atoms) >= self.max_atoms:
            raise ValueError('Parent history atom/node budget exceeded.')
        depth = self.depths.get(parent, 0) + (parent is not None)
        if depth > MAX_DEPTH:
            raise ValueError('History refinement depth exceeded.')
        atom = self.prefix + str(len(self.keys))
        self.keys[key] = atom
        self.depths[atom] = depth
        self.atoms[atom] = {'parent': parent, 'children': [], 'decision': decision}
        if parent is not None:
            self.atoms[parent]['children'].append(atom)
        return atom

    def write(self, batch, projected):
        for start in range(0, len(projected), self.batch_size):
            stop = min(start + self.batch_size, len(projected))
            chunk = {k: v[start:stop] for k, v in batch.items() if isinstance(v, np.ndarray)}
            chunk.update(start=batch['start'] + start, stop=batch['start'] + stop)
            self._write(chunk, projected[start:stop])

    def _write(self, batch, projected):
        # Rows carry integer codes into a per-batch list of atom names, so atoms,
        # memberships and frontier slots are created once per distinct value, in
        # the same first-occurrence order as a row-by-row pass.
        from .curation import _membership_mask
        from .parent_history import TOKENS, MembershipMemo
        from .replay_program import AssignmentProgram

        n = len(projected)
        old = np.asarray(batch['spike_clusters.npy']).reshape(-1)
        if self.input_atoms is not None:
            tokens = np.asarray(batch[TOKENS]).reshape(-1)
            values, _, codes, _ = _first_occurrence(tokens)
            names = [self.input_atoms[int(t)] for t in values]
        else:
            tokens = np.asarray(batch.get(TOKENS, np.zeros(n, dtype=np.uint32))).reshape(-1)
            based = tokens != 0
            keys = np.column_stack(
                (based.astype(np.int64), np.where(based, tokens.astype(np.int64), old))
            )
            if len(keys) and keys[:, 1].min() >= 0 and keys[:, 1].max() < 2**62:
                packed, _, codes, _ = _first_occurrence(keys[:, 1] * 2 + keys[:, 0])
                values = np.column_stack((packed % 2, packed // 2))
            else:
                values, _, codes, _ = _first_occurrence(keys)
            names = [
                self._atom(('base:' if kind else 'unit:') + str(int(value)))
                for kind, value in values
            ]

        def atoms_of(rows_codes):
            return {names[int(c)] for c in np.unique(rows_codes)}

        memo = MembershipMemo(
            self.session.parent_history['binding'] if self.session.parent_history else None
        )
        records = dict(self.pending)
        source_members = {}
        for ref, expression in self.new_leaves:
            if records[ref]['birth_event'] < 0 and expression['kind'] == 'source':
                source_members.setdefault(expression['unit'], []).append(ref)
        for unit, refs in source_members.items():
            unit_atoms = atoms_of(codes[old == unit])
            for ref in refs:
                self._remember(ref, unit_atoms)
        for ref, expression in self.new_leaves:
            if records[ref]['birth_event'] < 0 and expression['kind'] != 'source':
                memo.clear()
                mask = _membership_mask(expression, old, batch, memo)
                self._remember(ref, atoms_of(codes[np.asarray(mask, dtype=bool)]))

        def refine(index, rows, selected):
            nonlocal codes
            selected = np.asarray(selected)
            if selected.dtype != np.bool_:
                raise ValueError('History refinement branches must be boolean.')
            # Codes are non-negative, so (code, branch) packs into one integer.
            values, _, inverse, _ = _first_occurrence(codes[rows] * 2 + selected)
            first = len(names)
            for value in values:
                code, branch = divmod(int(value), 2)
                parent = names[code]
                names.append(
                    self._atom(
                        parent + ':' + str(index) + ':' + str(int(branch)),
                        parent,
                        {'round': 'pending', 'event_ordinal': index, 'branch': int(branch)},
                    )
                )
            codes = codes.copy()
            codes[rows] = first + inverse
            event = self.session.events[index]
            for ref, _ in self.new_leaves:
                record = records[ref]
                if record['birth_event'] == index:
                    branch = event['children'].index(record['unit'])
                    self._remember(ref, atoms_of(codes[rows[selected == bool(branch)]]))

        if self._program is None:
            self._program = AssignmentProgram(
                self.source.unit_ids, self.session.events, self.session.parent_history
            )
        actual = self._program.project(old, batch, refinement_callback=refine)
        if not np.array_equal(actual, projected):
            raise ValueError('History replay differs from assignments.')
        used, first_rows, inverse, counts = _first_occurrence(codes)
        slot_of = np.empty(len(used), dtype=np.int64)
        added = 0
        for i, (code, row, count) in enumerate(zip(used, first_rows, counts, strict=True)):
            atom = names[int(code)]
            if atom not in self.slots:
                self.slots[atom] = len(self.frontier)
                self.frontier.append(atom)
                self.counts.append(0)
                self.representatives.append(batch['start'] + int(row))
                added += 1
            slot = self.slots[atom]
            slot_of[i] = slot
            self.counts[slot] += int(count)
        # Slots are bounded by atoms, whose insertions were already charged; the
        # frontier entry, count and representative are charged here.
        self._spend_growth(512 * added, 0)
        values = slot_of[inverse].astype(np.uint32)
        anchors = {'spike_clusters.npy': projected}
        if 'spike_templates.npy' in batch:
            anchors['spike_templates.npy'] = batch['spike_templates.npy'].reshape(-1)
        self.frames.write(values, anchors)

    def finish(self, revision):
        from .curation import _digest

        self._check_budget()
        self.frames.finish()
        if any(self.atoms[a]['children'] for a in self.frontier):
            raise ValueError('History emitted a non-final refinement key.')
        round_input = {
            'coordinate_identity': self.source.identity,
            'predecessor_binding': self.session.parent_history['binding']
            if self.session.parent_history
            else None,
            'source_revision': self.source.revision,
            'revision': revision,
            'journal_sha256': hash_json(self.session.events),
            'input_roots': self.initial_roots,
        }
        round_id = hash_json({'domain': 'phy-history-round-v2', **round_input})
        self.rounds.append(dict(id=round_id, **round_input, journal=self.session.events))
        atom_ids = {
            a: round_id + ':a:' + a.split(':')[-1] for a in self.atoms if a.startswith('pending:')
        }
        node_ids = {
            r: (round_id + ':n:' + r.split(':')[-1] if r.startswith('local:') else r)
            for r, _ in self.pending
        }
        atoms = {
            atom_ids.get(a, a): {
                'parent': atom_ids.get(v['parent'], v['parent']),
                'children': [atom_ids.get(c, c) for c in v['children']],
                'decision': (
                    {**v['decision'], 'round': round_id}
                    if (v.get('decision') or {}).get('round') == 'pending'
                    else v.get('decision')
                ),
            }
            for a, v in self.atoms.items()
        }
        frontier = [atom_ids.get(a, a) for a in self.frontier]
        catalog = {
            'version': 2,
            'capabilities': {
                'cumulative_history': 2,
                'restore_event': 7
                if any(e.get('version') == 7 for e in self.session.events)
                or (self.session.parent_history or {}).get('capabilities', {}).get('restore_event')
                == 7
                else 6,
                'frame_index': 1,
            },
            'limits': {
                'frontier_atoms': self.max_atoms,
                'refinement_records': MAX_RECORDS,
                'graph_nodes': MAX_RECORDS,
                'graph_edges': MAX_EDGES,
                'split_depth': MAX_DEPTH,
                'metadata_bytes': self.metadata_bytes,
                'working_bytes': self.memory_bytes,
                'disk_bytes': self.max_bytes,
                'selected_bytes': 67108864,
            },
            'admission': {
                'mode': 'bounded_actual_bytes',
                'working_model': 'conservative-python-representations-v1',
                'dense_upper_bytes': (self.source.n_spikes * 16 + 7) // 8 + self.metadata_bytes,
            },
            'coordinate_identity': self.source.identity,
            'revision': revision,
            'predecessor_revision': self.source.revision,
            'journal': self.session.events,
            'journal_sha256': _digest(self.session.events),
            'n_rows': self.source.n_spikes,
            'dtype': 'uint16',
            'atoms': atoms,
            'frontier': frontier,
            'counts': self.counts,
            'representatives': self.representatives,
            'nodes': copy.deepcopy(self.nodes),
            'roots': {u: node_ids.get(r, r) for u, r in self.roots.items()},
            'rounds': self.rounds,
            'unknown_boundaries': self.unknown,
            'frames': self.frames.frames,
            'payload_bytes': (self.stage / PACK).stat().st_size,
            'anchors': {
                name: hash_file(self.stage / name)
                for name in ('spike_clusters.npy', 'spike_templates.npy')
                if (self.stage / name).exists()
            },
            'tokens_sha256': hash_file(self.stage / PACK),
        }
        admission(catalog, self.memory_bytes, reserved=self.row_reserve)
        sets = descendants(catalog)
        for ref, record in self.pending:
            record = copy.deepcopy(record)
            record['index'] = -2 - len(catalog['nodes'])
            record['parts'] = (
                None if record['parts'] is None else [node_ids.get(p, p) for p in record['parts']]
            )
            record['atoms'] = [atom_ids.get(a, a) for a in sorted(self.members.get(ref, []))]
            record['count'] = (
                sum(catalog['nodes'][p]['count'] for p in record['parts'])
                if record['parts'] is not None
                else sum(self.counts[t] for a in record['atoms'] for t in sets[a])
            )
            catalog['nodes'][node_ids[ref]] = record
        from .history_restore import equivalence_index

        self.rounds[-1]['local_nodes'] = {
            str(record['origin_reference']['event_ordinal'])
            + ':'
            + str(record['origin_reference']['output_ordinal']): node_ids[ref]
            for ref, record in self.pending
            if isinstance(record.get('origin_reference'), dict)
        }
        self.rounds[-1]['output_roots'] = catalog['roots']
        admission(catalog, self.memory_bytes, reserved=self.row_reserve)
        catalog['equivalence'] = equivalence_index(catalog)
        catalog['binding'] = hash_json(catalog)
        validate(
            catalog,
            self.source.identity,
            revision,
            self.source.n_spikes,
            memory_bytes=self.memory_bytes,
            metadata_bytes=self.metadata_bytes,
        )
        if _size(catalog) + catalog['payload_bytes'] > self.max_bytes:
            raise ValueError('Parent history disk budget exceeded at finalization.')
        from .history_tables import persist

        metadata_bytes = persist(
            self.stage / '_phy_parent_history',
            catalog,
            memory_bytes=self.memory_bytes,
            metadata_bytes=self.metadata_bytes,
        )
        if metadata_bytes + catalog['payload_bytes'] > self.max_bytes:
            raise ValueError('Parent history disk budget exceeded after metadata paging.')
        validate(
            catalog,
            self.source.identity,
            revision,
            self.source.n_spikes,
            memory_bytes=self.memory_bytes,
            metadata_bytes=self.metadata_bytes,
        )
        for path in (self.stage / '_phy_parent_history').iterdir():
            with path.open('r+b') as stream:
                os.fsync(stream.fileno())
        self.catalog = catalog

    def close(self):
        self.frames.close()
