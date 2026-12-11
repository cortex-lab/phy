"""Certified recursive restoration with explicit historical identity (event version 7).

Legacy events keep their original fresh-ID contract. Numeric unit IDs are never
used as chronology, and only this command may revive an inactive identity.
"""

from types import SimpleNamespace

from ._immutable import thaw
from .source import hash_json


def plan(state, target, catalog=None):
    """Return the merge origin and exact leaves, following earlier certified routes."""
    from .history_restore import archived_nodes, certified_slots, node_slots

    node = state.active.get(int(target))
    if node is None or node.parts is None:
        raise ValueError('No recoverable merge origin in this preparation for this live unit.')
    if len(state.archive) > 8192:
        raise ValueError('Historical restoration graph exceeds its working budget.')
    archive = {}
    pending = list(state.archive)
    visited_objects = set()
    while pending:
        old = pending.pop()
        if id(old) in visited_objects:
            continue
        visited_objects.add(id(old))
        archive.setdefault((old.unit, old.index), old)
        if old.parts:
            pending.extend(old.parts)
    archived = archived_nodes(catalog) if catalog and catalog['version'] == 2 else {}

    rounds = {r['id']: i for i, r in enumerate(catalog['rounds'])} if archived else {}
    imported = {(n.unit, n.index): ref for ref, n in archived.items()}
    equivalents = {}
    if archived:
        for ref, slots in node_slots(catalog).items():
            equivalents.setdefault(frozenset(slots), []).append(archived[ref])

    def rank(current):
        ref = imported.get((current.unit, current.index))
        if ref is None:
            return len(rounds), current.index
        record = catalog['nodes'][ref]
        return rounds.get(ref.split(':')[0], 0), record.get('birth_event', -1)

    def earlier(current):
        slots = certified_slots(catalog, thaw(current.expression)) if archived else None
        choices = (
            [n for n in equivalents.get(frozenset(slots), []) if rank(n) < rank(current)]
            if slots is not None
            else []
        )
        if choices:
            return min(choices, key=lambda n: (rank(n), imported[n.unit, n.index]))
        # Canonical expressions certify equality over the complete source, never
        # over retained evidence. Imported chronology is handled above.
        choices = [
            n
            for n in archive.values()
            if n.index >= -1 and n.index < current.index and n.expression == current.expression
        ]
        return min(choices, key=lambda n: n.index) if choices else current

    origin = node.index
    earlier_root = earlier(node)
    # A source leaf has no earlier merge partition to restore at the root.
    if earlier_root.parts is not None:
        node = earlier_root
    result, seen, pending = [], set(), list(reversed(node.parts))
    while pending:
        current = pending.pop()
        current = earlier(current)
        key = current.unit, current.index
        if key in seen:
            raise ValueError('Restoration repeats historical membership or contains a cycle.')
        seen.add(key)
        if current.parts:
            pending.extend(reversed(current.parts))
        else:
            result.append(current)
    if len(result) < 2 or len({n.unit for n in result}) != len(result):
        raise ValueError('Restoration requires distinct historical components.')
    return origin, tuple(result)


def event_for(state, session, target, prefix, *, allocator=None):
    """Create the only admissible v7 event for this state and target."""
    origin, parts = plan(state, target, session.parent_history)
    next_id = max(state.next_id, allocator or state.next_id)
    children, reused = [], []
    for node in parts:
        reuse = node.reusable
        child = node.unit if reuse else next_id
        if not reuse:
            next_id += 1
        if child in state.active:
            raise ValueError('Historical restore identity is already live.')
        children.append(child)
        reused.append(reuse)
    fields = set(state.metadata) | {'group'}
    for node in parts:
        fields.update(node.metadata or {})
    metadata = {
        f: {
            c: thaw((n.metadata or {}).get(f)) if reuse else None
            for c, n, reuse in zip(children, parts, reused, strict=True)
        }
        for f in fields
    }
    from .parent_history import stable_reference

    return {
        'version': 7,
        'operation': 'restore_parents',
        'target': int(target),
        'origin_node': stable_reference(
            session.parent_history,
            prefix,
            state.active[int(target)].unit,
            origin,
            session.manifest['source']['revision'],
        ),
        'parent_nodes': [
            stable_reference(
                session.parent_history,
                prefix,
                n.unit,
                n.index,
                session.manifest['source']['revision'],
            )
            for n in parts
        ],
        'children': children,
        'reused': reused,
        'parent_references': [{'unit': n.unit, 'event_index': n.index} for n in parts],
        'merge_event_index': origin,
        'merge_prefix_sha256': hash_json(prefix[: origin + 1] if origin >= 0 else []),
        'source_revision': session.manifest['source']['revision'],
        'partition_binding': session.parent_history['binding'] if session.parent_history else None,
        'metadata': metadata,
    }


def validate_event(state, session, event, prefix):
    from .curation import normalize_metadata

    expected = event_for(state, session, event['target'], prefix)
    # Undo can leave the allocator above the semantic prefix's minimum. Fresh
    # children can start higher, but historical children must retain exact IDs.
    fresh = [c for c, reuse in zip(event['children'], event['reused'], strict=True) if not reuse]
    if fresh:
        if min(fresh) < state.next_id:
            raise ValueError('Fresh restored identity collides with allocator.')
        expected = event_for(state, session, event['target'], prefix, allocator=min(fresh))
    if hash_json(event) != hash_json(expected) or any(
        type(c) is not int or not 0 <= c <= 2147483647 for c in event['children']
    ):
        raise ValueError('Historical identity restoration disagrees with certified provenance.')
    metadata = thaw(state.metadata)
    for values in metadata.values():
        values.pop(event['target'], None)
    for field, values in normalize_metadata(event['metadata']).items():
        metadata.setdefault(field, {}).update(values)
    return metadata, max(state.next_id, max(event['children']) + 1)


def interpret(unit_ids, metadata, events, catalog):
    """Validate mixed legacy/new journals using the same semantic transitions."""
    from .curation import POLICY
    from .parent_history import unit_trees
    from .runtime import SemanticState

    trees = unit_trees(catalog) if catalog else {}
    session = SimpleNamespace(
        unit_ids=unit_ids,
        base_metadata=metadata,
        base_next_cluster_id=max(unit_ids) + 1,
        metadata_schema={'version': 1, 'tables': []},
        parent_history=catalog,
        manifest={
            'counts': [trees.get(str(u), {}).get('count', 0) for u in unit_ids],
            'metadata_policy': None
            if any(e.get('operation') == 'metadata_policy' for e in events)
            else POLICY,
            'source': {
                'revision': next(
                    e['source_revision'] for e in events if e['operation'] == 'restore_parents'
                )
            },
        },
        _require_capability=lambda *args: None,
    )
    session._validate_event_capabilities = lambda events: None
    state = SemanticState.initial(session)
    for index, event in enumerate(events):
        state = state.advance(session, event, index, events[:index])
    return set(state.active), thaw(state.metadata), state.next_id
