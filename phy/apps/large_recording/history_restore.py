"""Bounded structural certification and explicit archived partition selection."""

from .history_memory import admission
from .history_v2 import descendants, node_order
from .source import hash_json


def node_slots(catalog, refs=None):
    admission(catalog)
    atoms, result = descendants(catalog), {}
    nodes = catalog['nodes']
    if refs is not None:
        needed, pending = {}, list(refs)
        while pending:
            ref = pending.pop()
            if ref in needed:
                continue
            needed[ref] = nodes[ref]
            pending.extend(nodes[ref]['parts'] or [])
        nodes = needed
    charged = 0
    for ref in node_order(nodes):
        n = nodes[ref]
        result[ref] = (
            set().union(*(result[p] for p in n['parts']))
            if n['parts']
            else {t for a in n['atoms'] for t in atoms[a]}
        )
        charged += len(result[ref]) * 64
        if charged > 16777216:
            raise ValueError('History equivalence compilation budget exceeded.')
    return result


def equivalence_index(catalog):
    result = {}
    for ref, slots in node_slots(catalog).items():
        if catalog['nodes'][ref]['parts']:
            result.setdefault(hash_json(sorted(slots)), []).append(ref)
    return result


def certified_slots(catalog, expression):
    """Predicate cuts never receive certificates from samples or counts.

    Complete split/remerge complements have already reduced to their parent in
    _union. This evaluator accepts only the resulting certified set algebra.
    """
    from .parent_history import unit_trees, validate_expression

    admission(catalog)
    kind = expression['kind']
    if kind == 'source':
        return set(unit_trees(catalog)[str(expression['unit'])]['tokens'])
    if kind == 'inherited':
        validate_expression(expression, catalog)
        return set(expression['tokens'])
    if kind == 'union':
        result = set()
        for part in expression['parts']:
            tokens = certified_slots(catalog, part)
            if tokens is None or result.intersection(tokens):
                return None
            result.update(tokens)
        return result
    return None


def alternatives(catalog, expression):
    if not catalog or catalog['version'] != 2:
        return []
    tokens = certified_slots(catalog, expression)
    if tokens is None:
        return []
    candidates = catalog.get('equivalence', {}).get(hash_json(sorted(tokens)))
    if candidates is None:
        candidates = list(catalog['nodes']) if 'equivalence' not in catalog else []
    if not candidates:
        return []
    sets = node_slots(catalog, candidates)
    rounds = {r['id']: i for i, r in enumerate(catalog['rounds'])}
    result = []
    for ref in candidates:
        node = catalog['nodes'][ref]
        if node['parts'] and sets[ref] == tokens:
            result.append(
                {
                    'node': ref,
                    'round': ref.split(':')[0],
                    'parents': [
                        {
                            'node': p,
                            'unit': catalog['nodes'][p]['unit'],
                            'count': catalog['nodes'][p]['count'],
                        }
                        for p in node['parts']
                    ],
                    'certificate': hash_json(
                        {
                            'membership': sorted(tokens),
                            'node': ref,
                            'history_binding': catalog['binding'],
                        }
                    ),
                }
            )
    return sorted(result, key=lambda a: (rounds[a['round']], a['node']))


def archived_nodes(catalog):
    """Runtime view of the complete DAG, including retired overlapping nodes."""
    from .live_summaries import _union
    from .parent_history import unit_trees
    from .runtime import Node

    sets, built = node_slots(catalog), {}
    roots = unit_trees(catalog)
    for ref in node_order(catalog['nodes']):
        record = catalog['nodes'][ref]
        pieces = []
        for unit, tree in roots.items():
            tokens = sorted(sets[ref].intersection(tree['tokens']))
            if tokens:
                pieces.append(
                    {
                        'kind': 'inherited',
                        'unit': int(unit),
                        'binding': catalog['binding'],
                        'tokens': tokens,
                    }
                )
        expression = _union(pieces, parent_history=catalog)
        parts = None if record['parts'] is None else tuple(built[p] for p in record['parts'])
        built[ref] = Node(record['unit'], record['index'], parts, expression, record['count'])
    return built


def choose(catalog, expression, ref):
    if ref not in {a['node'] for a in alternatives(catalog, expression)}:
        raise ValueError('Earlier partition has no exact certificate for this membership.')
    return archived_nodes(catalog)[ref]
