"""Bounded structural certification and explicit archived partition selection."""

from .history_memory import admission, history_memory_budget
from .history_v2 import _descendants, _trees, node_order
from .source import hash_json


def node_slots(catalog, refs=None, prepared=None):
    """Each node's frontier slots; ``prepared`` reuses its one-time admission."""
    if prepared is not None:
        atoms = prepared.check(catalog).descendants
    else:
        admission(catalog)
        atoms = _descendants(catalog)
    # A quarter of the history budget, and never less than the earlier 16 MiB.
    limit = max(16 * 1024**2, history_memory_budget() // 4)
    result = {}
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
        if charged > limit:
            raise ValueError(
                f'History equivalence compilation budget exceeded ({limit:,} bytes): raise '
                'PHY_HISTORY_MEMORY_BYTES.'
            )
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
    return sorted(
        result,
        key=lambda a: (
            rounds[a['round']],
            catalog['nodes'][a['node']].get('birth_event', -1),
            a['node'],
        ),
    )


def archived_nodes(catalog, prepared=None):
    """Runtime view of the complete DAG, including retired overlapping nodes.

    With the owner's ``prepared`` view, the nodes are built once and shared:
    they are frozen, and each call returns a new mapping of them.
    """
    if prepared is not None:
        return dict(prepared.check(catalog).archived)
    return _archived_nodes(catalog)


def _archived_nodes(catalog, prepared=None):
    from .runtime import Node

    sets, built = node_slots(catalog, prepared=prepared), {}
    roots = _trees(catalog) if prepared is None else prepared.trees
    owners, root_tokens = {}, {}
    for unit, tree in roots.items():
        root_tokens[int(unit)] = set(tree['tokens'])
        for token in tree['tokens']:
            if token in owners:
                raise ValueError('Historical source roots overlap.')
            owners[token] = int(unit)
    for ref in node_order(catalog['nodes']):
        record = catalog['nodes'][ref]
        # Classify only this node's slots. Recompiling every source tree while
        # normalizing every archived node made initialization cubic in units.
        grouped = {}
        for token in sets[ref]:
            if token not in owners:
                raise ValueError('Historical node membership is outside live roots.')
            grouped.setdefault(owners[token], set()).add(token)
        pieces = []
        for unit, tokens in grouped.items():
            pieces.append(
                {'kind': 'source', 'unit': unit}
                if tokens == root_tokens[unit]
                else {
                    'kind': 'inherited',
                    'unit': unit,
                    'binding': catalog['binding'],
                    'tokens': sorted(tokens),
                }
            )
        pieces.sort(key=hash_json)
        expression = pieces[0] if len(pieces) == 1 else {'kind': 'union', 'parts': pieces}
        parts = None if record['parts'] is None else tuple(built[p] for p in record['parts'])
        built[ref] = Node(
            record['unit'],
            record['index'],
            parts,
            expression,
            record['count'],
            record.get('metadata'),
            record.get(
                'reusable',
                not isinstance(record.get('origin_reference'), dict)
                or record['origin_reference'].get('kind') != 'threshold_split',
            ),
        )
    return built


def choose(catalog, expression, ref):
    if ref not in {a['node'] for a in alternatives(catalog, expression)}:
        raise ValueError('Earlier partition has no exact certificate for this membership.')
    return archived_nodes(catalog)[ref]
