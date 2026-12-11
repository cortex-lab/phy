"""Independent graph checks against archived local-reference journals."""


def validate_rounds(catalog, memberships, atom_memberships):
    nodes = catalog['nodes']
    rounds = {r['id']: r for r in catalog['rounds']}
    decisions = {}
    migration_signatures = {}
    for atom_id, atom in catalog['atoms'].items():
        decision = atom.get('decision')
        if decision is None:
            continue  # Older/imported atoms need not claim unavailable split provenance.
        if atom['parent'] is None or decision.get('branch') not in (0, 1):
            raise ValueError('History refinement decision has no parent or valid branch.')
        record = rounds.get(decision.get('round'))
        if record is None:
            raise ValueError('History refinement decision round is absent.')
        if 'evidence_memberships' in decision:
            if record['id'] not in migration_signatures:
                signatures = {}
                for ordinal, ref in enumerate(record.get('refinement_memberships', [])):
                    if ref not in memberships:
                        raise ValueError('History migration membership node is absent.')
                    for slot in memberships[ref]:
                        signatures.setdefault(slot, []).append(ordinal)
                migration_signatures[record['id']] = signatures
            claimed = decision['evidence_memberships']
            if (
                not isinstance(claimed, list)
                or not claimed
                or any(type(i) is not int for i in claimed)
                or claimed != sorted(set(claimed))
                or any(
                    migration_signatures[record['id']].get(slot, []) != claimed
                    for slot in atom_memberships[atom_id]
                )
            ):
                raise ValueError('History migration joint refinement evidence mismatch.')
            continue
        if 'event_ordinal' in decision:
            ordinal = decision['event_ordinal']
            if (
                type(ordinal) is not int
                or not 0 <= ordinal < len(record['journal'])
                or record['journal'][ordinal]['operation'] != 'threshold_split'
            ):
                raise ValueError('History refinement decision does not name a genuine split.')
            decisions.setdefault((record['id'], ordinal, decision['branch']), set()).update(
                atom_memberships[atom_id]
            )
        else:
            ordinal = decision.get('evidence_membership')
            if type(ordinal) is not int or not 0 <= ordinal < len(
                record.get('refinement_memberships', [])
            ):
                raise ValueError('History migration refinement evidence is absent.')
    for round_record in catalog['rounds']:
        if 'input_roots' not in round_record:
            continue
        active = {int(u): r for u, r in round_record['input_roots'].items()}
        local = round_record['local_nodes']
        if any(ref not in nodes for ref in active.values()):
            raise ValueError('History round input node is absent.')

        def output(ordinal, branch, unit, kind, local=local, round_record=round_record):
            ref = local.get(str(ordinal) + ':' + str(branch))
            if ref not in nodes or not ref.startswith(round_record['id'] + ':n:'):
                raise ValueError('History local output namespace mismatch.')
            node = nodes[ref]
            if node['unit'] != unit or node.get('origin_reference') != {
                'event_ordinal': ordinal,
                'output_ordinal': branch,
                'kind': kind,
            }:
                raise ValueError('History local output birth reference mismatch.')
            return ref

        def resolve(reference, before, local=local, output=output):
            if isinstance(reference, str):
                if reference in nodes:
                    return reference
                aliases = [
                    ref for ref, node in nodes.items() if node.get('origin_reference') == reference
                ]
                if len(aliases) != 1:
                    raise ValueError('History imported reference is absent or ambiguous.')
                return aliases[0]
            if (
                not isinstance(reference, dict)
                or type(reference.get('event_ordinal')) is not int
                or not 0 <= reference['event_ordinal'] < before
            ):
                raise ValueError('History local reference is cyclic or forward.')
            return output(
                reference['event_ordinal'],
                reference['output_ordinal'],
                nodes[
                    local[str(reference['event_ordinal']) + ':' + str(reference['output_ordinal'])]
                ]['unit'],
                reference['kind'],
            )

        for ordinal, event in enumerate(round_record['journal']):
            operation = event['operation']
            if operation == 'merge':
                if any(p not in active for p in event['parents']):
                    raise ValueError('History merge journal parent is absent.')
                parts = [active.pop(p) for p in event['parents']]
                ref = output(ordinal, 0, event['target'], operation)
                if nodes[ref]['parts'] != parts:
                    raise ValueError('History merge edges disagree with its immutable journal.')
                active[event['target']] = ref
            elif operation == 'threshold_split':
                if event['parent'] not in active:
                    raise ValueError('History split journal parent is absent.')
                parent = active.pop(event['parent'])
                children = []
                for branch, unit in enumerate(event['children']):
                    ref = output(ordinal, branch, unit, operation)
                    if nodes[ref]['parts'] is not None:
                        raise ValueError('A genuine split was persisted as a restorable merge.')
                    active[unit] = ref
                    children.append(ref)
                    if memberships[ref] != decisions.get(
                        (round_record['id'], ordinal, branch), set()
                    ):
                        raise ValueError(
                            'History split membership disagrees with refinement branch provenance.'
                        )
                pieces = [memberships[ref] for ref in children]
                if (
                    pieces[0].intersection(pieces[1])
                    or pieces[0] | pieces[1] != memberships[parent]
                ):
                    raise ValueError(
                        'History split children do not partition their journal parent.'
                    )
            elif operation == 'restore_parents':
                if event['target'] not in active:
                    raise ValueError('History restore journal target is absent.')
                target = active.pop(event['target'])
                origin = event.get('earlier_origin', target)
                if origin not in nodes or memberships[origin] != memberships[target]:
                    raise ValueError('History earlier restore lacks exact membership equality.')
                parts = nodes[origin]['parts']
                if parts is None:
                    raise ValueError('History restore origin has no merge partition.')
                if event['version'] == 7:
                    parts = [resolve(r, ordinal) for r in event['parent_nodes']]
                    covered = set()
                    for unit, reused, ref in zip(
                        event['children'], event['reused'], parts, strict=True
                    ):
                        if covered.intersection(memberships[ref]):
                            raise ValueError('Historical restore components overlap.')
                        covered.update(memberships[ref])
                        if reused and unit != nodes[ref]['unit']:
                            raise ValueError('Historical restore identity mismatch.')
                    if covered != memberships[target]:
                        raise ValueError('Historical restore components do not partition target.')
                elif event.get('recursive', event['version'] == 4):
                    pending, parts = list(reversed(parts)), []
                    while pending:
                        ref = pending.pop()
                        if nodes[ref]['parts'] is None:
                            parts.append(ref)
                        else:
                            pending.extend(reversed(nodes[ref]['parts']))
                if event['version'] == 6 and (
                    resolve(event['origin_node'], ordinal) != origin
                    or [resolve(r, ordinal) for r in event['parent_nodes']] != list(parts)
                ):
                    raise ValueError(
                        'History v6 restore identities disagree with journal topology.'
                    )
                if len(parts) != len(event['children']):
                    raise ValueError('History restored partition size mismatch.')
                active.update(zip(event['children'], parts, strict=True))
            elif operation not in ('label', 'metadata_policy'):
                raise ValueError('History round has an unsupported operation.')
        if 'output_roots' in round_record and active != {
            int(u): r for u, r in round_record['output_roots'].items()
        }:
            raise ValueError('History journal output roots mismatch.')
