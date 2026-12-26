"""Parent history is admitted once per owner, not once per batch (Carl item 11)."""

import copy

import numpy as np
import pytest

from phy.apps.large_recording import history_memory, history_restore, history_v2
from phy.apps.large_recording._immutable import FrozenDict, FrozenList, thaw
from phy.apps.large_recording.correlogram_engine import source_batches
from phy.apps.large_recording.curation import (
    BoundedSession,
    project_assignments,
    reference_restore_expressions,
)
from phy.apps.large_recording.history_restore import archived_nodes, node_slots
from phy.apps.large_recording.live_summaries import LiveSummaryEngine, membership_expressions
from phy.apps.large_recording.parent_history import (
    PreparedHistory,
    history_maps,
    unit_trees,
    validate_expression,
)
from phy.apps.large_recording.replay import apply_curation
from phy.apps.large_recording.source import Source

from .test_parent_history import first_round, prepare_with_history


@pytest.fixture
def counts(monkeypatch):
    """Count whole-catalog admissions and descendant compilations."""
    calls = {'admission': 0, 'descendants': 0}
    original_admission = history_memory.object_admission
    original_descendants = history_v2._descendants

    def admission(value, *args, **kwargs):
        if isinstance(value, dict) and 'nodes' in value:
            calls['admission'] += 1
        return original_admission(value, *args, **kwargs)

    def descendants(catalog):
        calls['descendants'] += 1
        return original_descendants(catalog)

    monkeypatch.setattr(history_memory, 'object_admission', admission)
    monkeypatch.setattr(history_v2, '_descendants', descendants)
    monkeypatch.setattr(history_restore, '_descendants', descendants)
    return calls


@pytest.fixture
def second_round(tmp_path):
    """A round-2 package inheriting a v2 catalog, with two restores and a merge."""
    _, full, labels, amplitude = first_round(tmp_path, split=True)
    package = prepare_with_history(full / 'params.py', tmp_path / 'second')
    with BoundedSession(package) as s:
        s.record_restore_parents(103, [104, 105])
        s.record_restore_parents(104, [106, 107])
        s.record_merge([106, 105], 108)
        s.save()
    with Source(full / 'params.py', batch_size=2) as source:
        assert source.parent_history['version'] == 2
        # The uncached whole-array reference.
        expected = project_assignments(
            source.arrays['spike_clusters.npy'],
            s.events,
            {k: v for k, v in source.arrays.items() if k.endswith('.npy')},
            source.parent_history,
        )
    return full, package, s.events, expected


def test_prepared_views_match_uncached_views(second_round):
    full, _, events, _ = second_round
    with Source(full / 'params.py', batch_size=2) as source:
        catalog = source.parent_history
        prepared = PreparedHistory(catalog)
        assert unit_trees(catalog, prepared) == unit_trees(catalog)
        assert archived_nodes(catalog, prepared=prepared) == archived_nodes(catalog)
        assert node_slots(catalog, prepared=prepared) == node_slots(catalog)
        assert history_maps(catalog, source.unit_ids, prepared) == history_maps(
            catalog, source.unit_ids
        )
        history, cached_history = {}, {}
        assert membership_expressions(
            source.unit_ids, events, parent_history=catalog, history=history
        ) == membership_expressions(
            source.unit_ids,
            events,
            parent_history=catalog,
            prepared=prepared,
            history=cached_history,
        )
        assert history == cached_history


def test_reference_verification_admits_the_catalog_once_not_per_batch(second_round, counts):
    full, _, events, expected = second_round
    with Source(full / 'params.py', batch_size=2) as source:
        catalog = source.parent_history
        batches = list(source.iter_batches())
        assert len(batches) > 4

        # The uncached reference admits the whole catalog several times per batch.
        counts['admission'] = 0
        for batch in batches[:2]:
            project_assignments(batch['spike_clusters.npy'], events, batch, catalog)
        assert counts['admission'] >= 2 * 4

        counts['admission'] = counts['descendants'] = 0
        restores = reference_restore_expressions(
            source.unit_ids, events, catalog, prepared=PreparedHistory(catalog)
        )
        assert counts == {'admission': 1, 'descendants': 1}
        for batch in batches:
            projected = project_assignments(
                batch['spike_clusters.npy'],
                events,
                batch,
                catalog,
                restore_expressions=restores,
            )
            np.testing.assert_array_equal(projected, expected[batch['start'] : batch['stop']])
            # Same answer as the uncached per-batch reference resolution.
            np.testing.assert_array_equal(
                projected,
                project_assignments(batch['spike_clusters.npy'], events, batch, catalog),
            )
        counts['admission'] = counts['descendants'] = 0
        for batch in batches:
            project_assignments(
                batch['spike_clusters.npy'], events, batch, catalog, restore_expressions=restores
            )
        assert counts == {'admission': 0, 'descendants': 0}


def test_reference_restores_must_match_the_journal(second_round):
    full, _, events, _ = second_round
    with Source(full / 'params.py', batch_size=2) as source:
        catalog = source.parent_history
        restores = reference_restore_expressions(source.unit_ids, events, catalog)
        batch = next(source.iter_batches())
        partial = dict(list(restores.items())[:1])
        with pytest.raises(ValueError, match='do not match the journal'):
            project_assignments(
                batch['spike_clusters.npy'], events, batch, catalog, restore_expressions=partial
            )
        # A merge-only prefix has no restores to supply.
        with pytest.raises(ValueError, match='do not match the journal'):
            project_assignments(
                batch['spike_clusters.npy'],
                events[:0],
                batch,
                catalog,
                restore_expressions=restores,
            )


def test_apply_verification_cost_does_not_scale_with_batches(second_round, counts, tmp_path):
    full, package, _, expected = second_round
    observed = {}
    for batch_size in (1, 1000):
        counts['admission'] = 0
        output = apply_curation(
            full / 'params.py', package, tmp_path / f'out{batch_size}', batch_size=batch_size
        )
        np.testing.assert_array_equal(np.load(output / 'spike_clusters.npy'), expected)
        observed[batch_size] = counts['admission']
    # Twenty-odd one-row batches cost no more admissions than a single batch.
    assert observed[1] == observed[1000]


def test_apply_verification_still_refuses_wrong_assignments(second_round, tmp_path, monkeypatch):
    """The compiled replay is checked against the independent reference."""
    full, package, _, _ = second_round
    from phy.apps.large_recording import replay_program

    original = replay_program.AssignmentProgram.project

    def corrupt(self, assignments, attributes=None, **kwargs):
        output = original(self, assignments, attributes, **kwargs)
        output[output == 107] = 106
        return output

    monkeypatch.setattr(replay_program.AssignmentProgram, 'project', corrupt)
    with pytest.raises(ValueError, match='semantic replay verification'):
        apply_curation(full / 'params.py', package, tmp_path / 'bad', batch_size=2)
    assert not (tmp_path / 'bad').exists()


def test_live_reader_checks_inherited_memberships_without_readmitting(second_round, counts):
    full, package, events, expected = second_round
    with BoundedSession(package) as session:
        expressions = session.membership_snapshot()
    inherited = [
        e
        for e in expressions.values()
        if e['kind'] == 'inherited'
        or (e['kind'] == 'union' and any(p['kind'] == 'inherited' for p in e['parts']))
    ]
    assert inherited
    with LiveSummaryEngine(package, batch_size=2) as reader:
        catalog = reader.manifest['parent_history']['catalog']
        counts['admission'] = counts['descendants'] = 0
        for _ in range(50):
            for expression in expressions.values():
                reader._required(expression)
        assert counts['admission'] == 0
        # The GUI correlogram thread's whole-recording batch loop. Opening the
        # token reader admits once with its own codec reserve; batches do not.
        for opened in (1, 0, 0):
            counts['admission'] = 0
            n_batches = 0
            for _ in source_batches(reader, expressions):
                for expression in expressions.values():
                    reader._required(expression)
                n_batches += 1
            assert n_batches > 4
            assert counts['admission'] == opened
        assert counts['descendants'] <= 1
        counts['admission'] = 0
        summaries = reader.resolve(expressions)
        for unit, result in summaries.items():
            assert result['counts'].sum() == np.count_nonzero(expected == unit)
        assert counts['admission'] == 0

        # Each expression is still checked against the catalog on every call.
        bad = next(e for e in _leaves(expressions.values()) if e['kind'] == 'inherited')
        stranger = dict(
            bad,
            tokens=[max(t for tree in unit_trees(catalog).values() for t in tree['tokens']) + 1],
        )
        with pytest.raises(ValueError, match='absent from catalog'):
            reader._required(stranger)
        with pytest.raises(ValueError, match='binding mismatch'):
            reader._required(dict(bad, binding='0' * 64))
        with pytest.raises(ValueError, match='absent from catalog'):
            reader._required(dict(bad, unit=10**6))


def _leaves(expressions):
    pending = list(expressions)
    while pending:
        expression = pending.pop()
        yield expression
        if expression['kind'] == 'union':
            pending.extend(expression['parts'])
        elif expression['kind'] == 'split':
            pending.append(expression['parent'])


def test_live_reader_reprepares_a_replaced_catalog(second_round, counts):
    _, package, _, _ = second_round
    with LiveSummaryEngine(package, batch_size=2) as reader:
        counts['admission'] = 0
        first = reader._history()[1]
        assert reader._history()[1] is first
        assert counts['admission'] == 0
        # A valid replacement (an unfrozen plain JSON copy) is authenticated
        # and frozen once before use, then reused without further admission.
        replacement = thaw(reader.manifest['parent_history']['catalog'])
        assert type(replacement) is dict
        reader.manifest['parent_history']['catalog'] = replacement
        counts['admission'] = 0
        catalog, second = reader._history()
        assert second is not first and second.catalog is catalog
        assert isinstance(catalog, FrozenDict) and catalog == replacement
        assert reader.manifest['parent_history']['catalog'] is catalog
        # Validation admits once and preparation once; nothing per later call.
        assert counts['admission'] == 2
        for _ in range(20):
            assert reader._history() == (catalog, second)
        assert counts['admission'] == 2
        # Later edits to the caller's plain copy cannot reach the owned catalog.
        replacement['tokens_sha256'] = '0' * 64
        assert catalog['tokens_sha256'] != replacement['tokens_sha256']
        # A shallow FrozenDict with mutable children is deeply re-frozen too.
        shallow = FrozenDict(thaw(catalog))
        reader.manifest['parent_history']['catalog'] = shallow
        owned = reader._history()[0]
        assert owned is not shallow and owned == shallow
        mutable = next(k for k, v in shallow.items() if type(v) in (dict, list) and v)
        assert isinstance(owned[mutable], (FrozenDict, FrozenList))


def test_live_reader_catalog_is_frozen_against_same_size_edits(second_round):
    _, package, _, _ = second_round
    with BoundedSession(package) as session:
        expressions = session.membership_snapshot()
    with LiveSummaryEngine(package, batch_size=2) as reader:
        catalog, prepared = reader._history()
        assert isinstance(catalog, FrozenDict)
        # Same-size edits that the prepared view's structural signature cannot
        # see are refused at the source: top level and nested records alike.
        with pytest.raises(TypeError, match='read-only'):
            catalog['tokens_sha256'] = '0' * 64
        with pytest.raises(TypeError, match='read-only'):
            catalog['binding'] = '0' * 64
        nested = next(v for v in catalog.values() if isinstance(v, (dict, list)) and v)
        with pytest.raises(TypeError, match='read-only'):
            if isinstance(nested, dict):
                nested[next(iter(nested))] = None
            else:
                nested[0] = None
        assert reader._history() == (catalog, prepared)
        for expression in expressions.values():
            reader._required(expression)


def test_live_reader_rejects_unauthenticated_catalog_replacement(second_round, counts):
    _, package, _, _ = second_round
    with BoundedSession(package) as session:
        expressions = session.membership_snapshot()
    inherited = [e for e in _leaves(expressions.values()) if e['kind'] == 'inherited']
    assert inherited
    with LiveSummaryEngine(package, batch_size=2) as reader:
        original, _ = reader._history()
        # A same-size forgery: identical structure, one digest changed, so the
        # structural signature matches but the content binding does not.
        forged = thaw(original)
        forged['tokens_sha256'] = '0' * len(original['tokens_sha256'])
        reader.manifest['parent_history']['catalog'] = forged
        with pytest.raises(ValueError, match='binding'):
            reader._history()
        # It is never used, and the previous history is not silently reused.
        for _ in range(2):
            with pytest.raises(ValueError, match='binding'):
                reader._required(inherited[0])
        # A forged binding over the same content is also refused.
        rebound = thaw(original)
        rebound['binding'] = '0' * len(original['binding'])
        reader.manifest['parent_history']['catalog'] = rebound
        with pytest.raises(ValueError, match='binding'):
            reader._history()
        # Removing an authenticated history is refused rather than ignored.
        del reader.manifest['parent_history']['catalog']
        with pytest.raises(ValueError, match='removed'):
            reader._history()
        # Restoring the authenticated object resumes after one re-validation.
        reader.manifest['parent_history']['catalog'] = original
        counts['admission'] = 0
        catalog, _ = reader._history()
        assert catalog is original
        for expression in expressions.values():
            reader._required(expression)
        assert counts['admission'] == 2


def test_prepared_view_is_bound_to_its_catalog(second_round):
    full, _, _, _ = second_round
    with Source(full / 'params.py', batch_size=2) as source:
        catalog = source.parent_history
        prepared = PreparedHistory(catalog)
        copied = copy.deepcopy(catalog)
        with pytest.raises(ValueError, match='different catalog'):
            unit_trees(copied, prepared)
        with pytest.raises(ValueError, match='different catalog'):
            archived_nodes(copied, prepared=prepared)
        expression = next(
            e
            for n in archived_nodes(catalog).values()
            for e in _leaves([n.expression])
            if e['kind'] == 'inherited'
        )
        validate_expression(expression, catalog, prepared)
        with pytest.raises(ValueError, match='different catalog'):
            validate_expression(expression, copied, prepared)
        # A structural change to the same object is refused rather than reused.
        mutated = PreparedHistory(copied)
        copied['nodes'].pop(next(iter(copied['nodes'])))
        with pytest.raises(ValueError, match='different catalog'):
            unit_trees(copied, mutated)


def test_prepared_view_keeps_the_admission_budget(second_round):
    full, _, _, _ = second_round
    with Source(full / 'params.py', batch_size=2) as source:
        catalog = source.parent_history
        required = history_memory.admission(catalog)
        with pytest.raises(ValueError, match='admission budget exceeded'):
            PreparedHistory(catalog, memory_bytes=required - 1)
        assert PreparedHistory(catalog, memory_bytes=required).admitted == required
        with pytest.raises(ValueError, match='authenticated catalog'):
            PreparedHistory({'version': 2})
