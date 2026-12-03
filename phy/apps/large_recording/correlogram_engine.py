"""Bounded worker-only exact correlograms over authenticated raw memberships."""

from collections import OrderedDict
from dataclasses import replace

import numpy as np

from .correlograms import CorrelogramGrid, DuplicateFilter, PairAccumulator, checked_add
from .live_summaries import _check_cancel, _signature
from .refractory import RefractoryUnavailable
from .refractory_engine import ancestors
from .refractory_store import _chronological
from .source import hash_json
from .summary_store import SummaryStore, summary_store_reference


def source_batches(source, expressions, cancel=None, progress=None, amplitudes=False):
    """Authenticate once, then pread bounded rows without faulting whole mmaps.

    Row coordinates accompany batches for inherited/history membership readers.
    """
    names = {'spike_times.npy', 'spike_clusters.npy'}
    for expression in expressions.values():
        names |= source._required(expression)
    if amplitudes and 'amplitudes.npy' in source.manifest['source_array_inventory']:
        names.add('amplitudes.npy')
    source._open(names, cancel, progress)
    total = source.manifest['num_spikes']
    chunk = source._chunk_size(expressions, 256)
    previous = -1
    for start in range(0, total, chunk):
        _check_cancel(cancel)
        stop = min(start + chunk, total)
        batch = {}
        # Compressed history attributes have no scalar .npy file handle. Keep
        # ordinary spike inputs on bounded pread-style reads while delegating
        # only virtual attributes to the history decoder.
        virtual = names - source.handles.keys()
        if virtual:
            reader = getattr(source, '_read_batch', None)
            if not callable(reader):
                raise ValueError('Required history row decoder is unavailable.')
            decoded = reader(virtual, start, stop)
            if set(decoded) != virtual or any(
                not isinstance(value, np.ndarray)
                or value.shape != (stop - start,)
                or value.dtype.kind not in 'iu'
                for value in decoded.values()
            ):
                raise ValueError('History row decoder returned unaligned scalar attributes.')
            batch.update(decoded)
        for name in names - virtual:
            array = source.arrays[name]
            size = array.dtype.itemsize * (stop - start)
            handle = source.handles[name]
            handle.seek(array.offset + start * array.dtype.itemsize)
            raw = handle.read(size)
            if len(raw) != size:
                raise ValueError('Truncated correlogram source.')
            batch[name] = np.frombuffer(raw, dtype=array.dtype)
        ticks = batch['spike_times.npy']
        if ticks.dtype.kind not in 'iu' or (
            len(ticks)
            and (
                ticks[0] < previous
                or ticks[-1] >= source.manifest['num_samples']
                or ticks[-1] > np.iinfo(np.int64).max
                or np.any(ticks[1:] < ticks[:-1])
            )
        ):
            raise ValueError('Invalid chronological source timestamps.')
        if len(ticks):
            previous = int(ticks[-1])
        batch['spike_times.npy'] = ticks.astype(np.int64, copy=False)
        batch['start'], batch['stop'] = start, stop
        yield batch
        if progress:
            progress('full correlogram source rows', stop, total)
    source._unchanged()


class CountState:
    """One GLOBAL allocation/held-row budget for every filter and lag tail.

    Conservative 256 bytes/row reserves feed concatenations, masks and sort
    scratch as well as persistent components. Dense chains fail before feed.
    """

    def __init__(
        self,
        grid,
        pairs,
        *,
        memory_bytes=536870912,
        batch_size=100000,
        held_rows=None,
        dedup_units=(),
        **policy,
    ):
        self.memory_bytes, self.batch_size = int(memory_bytes), int(batch_size)
        self.filters, self.autos, self.unavailable = {}, {}, {}
        self.filtered_rows = 0
        units = set(np.asarray(pairs).reshape(-1).tolist())
        fixed = len(pairs) * (grid.n_bins * 8 + 128) + len(units) ** 2 * 8
        fixed += len(dedup_units) * (grid.n_bins * 8 + 2048)
        self.limit = min(held_rows or 1000000, (self.memory_bytes - fixed) // 256 - batch_size)
        if min(batch_size, self.limit) <= 0:
            raise ValueError('Correlogram graph and global scratch exceed memory budget.')
        self.raw = PairAccumulator(
            grid,
            pairs,
            batch_size=batch_size,
            max_tail=self.limit,
            max_bytes=memory_bytes,
            **policy,
        )
        self.fixed = fixed
        for unit in dedup_units:
            self.filters[unit] = DuplicateFilter(grid.sample_rate, self.limit)
            self.autos[unit] = PairAccumulator(
                grid,
                [(unit, unit)],
                batch_size=batch_size + self.limit,
                max_tail=self.limit,
                max_bytes=memory_bytes,
                **policy,
            )

    def check(self, incoming=0):
        held = len(self.raw.tail_ticks)
        held += self.filtered_rows
        if (
            held + incoming > self.limit
            or self.fixed + (held + incoming) * 256 > self.memory_bytes
        ):
            raise RefractoryUnavailable('Global correlogram held-row/scratch budget exceeded.')

    def filtered(self, unit, ticks, amplitudes, cancel=None, final=False):
        if unit in self.unavailable:
            return
        self.check(len(ticks) * 2)
        before = len(self.filters[unit].ticks) + len(self.autos[unit].tail_ticks)
        try:
            if amplitudes is None:
                raise RefractoryUnavailable('Raw amplitudes unavailable.')
            kept = self.filters[unit].feed(ticks, amplitudes, cancel, final=final)
            # Include the changed held component before admitting ACG feed scratch.
            after_filter = len(self.filters[unit].ticks) + len(self.autos[unit].tail_ticks)
            self.filtered_rows += after_filter - before
            before = after_filter
            self.check(len(kept))
            self.autos[unit].feed(kept, np.full(len(kept), unit, dtype=np.int64), cancel)
            self.filtered_rows += (
                len(self.filters[unit].ticks) + len(self.autos[unit].tail_ticks) - before
            )
        except RefractoryUnavailable as error:
            # Resource exhaustion is never converted to an approximate result.
            if 'budget' in str(error) or 'component' in str(error):
                raise
            self.unavailable[unit] = str(error)
            self.filtered_rows -= before
            del self.filters[unit], self.autos[unit]
        self.check()


def leaf_units(expression):
    """Disjoint original leaves only; splits/history require raw timestamps."""
    if expression['kind'] == 'source':
        return {expression['unit']}
    if expression['kind'] != 'union':
        return None
    result = set()
    for part in expression['parts']:
        leaves = leaf_units(part)
        if leaves is None or result & leaves:
            return None
        result |= leaves
    return result


def timestamp_batches(store, source, roots, cancel):
    """Reuse the authenticated merge even when a v2 store lacks amplitudes.

    Missing amplitudes are explicit NaNs for the duplicate filter, which marks
    dedup unavailable. Raw timestamp counts remain usable. No fabricated field
    is used for membership predicates or persisted as membership.
    """
    if 'amplitude' in store.dtype.names:
        yield from _chronological(store, source, roots, cancel)
        return

    class RawRows:
        def batches(self, root, batch_size, cancel):
            for rows in store.batches(root, batch_size, cancel):
                packed = np.empty(len(rows), dtype=rows.dtype.descr + [('amplitude', '<f8')])
                for name in rows.dtype.names:
                    packed[name] = rows[name]
                packed['amplitude'] = np.nan
                yield packed

    yield from _chronological(RawRows(), source, roots, cancel)


class CorrelogramEngine:
    """Serialized demand handle; one oriented cache entry per membership pair."""

    def __init__(
        self, source, memory_bytes=536870912, result_bytes=8388608, max_cells=1024, held_rows=None
    ):
        self.source = source
        self.memory_bytes, self.result_bytes = memory_bytes, result_bytes
        self.max_cells, self.held_rows = max_cells, held_rows
        self.results = OrderedDict()
        self.evidence = OrderedDict()
        self.catalog = None
        self.last_path = None

    def key(self, left, right, grid, dedup, policy, stamp, auto=False):
        a, b = hash_json(left), hash_json(right)
        from .preparation_resources import exclusion_radius

        active = bool(policy.get('exclude_auto' if auto else 'exclude_cross', False))
        relevant = (
            {
                'exclude': True,
                'radius': exclusion_radius(policy.get('exclusion_ms', 0.3), grid.sample_rate),
            }
            if active
            else {}
        )
        return hash_json(
            {
                'binding': self.source.binding_digest,
                'stamp': stamp,
                'memberships': sorted([a, b]),
                'grid': grid.binding,
                'dedup': dedup,
                'auto': auto,
                'policy': relevant,
            }
        ), a > b

    def resolve(
        self,
        expressions,
        grid=None,
        dedup=True,
        cancel=None,
        progress=None,
        prepared_only=False,
        allow_incompatible=True,
        deliver=None,
        **policy,
    ):
        from .correlogram_store import CorrelogramStore

        grid = grid or CorrelogramGrid(self.source.manifest['sample_rate'])
        if len(expressions) * (len(expressions) + 1) // 2 > self.max_cells:
            raise ValueError('Selected correlogram grid exceeds cell budget.')
        units = list(expressions)
        pairs = [(a, b) for i, a in enumerate(units) for b in units[i:]]
        output_bytes = len(pairs) * grid.n_bins * 32
        if output_bytes + self.result_bytes >= self.memory_bytes:
            raise ValueError('Selected correlogram outputs exceed request memory budget.')
        _check_cancel(cancel)
        # A corrupt optional attachment must not bless old cached evidence.
        reference = summary_store_reference(self.source.path, allow_invalid=True)
        timestamp_signatures = self.timestamp_signatures()
        store = CorrelogramStore.optional(
            self.source,
            grid,
            catalog=self.catalog,
            memory_bytes=self.memory_bytes - self.result_bytes - output_bytes,
        )
        if store:
            self.catalog = store.catalog
        stamp = hash_json(
            {
                'histograms': store.stamp if store else None,
                'timestamps': repr(reference),
                'files': timestamp_signatures,
            }
        )
        ready, missing, keys = {}, {}, {}
        consumed_source = []

        def verify():
            _check_cancel(cancel)
            if store:
                store.check()
            if summary_store_reference(self.source.path, allow_invalid=True) != reference:
                raise ValueError('Timestamp attachment changed before correlogram publication.')
            if self.timestamp_signatures() != timestamp_signatures:
                raise ValueError('Timestamp payload changed before correlogram publication.')
            for signatures, metadata in consumed_source:
                self.check_source(signatures, metadata)

        def receipt(values):
            copied = {pair: dict(value) for pair, value in values.items()}
            for pair, value in copied.items():
                if value['status'] == 'full':
                    value['counts'].flags.writeable = False
                    value.update(
                        evidence_key=keys[pair][0], artifact_stamp=stamp, grid=grid.binding
                    )
            return copied

        try:
            for a, b in pairs:
                left, right = expressions[a], expressions[b]
                use_dedup = bool(dedup and a == b)
                key, reverse = self.key(left, right, grid, use_dedup, policy, stamp, a == b)
                keys[a, b] = key, reverse
                cached = self.results.get(key)
                value = None
                if cached is not None:
                    # Source fallback cache requires its original handle signatures.
                    if cached[1] == 'source':
                        self.check_source(cached[2], cached[3])
                        consumed_source.append((cached[2], cached[3]))
                    value = cached[0][::-1] if reverse else cached[0]
                    self.results.move_to_end(key)
                elif store is not None:
                    from .preparation_resources import exclusion_radius

                    evidence_key, ev_reverse = self.key(
                        left, right, grid, use_dedup, {}, store.stamp, a == b
                    )
                    evidence = self.evidence.get(evidence_key)
                    if evidence is None:
                        evidence = store.evidence(
                            left, right, use_dedup, auto=a == b, cancel=cancel
                        )
                        if evidence.raw is not None:
                            if ev_reverse:
                                evidence = replace(
                                    evidence,
                                    raw=evidence.raw[::-1].copy(),
                                    correction=evidence.correction[::-1].copy()
                                    if evidence.correction is not None
                                    else None,
                                )
                            self.evidence[evidence_key] = evidence
                    excluded = bool(
                        policy.get('exclude_auto' if a == b else 'exclude_cross', False)
                    )
                    value, capability, reason = evidence.project(
                        grid,
                        excluded,
                        exclusion_radius(policy.get('exclusion_ms', 0.3), grid.sample_rate),
                    )
                    if value is not None and ev_reverse:
                        value = value[::-1]
                    if (
                        value is None
                        and not allow_incompatible
                        and capability.value in ('grid-mismatch', 'unsupported-policy')
                    ):
                        ready[a, b] = {'status': 'unavailable', 'message': reason}
                        continue
                if value is not None:
                    ready[a, b] = {'status': 'full', 'counts': value}
                else:
                    missing[a, b] = (left, right, use_dedup)
            verify()
            if deliver and ready:
                deliver(receipt(ready), False)
            if not prepared_only and missing:
                try:

                    def publish_cohort(values):
                        verify()
                        deliver(receipt(values), False)

                    computed = self._demand(
                        missing,
                        grid,
                        cancel,
                        progress,
                        policy,
                        deliver=publish_cohort if deliver else None,
                    )
                    if self.last_path == 'source':
                        consumed_source.append(
                            (dict(self.source.path_signatures), self.source.metadata_signature)
                        )
                    ready.update(computed)
                    for pair, result in computed.items():
                        if result['status'] != 'full':
                            continue
                        key, reverse = keys[pair]
                        value = result['counts'][::-1].copy() if reverse else result['counts']
                        value.flags.writeable = False
                        self.results[key] = (
                            value,
                            self.last_path,
                            dict(self.source.path_signatures),
                            self.source.metadata_signature,
                        )
                    while self.results and (
                        len(self.results) > self.max_cells
                        or sum(v[0].nbytes for v in self.results.values()) > self.result_bytes
                    ):
                        self.results.popitem(last=False)
                except (OSError, ValueError) as error:
                    if deliver and not isinstance(error, FileNotFoundError):
                        raise  # Revoke any previously delivered cells on integrity failure.
                    ready.update(
                        {p: {'status': 'unavailable', 'message': str(error)} for p in missing}
                    )
            _check_cancel(cancel)
            if store:
                store.check()
            if summary_store_reference(self.source.path, allow_invalid=True) != reference:
                raise ValueError('Timestamp attachment changed before correlogram publication.')
            if self.timestamp_signatures() != timestamp_signatures:
                raise ValueError('Timestamp payload changed before correlogram publication.')
            # Revalidate even cache hits after resolving the rest of the selection.
            for signatures, metadata in consumed_source:
                self.check_source(signatures, metadata)
            for pair, result in ready.items():
                if result['status'] == 'full':
                    result['counts'].flags.writeable = False
                    result.update(
                        evidence_key=keys[pair][0], artifact_stamp=stamp, grid=grid.binding
                    )
            while self.evidence and (
                len(self.evidence) > self.max_cells
                or sum(e.nbytes for e in self.evidence.values())
                + sum(v[0].nbytes for v in self.results.values())
                > self.result_bytes
            ):
                self.evidence.popitem(last=False)
            return ready
        finally:
            if store:
                store.close()

    def check_source(self, signatures, metadata):
        for name, signature in signatures.items():
            if _signature((self.source.source_dir / name).stat()) != signature:
                raise ValueError('Cached correlogram source changed before publication.')
        if metadata is not None and self.source._metadata_state() != metadata:
            raise ValueError('Cached correlogram source metadata changed.')

    def timestamp_signatures(self):
        """Pin payload AND index for warm timestamp results, without source I/O."""
        import json

        from .summary_store import REFERENCE

        path = self.source.path / '.phy' / REFERENCE
        if not path.exists():
            return None
        try:
            if path.stat().st_size > 65536:
                return {'unavailable_reference': _signature(path.stat())}
            ref = json.loads(path.read_bytes())
            root = self.source.path / ref['path']
            return {name: _signature((root / name).stat()) for name in ('index.json', 'data.bin')}
        except (OSError, ValueError, KeyError, TypeError) as error:
            # Independent trusted histogram records remain useful if the optional
            # timestamp store has gone offline. Missing demand stays unavailable.
            return {'unavailable': str(error)}

    def _demand(self, cells, grid, cancel, progress, policy, deliver=None):
        """Independent indexed root cohorts; a single sweep for source fallback.

        Cells sharing any source root belong to one connected component. Exhaust
        all roots in a component before publishing it; never scan a root twice.
        A dense matrix usually connects everything and therefore completes at EOF.
        """
        store = None
        try:
            try:
                if summary_store_reference(self.source.path) is not None:
                    store = SummaryStore(self.source)
            except (OSError, ValueError, KeyError, TypeError):
                # No timestamp bytes have contributed to a result yet. An absent
                # or invalid optional snapshot can use independently authenticated
                # original source. Failures after cohort publication still revoke
                # the generation and never restart a partially consumed scan.
                store = None
            expressions = {hash_json(e): e for c in cells.values() for e in c[:2]}
            required = set().union(*(self.source._required(e) for e in expressions.values()))
            from .parent_history import TOKENS

            available = {'amplitudes.npy'}
            if store is not None and getattr(store, 'parent_tokens', False):
                available.add(TOKENS)
            indexed = store is not None and store.timestamps and required <= available
            cohorts = []
            if indexed:
                for pair, cell in cells.items():
                    roots = ancestors(cell[0]) | ancestors(cell[1])
                    joined = {pair: cell}
                    retained = []
                    for old_roots, old_cells in cohorts:
                        if roots & old_roots:
                            roots |= old_roots
                            joined.update(old_cells)
                        else:
                            retained.append((old_roots, old_cells))
                    # Existing components are disjoint, so the union above cannot
                    # acquire a root from a previously nonintersecting component.
                    cohorts = retained + [(roots, joined)]
            else:
                cohorts = [(set(), cells)]
            results = {}
            for _, cohort in cohorts:
                _check_cancel(cancel)
                computed = self._demand_cohort(cohort, grid, cancel, progress, policy, store)
                if deliver:
                    deliver(computed)
                results.update(computed)
            return results
        finally:
            if store:
                store.close()

    def _demand_cohort(self, cells, grid, cancel, progress, policy, store):
        """Read the union of selected roots once; authenticate to exhaustion."""
        expressions = {hash_json(e): e for c in cells.values() for e in c[:2]}
        source = self.source
        roots = set().union(*(ancestors(e) for e in expressions.values()))
        states = {}
        # Reserve result/cache/catalog memory separately from streaming scratch.
        work_bytes = (
            self.memory_bytes
            - self.result_bytes * 4
            - len(cells) * grid.n_bins * 32
            - 1048576
            - (self.catalog.resident_bytes if self.catalog is not None else 0)
            - (store.index_memory_bytes if store is not None else 0)
        )
        if work_bytes <= 0:
            raise ValueError('Correlogram outputs exceed the request memory budget.')
        source_budget = min(source.max_bytes, work_bytes // 4)
        per_cell = (work_bytes - source_budget) // len(cells)
        # Bound feeds by aggregate admission rather than reserving 4096 rows in
        # every cell regardless of remaining memory. Fixed worst-case includes
        # intersection graph and a deduplicated ACG/filter.
        fixed = 5 * (grid.n_bins * 8 + 2048) + 128
        feed_rows = min(source.batch_size, 4096, max(1, (per_cell - fixed) // 1024))
        # Partition each cross into left-only/right-only/intersection categories.
        # This counts distinct shared-root events without duplicating a self row.
        for pair, (left, right, dedup) in cells.items():
            auto = pair[0] == pair[1]
            graph = [(0, 0)] if auto else [(0, 1), (0, 2), (1, 2), (2, 2)]
            cell_policy = dict(policy)
            if not auto:
                cell_policy['exclude_auto'] = policy.get('exclude_cross', False)
            states[pair] = CountState(
                grid,
                graph,
                memory_bytes=per_cell,
                batch_size=feed_rows,
                held_rows=self.held_rows,
                dedup_units=(0,) if dedup else (),
                **cell_policy,
            )
        original_max_bytes = source.max_bytes
        source.max_bytes = source_budget
        try:
            required = set().union(*(source._required(e) for e in expressions.values()))
            # Future stores may carry extra capabilities. Ask for what is consumed.
            from .parent_history import TOKENS

            available = {'amplitudes.npy'}
            if store is not None and getattr(store, 'parent_tokens', False):
                available.add(TOKENS)
            timestamp_ok = store is not None and store.timestamps and required <= available
            if timestamp_ok:
                if 'amplitudes.npy' in required and 'amplitude' not in store.dtype.names:
                    raise ValueError('Amplitude membership requires authenticated raw amplitudes.')
                batches = timestamp_batches(store, source, roots, cancel)
                self.last_path = 'timestamps'
            else:
                batches = source_batches(source, expressions, cancel, progress, amplitudes=True)
                self.last_path = 'source'
            for batch in batches:
                _check_cancel(cancel)
                ticks = batch['spike_times.npy']
                for start in range(0, len(ticks), feed_rows):
                    stop = min(start + feed_rows, len(ticks))
                    # Keep absolute source coordinates for future history token masks.
                    part = {
                        k: v[start:stop] if isinstance(v, np.ndarray) else v
                        for k, v in batch.items()
                    }
                    if 'start' in batch:
                        part['start'], part['stop'] = batch['start'] + start, batch['start'] + stop
                    memo = {}
                    for pair, (left, right, dedup) in cells.items():
                        state = states[pair]
                        lm = source._mask(left, part, memo)
                        rm = source._mask(right, part, memo)
                        selected = lm | rm
                        t = part['spike_times.npy'][selected]
                        auto = pair[0] == pair[1]
                        labels = (
                            np.zeros(len(t), dtype=np.int64)
                            if auto
                            else (lm[selected].astype(np.int64) + 2 * rm[selected] - 1)
                        )
                        state.check(len(t) * 2)
                        state.raw.feed(t, labels, cancel)
                        if dedup:
                            amplitudes = part.get('amplitudes.npy')
                            state.filtered(
                                0,
                                t,
                                amplitudes[selected] if amplitudes is not None else None,
                                cancel,
                            )
                        state.check()
                if progress:
                    progress('full correlogram timestamp rows', 0, None)
            # Exhausting _chronological exhausts every per-unit hash iterator.
            if self.last_path == 'source':
                source._unchanged()
            results = {}
            for pair, (_, _, dedup) in cells.items():
                state = states[pair]
                if dedup:
                    state.filtered(0, np.empty(0, dtype=np.int64), np.empty(0), cancel, final=True)
                    if 0 in state.unavailable:
                        results[pair] = {'status': 'unavailable', 'message': state.unavailable[0]}
                        continue
                    value = state.autos[0].pair(0, 0).copy()
                elif pair[0] == pair[1]:
                    value = state.raw.pair(0, 0).copy()
                else:
                    value = state.raw.pair(0, 1).copy()
                    for a, b in ((0, 2), (2, 1)):
                        checked_add(value, state.raw.pair(a, b))
                    intersection = state.raw.pair(2, 2).copy()
                    central = int(intersection[grid.half_bins])
                    if central > np.iinfo(np.int64).max // 2:
                        raise OverflowError('Central cross counts exceed int64.')
                    intersection[grid.half_bins] = central * 2
                    checked_add(value, intersection)
                value.flags.writeable = False
                results[pair] = {'status': 'full', 'counts': value}
            _check_cancel(cancel)
            return results
        finally:
            source.max_bytes = original_max_bytes
