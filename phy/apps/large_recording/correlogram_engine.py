"""Bounded worker-only exact correlograms over authenticated raw memberships."""

from collections import OrderedDict
from contextlib import nullcontext, suppress
from dataclasses import dataclass, replace

import numpy as np

from .correlogram_evidence import CellEvidence
from .correlogram_session_cache import PERSISTED
from .correlograms import (
    CorrelogramGrid,
    DuplicateFilter,
    PairAccumulator,
    _RawNearAccumulator,
    checked_add,
)
from .live_summaries import LiveSummaryEngine, _check_cancel, _signature
from .refractory import RefractoryUnavailable
from .refractory_engine import ancestors
from .refractory_store import _chronological
from .source import hash_json
from .summary_store import SummaryStore, summary_store_reference

# Bump when counting, deduplication or near-zero correction semantics change.
# v2: v1 mixed exclusion sweeps stored raw-only evidence under the full
# persistent key; raw and projected evidence are now separated.
PERSISTENT_SCHEMA = (
    'phy-ccg-evidence-v2;amplitude-priority-complete-components-round-0.3ms-v1;'
    'inclusive-pair-lag-v1'
)


@dataclass(frozen=True)
class _EvidenceEntry:
    product: CellEvidence
    path: str
    signatures: tuple = ()
    metadata: object = None

    @property
    def nbytes(self):
        # Include retained provenance and cache bookkeeping, not only arrays.
        return self.product.nbytes + 512 + 256 * len(self.signatures)


def _oriented(product, reverse):
    if not reverse or product.raw is None:
        return product
    return replace(
        product,
        raw=product.raw[::-1].copy(),
        correction=product.correction[::-1].copy() if product.correction is not None else None,
        populations=product.populations[::-1] if product.populations is not None else None,
    )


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
        collect_evidence=False,
        **policy,
    ):
        self.memory_bytes, self.batch_size = int(memory_bytes), int(batch_size)
        self.filters, self.autos, self.unavailable = {}, {}, {}
        self.filtered_rows = 0
        self.populations, self.kept_counts = {}, {}
        units = set(np.asarray(pairs).reshape(-1).tolist())
        fixed = len(pairs) * (grid.n_bins * 8 + 128) + len(units) ** 2 * 8
        fixed += len(dedup_units) * (grid.n_bins * 8 + 2048)
        if collect_evidence:
            fixed += len(pairs) * grid.near_bins * 8 + len(units) ** 2 * 8
        self.limit = min(held_rows or 1000000, (self.memory_bytes - fixed) // 256 - batch_size)
        if min(batch_size, self.limit) <= 0:
            raise ValueError('Correlogram graph and global scratch exceed memory budget.')
        self.raw = (_RawNearAccumulator if collect_evidence else PairAccumulator)(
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
            self.kept_counts[unit] = self.kept_counts.get(unit, 0) + len(kept)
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


def _disjoint(left, right, memo=None):
    """Prove structural disjointness; unknown relationships stay on generic path."""
    memo = {} if memo is None else memo
    key = (id(left), id(right))
    if key in memo:
        return memo[key]
    memo[key] = False
    if not (ancestors(left) & ancestors(right)):
        proof = True
    elif left['kind'] == 'union':
        proof = all(_disjoint(part, right, memo) for part in left['parts'])
    elif right['kind'] == 'union':
        proof = all(_disjoint(left, part, memo) for part in right['parts'])
    elif left['kind'] == right['kind'] == 'inherited':
        proof = left['binding'] == right['binding'] and not (
            set(left['tokens']) & set(right['tokens'])
        )
    elif left['kind'] == right['kind'] == 'split' and (
        left['parent'] == right['parent']
        and left['predicate'] == right['predicate']
        and left['selected'] != right['selected']
    ):
        proof = True
    elif left['kind'] == 'split':
        proof = _disjoint(left['parent'], right, memo)
        if not proof and right['kind'] == 'split':
            proof = _disjoint(left, right['parent'], memo)
    elif right['kind'] == 'split':
        proof = _disjoint(left, right['parent'], memo)
    else:
        proof = False
    memo[key] = proof
    return proof


def _shared_units(cells):
    """Assign dense labels only after every requested membership is proven disjoint."""
    expressions = {}
    for (a, b), (left, right, _) in cells.items():
        expressions[a], expressions[b] = left, right
    values = list(expressions.values())
    memo = {}
    if not all(_disjoint(a, b, memo) for i, a in enumerate(values) for b in values[i + 1 :]):
        return None
    return {unit: index for index, unit in enumerate(expressions)}, expressions


def timestamp_batches(store, source, roots, cancel, finished=None):
    """Merge authenticated timestamp rows, tracking naturally exhausted roots.

    A finished marker becomes usable only after the caller has counted the next
    complete merged output batch: the merger may still hold the root's final rows.
    Legacy stores missing amplitudes retain explicit unavailable dedup semantics.
    """
    if finished is None and 'amplitude' in store.dtype.names:
        yield from _chronological(store, source, roots, cancel)
        return

    class TimestampRows:
        def __getattr__(self, name):
            return getattr(store, name)

        def batches(self, root, batch_size, cancel):
            batches = store.batches(root, batch_size, cancel)
            try:
                for rows in batches:
                    if 'amplitude' not in rows.dtype.names:
                        packed = np.empty(
                            len(rows), dtype=rows.dtype.descr + [('amplitude', '<f8')]
                        )
                        for name in rows.dtype.names:
                            packed[name] = rows[name]
                        packed['amplitude'] = np.nan
                        rows = packed
                    yield rows
                if finished is not None:
                    finished.add(root)
            finally:
                batches.close()

    yield from _chronological(TimestampRows(), source, roots, cancel)


class CorrelogramEngine:
    """Serialized demand handle; one oriented cache entry per membership pair."""

    # Both orientations share one product. Keep the independent byte limits.
    _grid_cells = 64 * 65 // 2

    def __init__(
        self,
        source,
        memory_bytes=536870912,
        result_bytes=8388608,
        max_cells=_grid_cells,
        held_rows=None,
    ):
        self.source = source
        # Exposure is immutable for this source binding, independent of curation
        # and grid. Do not traverse a long interval list for every visible cell.
        self._valid_samples = sum(
            int(end) - int(start) for start, end in source.manifest['valid_intervals']
        )
        self.memory_bytes, self.result_bytes = memory_bytes, result_bytes
        self.max_cells, self.held_rows = max_cells, held_rows
        self.results = OrderedDict()
        self.evidence = OrderedDict()
        self.catalog = None
        self.session_cache = None
        # Optional cross-session products of demand computations, keyed by
        # ``persistent_key``; read after the session spill, written only after
        # a verified publication.
        self.persistent_cache = None
        self.require_persistence = False
        self.cache_order = OrderedDict()
        self.last_path = None

    def _touch(self, kind, key):
        self.cache_order.pop((kind, key), None)
        self.cache_order[kind, key] = None

    def _trim(self):
        # Account once per publication, not once per cell added or evicted.
        size = sum(e.nbytes for e in self.evidence.values()) + sum(
            v[0].nbytes + 512 for v in self.results.values()
        )
        while self.cache_order and (
            len(self.evidence) + len(self.results) > self.max_cells or size > self.result_bytes
        ):
            (kind, key), _ = self.cache_order.popitem(last=False)
            if kind == 'evidence':
                entry = self.evidence.pop(key, None)
                if entry is not None:
                    size -= entry.nbytes
            else:
                result = self.results.pop(key, None)
                if result is not None:
                    size -= result[0].nbytes + 512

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

    def persistent_key(self, left, right, grid, dedup, auto=False):
        """Cross-session identity of policy-independent exact evidence.

        Exact full-recording counts depend only on the content-authenticated
        source binding (array digests, assignment revision and time base), each
        side's exact membership expression, the grid and the counting semantics,
        not on which authenticated path (timestamps or source) produced them or
        on unrelated optional attachments. Orientation matches ``key``.
        """
        a, b = hash_json(left), hash_json(right)
        return hash_json(
            {
                'schema': PERSISTENT_SCHEMA,
                'binding': self.source.binding_digest,
                'memberships': sorted([a, b]),
                'grid': grid.binding,
                'near_radius': int(grid.near_radius),
                'dedup': dedup,
                'auto': auto,
            }
        ), a > b

    def _projected_key(self, left, right, grid, dedup, policy, auto):
        """One exact custom exclusion result, never a raw evidence product."""
        from .preparation_resources import exclusion_radius

        if not policy.get('exclude_auto' if auto else 'exclude_cross', False):
            return None
        radius = exclusion_radius(policy.get('exclusion_ms', 0.3), grid.sample_rate)
        if radius == grid.near_radius or radius >= grid.max_lag:
            return None
        return self.key(left, right, grid, dedup, policy, PERSISTENT_SCHEMA, auto)[0]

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
        pairs=None,
        **policy,
    ):
        from .correlogram_store import CorrelogramStore

        grid = grid or CorrelogramGrid(self.source.manifest['sample_rate'])
        units = list(expressions)
        if pairs is None:
            if len(units) * (len(units) + 1) // 2 > self.max_cells:
                raise ValueError('Selected correlogram grid exceeds cell budget.')
            pairs = [(a, b) for i, a in enumerate(units) for b in units[i:]]
        else:
            # Explicit edges permit edited-unit stars without a quadratic clique.
            # Bound and validate before opening any artifacts or source arrays.
            selected, seen = [], set()
            for a, b in pairs:
                if a not in expressions or b not in expressions:
                    raise ValueError('Correlogram pair references an unknown membership.')
                identity = frozenset((a, b))
                if identity in seen:
                    raise ValueError('Repeated unordered correlogram pair.')
                seen.add(identity)
                selected.append((a, b))
                if len(selected) > self.max_cells:
                    raise ValueError('Selected correlogram grid exceeds cell budget.')
            pairs = selected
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
        metadata_only = set()
        consumed_source = []
        staged_evidence, staged_results, candidates = {}, {}, {}
        persist = {}  # Cross-session key -> verified product awaiting admission.

        source_authorities = set()

        def consume_source(signatures, metadata):
            authority = (tuple(sorted(signatures.items())), hash_json(metadata))
            if authority not in source_authorities:
                self.check_source(signatures, metadata)
                source_authorities.add(authority)
                consumed_source.append((signatures, metadata))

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
                if cached is None and self.persistent_cache is not None:
                    projected = self._projected_key(left, right, grid, use_dedup, policy, a == b)
                    hit = self.persistent_cache.get(projected) if projected is not None else None
                    if hit is not None:
                        # Counts already include precisely the requested exclusion.
                        product = hit.product
                        if product.raw is None or len(product.raw) != grid.n_bins:
                            raise ValueError('Projected correlogram does not match query grid.')
                        ready[a, b] = {
                            'status': 'full',
                            'counts': product.raw[::-1] if reverse else product.raw,
                            'populations': product.populations[::-1]
                            if reverse and product.populations
                            else product.populations,
                            'firing_rate': product.rate(grid, self._valid_samples),
                        }
                        continue
                value = None
                population = None
                result_metadata = {}
                if cached is not None and cached[1] == 'source':
                    try:
                        consume_source(cached[2], cached[3])
                    except FileNotFoundError:
                        if store is None:
                            raise
                        cached = None
                if cached is not None:
                    # Source fallback cache requires its original handle signatures.
                    if cached[1] == 'source':
                        consume_source(cached[2], cached[3])
                    value = cached[0][::-1] if reverse else cached[0]
                    if len(cached) > 4:
                        result_metadata = dict(cached[4])
                        if reverse and result_metadata.get('populations') is not None:
                            result_metadata['populations'] = result_metadata['populations'][::-1]
                    self.results.move_to_end(key)
                    self._touch('result', key)
                else:
                    from .preparation_resources import exclusion_radius

                    demand_key, ev_reverse = self.key(
                        left, right, grid, use_dedup, {}, stamp, a == b
                    )
                    entry = self.evidence.get(demand_key)
                    if entry is None and self.session_cache is not None:
                        entry = self.session_cache.get(demand_key)
                        if entry is not None:
                            staged_evidence[demand_key] = entry
                    if entry is None and self.persistent_cache is not None:
                        # Same canonical orientation as ``demand_key``.
                        persistent = self.persistent_key(left, right, grid, use_dedup, a == b)[0]
                        entry = self.persistent_cache.get(persistent)
                        if entry is not None:
                            staged_evidence[demand_key] = entry
                        elif not policy.get('exclude_auto' if a == b else 'exclude_cross', False):
                            # A mixed custom sweep can produce uncorrected raw
                            # counts. Never promote them to full evidence in RAM.
                            entry = self.persistent_cache.get(hash_json({'raw_only': persistent}))
                    ev_key = demand_key
                    if entry is not None and entry.path == 'source':
                        try:
                            consume_source(dict(entry.signatures), entry.metadata)
                        except FileNotFoundError:
                            if store is None:
                                raise
                            # Missing optional population inputs must not hide
                            # an independently authenticated prepared histogram.
                            entry = None
                            staged_evidence.pop(demand_key, None)
                    if entry is None and store is not None:
                        ev_key, ev_reverse = self.key(
                            left, right, grid, use_dedup, {}, store.stamp, a == b
                        )
                        entry = self.evidence.get(ev_key)
                        if entry is None:
                            evidence = store.evidence(
                                left, right, use_dedup, auto=a == b, cancel=cancel
                            )
                            entry = _EvidenceEntry(_oriented(evidence, ev_reverse), 'prepared')
                            if evidence.raw is not None:
                                staged_evidence[ev_key] = entry
                    if entry is not None:
                        population = entry.product.populations
                        if ev_key in self.evidence:
                            self._touch('evidence', ev_key)
                        excluded = bool(
                            policy.get('exclude_auto' if a == b else 'exclude_cross', False)
                        )
                        value, capability, reason = entry.product.project(
                            grid,
                            excluded,
                            exclusion_radius(policy.get('exclusion_ms', 0.3), grid.sample_rate),
                        )
                        if value is not None and ev_reverse:
                            value = value[::-1]
                        if (
                            value is None
                            and entry.path == 'prepared'
                            and not allow_incompatible
                            and capability.value in ('grid-mismatch', 'unsupported-policy')
                        ):
                            ready[a, b] = {'status': 'unavailable', 'message': reason}
                            continue
                if value is not None:
                    ready[a, b] = {'status': 'full', 'counts': value, **result_metadata}
                    if population is not None:
                        ready[a, b]['populations'] = population[::-1] if ev_reverse else population
                        ready[a, b]['firing_rate'] = entry.product.rate(grid, self._valid_samples)
                    elif use_dedup:
                        # Old standalone CCG stores may predate retained-spike
                        # metadata and have no RP attachment. Display their
                        # verified histogram immediately; fill the missing scalar
                        # once from a complete calculation when inputs exist.
                        ready[a, b]['message'] = (
                            'full counts; computing complete spike count for rate reference'
                        )
                        missing[a, b] = (left, right, use_dedup)
                        metadata_only.add((a, b))
                else:
                    missing[a, b] = (left, right, use_dedup)
            verify()
            if deliver and ready:
                deliver(receipt(ready), False)
            if not prepared_only and missing:
                try:

                    def publish_cohort(values):
                        if self.last_path == 'source':
                            consume_source(
                                dict(self.source.path_signatures), self.source.metadata_signature
                            )
                        for pair in values:
                            entry = candidates.get(pair)
                            if entry is not None and entry.path == 'source':
                                consume_source(dict(entry.signatures), entry.metadata)
                        verify()
                        deliver(
                            receipt(
                                {
                                    pair: ready[pair]
                                    if pair in metadata_only and value['status'] != 'full'
                                    else value
                                    for pair, value in values.items()
                                }
                            ),
                            False,
                        )

                    computed = self._demand(
                        missing,
                        grid,
                        cancel,
                        progress,
                        policy,
                        deliver=publish_cohort if deliver else None,
                        candidates=candidates,
                    )
                    if self.last_path == 'source':
                        consume_source(
                            dict(self.source.path_signatures), self.source.metadata_signature
                        )
                    for pair in metadata_only:
                        if computed[pair]['status'] != 'full':
                            computed[pair] = {
                                **ready[pair],
                                'message': 'full counts; rate reference unavailable: '
                                + computed[pair].get(
                                    'message', 'complete spike count unavailable'
                                ),
                            }
                    ready.update(computed)
                    for pair, result in computed.items():
                        if result['status'] != 'full':
                            continue
                        key, reverse = keys[pair]
                        entry = candidates.get(pair)
                        if (
                            pair in metadata_only
                            and entry is None
                            and result.get('firing_rate') is None
                        ):
                            continue
                        if entry is not None:
                            left, right, use_dedup = missing[pair]
                            ev_key, ev_reverse = self.key(
                                left, right, grid, use_dedup, {}, stamp, pair[0] == pair[1]
                            )
                            staged_evidence[ev_key] = replace(
                                entry, product=_oriented(entry.product, ev_reverse)
                            )
                            if self.persistent_cache is not None:
                                persistent = self.persistent_key(
                                    left, right, grid, use_dedup, pair[0] == pair[1]
                                )[0]
                                persist[persistent] = staged_evidence[ev_key]
                        else:
                            value = result['counts'][::-1].copy() if reverse else result['counts']
                            value.flags.writeable = False
                            staged_results[key] = (
                                value,
                                self.last_path,
                                dict(self.source.path_signatures),
                                self.source.metadata_signature,
                                {
                                    'populations': result['populations'][::-1]
                                    if reverse and result.get('populations') is not None
                                    else result.get('populations'),
                                    'firing_rate': result.get('firing_rate'),
                                },
                            )
                            if self.persistent_cache is not None:
                                left, right, use_dedup = missing[pair]
                                auto = pair[0] == pair[1]
                                persistent = self._projected_key(
                                    left, right, grid, use_dedup, policy, auto
                                )
                                if persistent is None:
                                    # Only the other axis was excluded. Reserve
                                    # the primary key for raw + correction evidence.
                                    raw_key = self.persistent_key(
                                        left, right, grid, use_dedup, auto
                                    )[0]
                                    persistent = hash_json({'raw_only': raw_key})
                                product = CellEvidence(
                                    value, populations=staged_results[key][4]['populations']
                                )
                                persist[persistent] = _EvidenceEntry(product, self.last_path)
                except (OSError, ValueError) as error:
                    if deliver and not isinstance(error, FileNotFoundError):
                        raise  # Revoke any previously delivered cells on integrity failure.
                    persist.clear()
                    staged_evidence.clear()
                    staged_results.clear()
                    ready.update(
                        {
                            p: (
                                {
                                    **ready[p],
                                    'message': f'full counts; rate reference unavailable: {error}',
                                }
                                if p in metadata_only
                                else {'status': 'unavailable', 'message': str(error)}
                            )
                            for p in missing
                        }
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
            # Disk writes are interruptible; neither partial spill nor RAM
            # admissions survive cancellation or a failed publication.
            before = self.evidence.copy(), self.results.copy(), self.cache_order.copy()
            try:
                with (
                    self.session_cache.admission(cancel)
                    if self.session_cache is not None
                    else nullcontext()
                ):
                    for key, entry in staged_evidence.items():
                        _check_cancel(cancel)
                        if self.session_cache is not None and entry.path not in (
                            'prepared',
                            PERSISTED,
                        ):
                            self.session_cache.put(key, entry, cancel=cancel)
                        _check_cancel(cancel)
                        self.evidence[key] = entry
                        self._touch('evidence', key)
                    for key, entry in staged_results.items():
                        _check_cancel(cancel)
                        self.results[key] = entry
                        self._touch('result', key)
                    if staged_evidence or staged_results:
                        self._trim()
                    verify()
            except BaseException:
                self.evidence, self.results, self.cache_order = before
                raise
            # Only verified publications reach other sessions. These products
            # are valid even if this request is cancelled now, so keep them.
            for persistent, entry in persist.items():
                if entry.path in ('source', 'timestamps'):
                    if self.require_persistence:
                        _check_cancel(cancel)
                        if not self.persistent_cache.put(persistent, entry):
                            raise OSError(
                                'Could not retain full correlograms. Check available disk space and permissions.'
                            )
                    else:
                        # Optional retention never affects online delivery.
                        with suppress(OSError, ValueError):
                            self.persistent_cache.put(persistent, entry)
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

    def _demand(self, cells, grid, cancel, progress, policy, deliver=None, candidates=None):
        """Independent indexed root cohorts; a single sweep for source fallback.

        Cells sharing source roots use one chronological merge. Publish each cell
        after its required roots authenticate and their final rows are counted;
        never scan a root twice. Source fallback publishes after its one sweep.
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
            if indexed and progress:
                # The root sets of indexed cohorts are disjoint. Count every
                # authenticated row once, across all cohorts of this request.
                total_rows = sum(
                    store.index['units'][str(root)]['count']
                    for roots, _ in cohorts
                    for root in roots
                )
                completed = 0
                report = progress

                def progress(stage, done, total):
                    nonlocal completed
                    if stage == 'full correlogram timestamp rows':
                        completed += done
                        report(stage, completed, total_rows)
                    else:
                        report(stage, done, total)

            for _, cohort in cohorts:
                _check_cancel(cancel)
                computed = self._demand_cohort(
                    cohort, grid, cancel, progress, policy, store, candidates, deliver
                )
                results.update(computed)
            return results
        finally:
            if store:
                store.close()

    def _demand_cohort(
        self, cells, grid, cancel, progress, policy, store, candidates=None, deliver=None
    ):
        """Read the union of selected roots once; authenticate to exhaustion."""
        expressions = {hash_json(e): e for c in cells.values() for e in c[:2]}
        source = self.source
        roots = set().union(*(ancestors(e) for e in expressions.values()))
        from .preparation_resources import exclusion_radius

        radius = exclusion_radius(policy.get('exclusion_ms', 0.3), grid.sample_rate)
        # Custom radii retain the exact policy-specific fallback. Default products
        # are policy-independent and can serve both switches without another scan.
        collect = (
            radius == grid.near_radius
            or not (policy.get('exclude_auto', False) or policy.get('exclude_cross', False))
            or radius >= grid.max_lag
        )
        states = {}
        shared = _shared_units(cells) if collect else None
        # Reserve result/cache/catalog memory separately from streaming scratch.
        work_bytes = (
            self.memory_bytes
            - self.result_bytes * 4
            - len(cells) * grid.n_bins * 32
            - 1048576
            - (self.catalog.resident_bytes if self.catalog is not None else 0)
            - (store.index_memory_bytes if store is not None else 0)
            - len(expressions) * len(roots) * 64
            - len(cells) * 128
        )
        if work_bytes <= 0:
            raise ValueError('Correlogram outputs exceed the request memory budget.')
        source_budget = min(source.max_bytes, work_bytes // 4)
        per_cell = (work_bytes - source_budget) // (1 if shared else len(cells))
        # Bound feeds by aggregate admission rather than reserving 4096 rows in
        # every cell regardless of remaining memory. Fixed worst-case includes
        # intersection graph and a deduplicated ACG/filter.
        fixed = 5 * (grid.n_bins * 8 + 2048) + 128
        feed_rows = min(source.batch_size, 4096, max(1, (per_cell - fixed) // 1024))
        if shared:
            dense, memberships = shared
            direct, complex_memberships = {}, {}
            for unit, expression in memberships.items():
                # Preserve custom/virtual readers' mask semantics. Ordinary
                # original-leaf memberships can label a bounded batch together,
                # avoiding repeated JSON hashes and per-unit equality arrays.
                leaves = (
                    leaf_units(expression)
                    if getattr(source._mask, '__func__', None) is LiveSummaryEngine._mask
                    else None
                )
                if leaves is None:
                    complex_memberships[unit] = expression
                    continue
                for root in leaves:
                    if root in direct:
                        raise ValueError('Proven disjoint memberships overlap in source rows.')
                    direct[root] = dense[unit]
            if len(direct) < 8:
                # Tiny selections favor a few vector comparisons over search
                # indices and hit masks; keep that inexpensive original route.
                direct, complex_memberships = {}, memberships
            direct_roots = np.asarray(sorted(direct), dtype=np.int64)
            direct_labels = np.asarray([direct[root] for root in direct_roots], dtype=np.int64)
            dedup_units = {dense[a] for (a, b), (_, _, dedup) in cells.items() if dedup}
            shared_fixed = (
                len(cells) * ((grid.n_bins + grid.near_bins) * 8 + 128)
                + len(dense) ** 2 * 16
                + len(dedup_units) * (grid.n_bins * 8 + 2048)
            )
            feed_rows = min(source.batch_size, 4096, max(1, (per_cell - shared_fixed) // 1024))
            shared_state = CountState(
                grid,
                [(dense[a], dense[b]) for a, b in cells],
                memory_bytes=per_cell,
                batch_size=feed_rows,
                held_rows=self.held_rows,
                dedup_units=dedup_units,
                collect_evidence=True,
            )
        # Partition each cross into left-only/right-only/intersection categories.
        # This counts distinct shared-root events without duplicating a self row.
        for pair, (left, right, dedup) in () if shared else cells.items():
            auto = pair[0] == pair[1]
            graph = [(0, 0)] if auto else [(0, 1), (0, 2), (1, 2), (2, 2)]
            cell_policy = dict(policy)
            if collect:
                cell_policy.update(exclude_auto=False, exclude_cross=False)
            if not auto and not collect:
                cell_policy['exclude_auto'] = policy.get('exclude_cross', False)
            states[pair] = CountState(
                grid,
                graph,
                memory_bytes=per_cell,
                batch_size=feed_rows,
                held_rows=self.held_rows,
                dedup_units=(0,) if dedup else (),
                collect_evidence=collect,
                **cell_policy,
            )
        results, pending, finished = {}, dict.fromkeys(cells), set()
        expression_roots = {key: ancestors(expression) for key, expression in expressions.items()}
        cell_roots = {
            pair: (expression_roots[hash_json(left)], expression_roots[hash_json(right)])
            for pair, (left, right, _) in cells.items()
        }
        completed_count = 0

        def finish(selected_pairs):
            _check_cancel(cancel)
            values = {}
            signatures = (
                tuple(source.path_signatures.items()) if self.last_path == 'source' else ()
            )
            metadata = source.metadata_signature if self.last_path == 'source' else None
            for pair in selected_pairs:
                _, _, dedup = cells[pair]
                pending.pop(pair)
                state = shared_state if shared else states[pair]
                auto = pair[0] == pair[1]
                unit = dense[pair[0]] if shared else 0
                if dedup:
                    if shared:
                        dedup_units.discard(unit)
                    state.filtered(
                        unit, np.empty(0, dtype=np.int64), np.empty(0), cancel, final=True
                    )
                    if unit in state.unavailable:
                        values[pair] = {
                            'status': 'unavailable',
                            'message': state.unavailable[unit],
                        }
                        continue
                    value = state.autos[unit].pair(unit, unit).copy()
                    n = state.kept_counts.get(unit, 0)
                    product = CellEvidence(
                        value, zero_through=state.filters[unit].radius, populations=(n, n)
                    )
                else:
                    value = (
                        state.raw.pair(dense[pair[0]], dense[pair[1]]).copy()
                        if shared
                        else _compose(state.raw.pair, auto, grid.half_bins)
                    )
                    correction = None
                    if collect:
                        correction = (
                            state.raw.near_pair(dense[pair[0]], dense[pair[1]]).copy()
                            if shared
                            else _compose(state.raw.near_pair, auto, grid.near_center)
                        )
                    product = CellEvidence(
                        value,
                        correction,
                        radius=grid.near_radius if collect else None,
                        populations=(
                            (
                                state.populations.get(dense[pair[0]], 0),
                                state.populations.get(dense[pair[1]], 0),
                            )
                            if shared
                            else (state.populations.get(0, 0), state.populations.get(1, 0))
                        ),
                    )
                if collect:
                    if candidates is not None:
                        candidates[pair] = _EvidenceEntry(
                            product, self.last_path, signatures, metadata
                        )
                    value, _, reason = product.project(
                        grid,
                        bool(policy.get('exclude_auto' if auto else 'exclude_cross', False)),
                        radius,
                    )
                    if value is None:
                        raise ValueError(reason)
                value.flags.writeable = False
                values[pair] = {
                    'status': 'full',
                    'counts': value,
                    'populations': product.populations,
                    'firing_rate': product.rate(grid, self._valid_samples),
                }
            results.update(values)
            _check_cancel(cancel)
            if values and deliver:
                deliver(values)

        batches = None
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
                batches = timestamp_batches(store, source, roots, cancel, finished)
                self.last_path = 'timestamps'
            else:
                batches = source_batches(source, expressions, cancel, progress, amplitudes=True)
                self.last_path = 'source'
            if progress:
                origin = 'timestamp rows' if timestamp_ok else 'original source'
                progress(
                    f'computing full correlograms from {origin}; prepared counts unavailable',
                    0,
                    None,
                )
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
                    if shared:
                        state = shared_state
                        labels = np.full(stop - start, -1, dtype=np.int64)
                        if len(direct_roots):
                            root_labels = part['spike_clusters.npy']
                            indices = np.searchsorted(direct_roots, root_labels)
                            hit = indices < len(direct_roots)
                            hit[hit] &= direct_roots[indices[hit]] == root_labels[hit]
                            labels[hit] = direct_labels[indices[hit]]
                        for unit, expression in complex_memberships.items():
                            mask = source._mask(expression, part, memo)
                            if np.any(labels[mask] >= 0):
                                raise ValueError(
                                    'Proven disjoint memberships overlap in source rows.'
                                )
                            labels[mask] = dense[unit]
                        selected = labels >= 0
                        t, selected_labels = part['spike_times.npy'][selected], labels[selected]
                        for label, count in enumerate(
                            np.bincount(selected_labels, minlength=len(dense))
                        ):
                            state.populations[label] = state.populations.get(label, 0) + int(count)
                        state.check(len(t) * 2)
                        state.raw.feed(t, selected_labels, cancel)
                        for unit in dedup_units:
                            mask = labels == unit
                            amplitudes = part.get('amplitudes.npy')
                            state.filtered(
                                unit,
                                part['spike_times.npy'][mask],
                                amplitudes[mask] if amplitudes is not None else None,
                                cancel,
                            )
                        state.check()
                        continue
                    for pair in pending:
                        left, right, dedup = cells[pair]
                        state = states[pair]
                        lm = source._mask(left, part, memo)
                        rm = source._mask(right, part, memo)
                        state.populations[0] = state.populations.get(0, 0) + int(
                            np.count_nonzero(lm)
                        )
                        state.populations[1] = state.populations.get(1, 0) + int(
                            np.count_nonzero(rm)
                        )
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
                if timestamp_ok and len(finished) != completed_count:
                    completed_count = len(finished)
                    finish(
                        [
                            pair
                            for pair in pending
                            if all(ancestors <= finished for ancestors in cell_roots[pair])
                        ]
                    )
                if progress and timestamp_ok:
                    progress('full correlogram timestamp rows', len(ticks), None)
            # Exhausting _chronological exhausts every per-unit hash iterator.
            if self.last_path == 'source':
                source._unchanged()
            finish(list(pending))
            _check_cancel(cancel)
            return results
        finally:
            try:
                close = getattr(batches, 'close', None)
                if close is not None:
                    close()
            finally:
                source.max_bytes = original_max_bytes


def _compose(pair, auto, center):
    """Compose overlapping memberships, including both central cross orientations."""
    if auto:
        return pair(0, 0).copy()
    value = pair(0, 1).copy()
    for a, b in ((0, 2), (2, 1)):
        checked_add(value, pair(a, b))
    intersection = pair(2, 2).copy()
    central = int(intersection[center])
    if central > np.iinfo(np.int64).max // 2:
        raise OverflowError('Central cross counts exceed int64.')
    intersection[center] = central * 2
    checked_add(value, intersection)
    return value
