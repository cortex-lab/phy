"""One optional pass over the full correlograms of units created by curation.

Qt-free: the GUI captures an immutable plan (memberships at the current state,
saved or not, and each unit's correlogram partners), then workers resolve it
using the same cache keys as the online path. Products land in the
round's persistent correlogram cache, so later selections and later sessions
reuse them while each unit's membership is unchanged. Online computation of
units created afterwards is unaffected.
"""

import time
from concurrent.futures import CancelledError
from dataclasses import dataclass, field
from pathlib import Path
from threading import Event, Lock, Thread

from .correlogram_engine import CorrelogramEngine
from .correlograms import CorrelogramGrid
from .live_summaries import LiveSummaryEngine, _check_cancel

# The defaults of ``phy build-correlogram-summaries`` (--neighbors, --max-pairs).
NEIGHBORS = 50
MAX_PAIRS = 100000
# Policy-independent evidence serves every exclusion setting of the view.
POLICY = {'exclude_auto': False, 'exclude_cross': False, 'exclusion_ms': 0.3}
# Generous on-disk bytes per product beside its count vectors (header, digest).
ENTRY_OVERHEAD = 2048
# Below one source batch, avoid process startup for small interactive jobs.
_SWEEP_ROWS = 100000
_RESULT_BYTES = 8 * 1024**2


def created_units(session):
    """Active units created by this round's merges, splits and restores."""
    original = set(session.unit_ids)
    restored = {
        u
        for event in session.events
        if event['operation'] == 'restore_parents'
        for u in event['children']
    }
    return sorted(
        int(u) for u in session.membership_snapshot() if u not in original or u in restored
    )


def proposition_partners(catalog, live, anchors, max_pairs, cancel):
    """Co-members of every pending proposition, restricted to live units."""
    partners = {}
    if catalog is None:
        return partners
    edges = 0
    anchors = set(anchors)
    for entry in catalog.pending_entries():
        _check_cancel(cancel)
        members = [int(u) for u in entry.proposition.unit_ids if int(u) in live]
        for unit in anchors.intersection(members):
            row = partners.setdefault(unit, set())
            before = len(row)
            row.update(m for m in members if m != unit)
            edges += len(row) - before
            if edges > 2 * max_pairs:
                raise ValueError(f'Pending propositions exceed {max_pairs:,} pairs.')
    return partners


@dataclass(frozen=True)
class PrecomputePlan:
    """Immutable request: anchors, their memberships and claimed unordered pairs."""

    anchors: tuple
    expressions: dict
    stars: dict  # anchor -> pairs first claimed by this anchor (ACG first)

    @property
    def pairs(self):
        return tuple(pair for anchor in self.anchors for pair in self.stars[anchor])


def plan_precompute(
    session,
    ranking,
    catalog=None,
    *,
    anchors=None,
    neighbors=NEIGHBORS,
    max_pairs=MAX_PAIRS,
    cancel=None,
    progress=None,
):
    """Each created unit's ACG and CCGs with its partners, each pair once.

    ``ranking(unit)`` yields unit IDs, most similar first (as the similarity
    view and the prefetch planner rank them). Partners are the first
    ``neighbors`` live units of that ranking and the members of the unit's
    pending propositions. Refuses rather than dropping pairs over ``max_pairs``.
    """
    current = session.membership_snapshot()
    anchors = created_units(session) if anchors is None else [u for u in anchors if u in current]
    propositions = proposition_partners(catalog, current, anchors, max_pairs, cancel)
    claimed, stars = set(), {}
    for index, unit in enumerate(anchors):
        _check_cancel(cancel)
        partners, count = [], 0
        for other in ranking(unit):
            if count >= neighbors:
                break
            other = int(other)
            if other == unit or other not in current or other in partners:
                continue
            partners.append(other)
            count += 1
        partners.extend(sorted(propositions.get(unit, set()) - set(partners)))
        star = []
        for other in [unit, *partners]:
            pair = (min(unit, other), max(unit, other))
            if pair not in claimed:
                claimed.add(pair)
                star.append(pair)
        stars[unit] = tuple(star)
        if len(claimed) > max_pairs:
            raise ValueError(
                f'Precomputing these correlograms needs more than {max_pairs:,} pairs; '
                'reduce the number of partners.'
            )
        if progress:
            progress(index + 1, len(anchors))
    units = {u for pairs in stars.values() for pair in pairs for u in pair}
    return PrecomputePlan(tuple(anchors), {u: current[u] for u in sorted(units)}, stars)


@dataclass
class PrecomputeStatus:
    """Thread-safe progress shared between the worker pool and the dialog."""

    units_total: int = 0
    units_done: int = 0
    units_ready: int = 0
    pairs_total: int = 0
    pairs_reused: int = 0
    pairs_computed: int = 0
    fraction: float = 0.0
    started: float | None = None
    stage: str = 'Planning'
    unavailable: dict = field(default_factory=dict)
    lock: Lock = field(default_factory=Lock, repr=False)

    def snapshot(self):
        with self.lock:
            eta = None
            if self.started is not None and 0.01 < self.fraction < 1:
                elapsed = time.monotonic() - self.started
                if elapsed > 2:
                    eta = elapsed * (1 - self.fraction) / self.fraction
            return {
                'units_total': self.units_total,
                'units_done': self.units_done,
                'units_ready': self.units_ready,
                'pairs_total': self.pairs_total,
                'pairs_reused': self.pairs_reused,
                'pairs_computed': self.pairs_computed,
                'fraction': self.fraction,
                'eta': eta,
                'stage': self.stage,
                'unavailable': dict(self.unavailable),
            }


def _chunk_bytes(pairs, units, grid):
    """Conservative engine working set: outputs, histograms, graph and lookups."""
    return pairs * (grid.n_bins * 64 + grid.near_bins * 24 + 1024) + units**2 * 48 + 8 * 2**20


def _over_budget(message):
    """Memory admission refusals, which a smaller chunk can satisfy."""
    return 'budget' in message


def _chunks(plan, pending, grid, budget):
    """Greedy anchor-ordered chunks within ``budget``; a star may be split alone."""
    chunks, current, units = [], [], set()
    for anchor in plan.anchors:
        for pair in plan.stars[anchor]:
            if pair not in pending:
                continue
            grown = len(units) + sum(u not in units for u in set(pair))
            if current and _chunk_bytes(len(current) + 1, grown, grid) > budget:
                chunks.append(current)
                current, units = [], set()
            current.append(pair)
            units.update(pair)
    if current:
        chunks.append(current)
    return chunks


def _even(chunks, count):
    """Split the largest chunks until there are ``count`` (pairs stay in order)."""
    chunks = list(chunks)
    while len(chunks) < count:
        largest = max(range(len(chunks)), key=lambda i: len(chunks[i]))
        if len(chunks[largest]) < 2:
            break
        chunk = chunks.pop(largest)
        middle = len(chunk) // 2
        chunks[largest:largest] = [chunk[:middle], chunk[middle:]]
    return chunks


def run_precompute(
    package,
    plan,
    cache,
    *,
    bin_size,
    window_size,
    source_dir=None,
    workers=1,
    memory_bytes=512 * 1024**2,
    temp_bytes=8 * 1024**3,
    cancel=None,
    status=None,
    lease=None,
    policy=None,
):
    """Resolve the plan into ``cache``; returns the final status snapshot.

    Pairs already in the persistent cache or composable from prepared
    histograms are never recomputed. Large plans count all missing pairs in
    one source sweep in bounded worker processes. Small recordings and packages
    with only indexed timestamps retain the online fallback. Cancellation
    preserves complete cache entries, never partial time ranges.
    """
    from phy.gui.tasks import heavy_io

    from .correlogram_sweep import available as sweep_available
    from .correlogram_sweep import sweep
    from .parent_history import TOKENS
    from .summary_store import SummaryStore, summary_store_reference

    policy = {**POLICY, **(policy or {})}
    status = status or PrecomputeStatus()
    cancel = cancel or (lambda: False)
    package = Path(package)
    with status.lock:
        status.units_total = len(plan.anchors)
        status.pairs_total = len(plan.pairs)
        status.stage = 'Waiting for recording access'
    workers = max(1, int(workers))
    if memory_bytes < 64 * 1024**2:
        raise ValueError('Precomputing full correlograms requires at least 64 MiB.')
    lease = lease or (lambda: heavy_io(lambda: _check_cancel(cancel)))
    # One foreground recording lease for the whole job: background prefetch
    # yields to it, and the online lanes wait instead of competing for I/O.
    with (
        lease(),
        LiveSummaryEngine(
            package, source_dir=source_dir, batch_size=100000, max_bytes=memory_bytes // 4
        ) as source,
    ):
        grid = CorrelogramGrid(source.manifest['sample_rate'], bin_size, window_size)
        engine = _engine(source, cache, memory_bytes, 1024)
        pending = _missing(engine, plan, grid, memory_bytes, cancel, status, policy)
        entry_bytes = (grid.n_bins + grid.near_bins) * 8 + ENTRY_OVERHEAD
        cache.reserve(len(pending) * entry_bytes)
        remaining = {anchor: set() for anchor in plan.anchors}
        for pair in pending:
            for unit in pair:
                if unit in remaining:
                    remaining[unit].add(pair)
        with status.lock:
            status.units_done = status.units_ready = sum(not pairs for pairs in remaining.values())
            status.fraction = 0.0 if pending else 1.0
            status.started = time.monotonic()
            status.stage = 'Computing'
        if (
            pending
            and source.manifest['num_spikes'] >= _SWEEP_ROWS
            and sweep_available(source, plan, pending)
        ):
            sweep(
                engine,
                plan,
                pending,
                grid,
                policy,
                workers,
                memory_bytes,
                temp_bytes,
                cancel,
                status,
                remaining,
            )
        elif pending:
            # A summary attachment can lack timestamps or an attribute needed
            # by a split. Never multiply a whole-recording fallback across lanes.
            indexed = False
            if summary_store_reference(package, allow_invalid=True) is not None:
                try:
                    with SummaryStore(source) as store:
                        available = {'amplitudes.npy'}
                        if store.parent_tokens:
                            available.add(TOKENS)
                        indexed = store.timestamps and all(
                            source._required(expr) <= available
                            for expr in plan.expressions.values()
                        )
                except (OSError, ValueError, KeyError, TypeError):
                    indexed = False
            parallel = (
                min(workers, max(1, len(pending)), memory_bytes // (64 * 1024**2))
                if indexed
                else 1
            )
            budget = (memory_bytes // parallel) // 3
            chunks = _chunks(plan, pending, grid, budget)
            if indexed:
                chunks = _even(chunks, parallel)
            if chunks:
                _execute(
                    package,
                    source,
                    plan,
                    grid,
                    cache,
                    chunks,
                    remaining,
                    len(pending),
                    parallel,
                    memory_bytes // parallel,
                    source_dir,
                    cancel,
                    status,
                    policy,
                )
    with status.lock:
        status.fraction = 1.0
        status.stage = 'Done'
    return status.snapshot()


def _engine(source, cache, memory_bytes, max_cells):
    engine = CorrelogramEngine(
        source, memory_bytes=memory_bytes, result_bytes=_RESULT_BYTES, max_cells=max_cells
    )
    engine.persistent_cache = cache
    engine.require_persistence = True
    return engine


def _missing(engine, plan, grid, memory_bytes, cancel, status, policy):
    """Pairs neither already persisted nor composable from prepared histograms."""
    # Use the online lookup for all hits, including policy-specific counts.
    # This validates and protects the products before reserving disk space.
    with status.lock:
        status.stage = 'Checking existing correlograms'
    size = max(1, min(1024, (memory_bytes // 2) // (grid.n_bins * 32)))
    pairs, pending = plan.pairs, set()
    for start in range(0, len(pairs), size):
        _check_cancel(cancel)
        chunk = pairs[start : start + size]
        units = {u for pair in chunk for u in pair}
        ready = engine.resolve(
            {u: plan.expressions[u] for u in units},
            grid,
            dedup=False,
            cancel=cancel,
            prepared_only=True,
            allow_incompatible=True,
            pairs=chunk,
            **policy,
        )
        pending.update(p for p in chunk if ready.get(p, {}).get('status') != 'full')
    reused = len(pairs) - len(pending)
    with status.lock:
        status.pairs_reused = reused
    return set(pending)


def _execute(
    package,
    source,
    plan,
    grid,
    cache,
    chunks,
    remaining,
    total,
    parallel,
    memory_bytes,
    source_dir,
    cancel,
    status,
    policy,
):
    queue, lock = list(reversed(chunks)), Lock()
    failure, stop = [], Event()
    incomplete = set()
    progress = {}  # worker -> (chunk pairs, fraction of its current sweep)
    finished = [0]

    def cancelled():
        return stop.is_set() or cancel()

    def publish():
        with status.lock:
            running = sum(n * f for n, f in progress.values())
            status.fraction = min(1.0, (finished[0] + running) / total) if total else 1.0

    def complete(chunk, results):
        with lock:
            finished[0] += len(chunk)
            done = 0
            with status.lock:
                for pair in chunk:
                    result = results.get(pair)
                    if not result or result.get('status') != 'full':
                        incomplete.update(pair)
                        result = result or {}
                        status.unavailable[pair] = result.get('message', 'unavailable')
                    for unit in set(pair):
                        if unit in remaining:
                            remaining[unit].remove(pair)
                            done += not remaining[unit]
                            if not remaining[unit] and unit not in incomplete:
                                status.units_ready += 1
                status.units_done += done
                status.pairs_computed += sum(
                    1 for p in chunk if results.get(p, {}).get('status') == 'full'
                )
        publish()

    def track(index, value):
        with status.lock:
            if value is None:
                progress.pop(index, None)
            else:
                progress[index] = value

    def run(index):
        engine = reader = None
        try:
            # Each extra worker owns its reader (file handles are not shared).
            reader = (
                source
                if index == 0
                else LiveSummaryEngine(
                    package, source_dir=source_dir, batch_size=100000, max_bytes=memory_bytes // 4
                )
            )
            while not cancelled():
                with lock:
                    if not queue:
                        return
                    chunk = queue.pop()
                if engine is None:
                    engine = _engine(reader, cache, memory_bytes, max(1024, len(chunk)))
                engine.max_cells = max(engine.max_cells, len(chunk))
                size = len(chunk)
                track(index, (size, 0.0))

                def report(stage, done, total, index=index, size=size):
                    if (
                        stage
                        in ('full correlogram source rows', 'full correlogram timestamp rows')
                        and total
                    ):
                        track(index, (size, min(1.0, done / total)))
                        publish()

                units = {u for pair in chunk for u in pair}
                try:
                    results = engine.resolve(
                        {u: plan.expressions[u] for u in units},
                        grid,
                        dedup=False,
                        cancel=cancelled,
                        progress=report,
                        allow_incompatible=True,
                        pairs=chunk,
                        **policy,
                    )
                except ValueError as error:
                    if not _over_budget(str(error)):
                        raise  # Integrity failures stop the job.
                    results = {p: {'status': 'unavailable', 'message': str(error)} for p in chunk}
                track(index, None)
                retry = [
                    p
                    for p in chunk
                    if results.get(p, {}).get('status') != 'full'
                    and _over_budget(results.get(p, {}).get('message', ''))
                ]
                if retry and len(chunk) > 1:
                    # Smaller memberships fit the admission. Published pairs of
                    # this chunk are found in the cache, never recomputed.
                    complete([p for p in chunk if p not in retry], results)
                    with lock:
                        middle = len(retry) // 2
                        queue.extend([retry[middle:], retry[:middle]] if middle else [retry])
                    continue
                complete(chunk, results)
        except CancelledError:
            stop.set()
        except BaseException as error:  # Surface integrity failures to the caller.
            failure.append(error)
            stop.set()
        finally:
            track(index, None)
            if reader is not None and reader is not source:
                reader.close()

    threads = [Thread(target=run, args=(index,), daemon=True) for index in range(parallel)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    if failure:
        raise failure[0]
    _check_cancel(cancel)
