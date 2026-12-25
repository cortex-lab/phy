"""Private child-process counter for curated correlogram preparation."""

import hashlib

import numpy as np

from .correlograms import CorrelogramGrid, PairAccumulator, _RawNearAccumulator
from .curated_labels import CuratedLabels
from .history_frames import HistoryReader
from .parent_history import TOKENS
from .preparation_worker import PinnedArrays

__all__ = ['count']

_TIMES = 'spike_times.npy'
_BLOCK = 1 << 20


def _ticks(values, n_rows, previous, num_samples):
    values = np.asarray(values)
    if values.shape != (n_rows,) or not np.issubdtype(values.dtype, np.integer):
        raise ValueError('spike times must be an integer vector matching the rows')
    if n_rows:
        if values[0] < previous or np.any(values[1:] < values[:-1]):
            raise ValueError('spike times are not chronological')
        if values[0] < 0 or values[-1] >= num_samples:
            raise ValueError('spike times are outside [0, num_samples)')
    return values.astype(np.int64, copy=False)


def _labels(labeler, batch, n_rows, n_clusters):
    labels = np.asarray(labeler(batch))
    if labels.dtype != np.int64 or labels.shape != (n_rows,):
        raise ValueError('labels must be an int64 vector matching the rows')
    if n_rows and (labels.min() < -1 or labels.max() >= n_clusters):
        raise ValueError('labels are outside [-1, n_clusters)')
    return labels


def _read(arrays, names, reader, start, stop):
    batch = {name: arrays.read(name, start, stop) for name in names}
    if reader is not None:
        batch[TOKENS] = np.asarray(reader[start:stop])
    return batch


def _scalar(arrays, row):
    return int(arrays.read(_TIMES, row, row + 1)[0])


def _seed_start(arrays, start, bound, tail_rows):
    floor = max(0, start - tail_rows)
    lo, hi = floor, start
    while lo < hi:
        mid = (lo + hi) // 2
        if _scalar(arrays, mid) < bound:
            lo = mid + 1
        else:
            hi = mid
    if lo == floor > 0 and _scalar(arrays, floor - 1) >= bound:
        raise ValueError('seed context exceeds tail_rows')
    return lo


def _write(path, outputs):
    digest = hashlib.sha256()
    with open(path, 'xb') as f:
        for array in outputs:
            array = np.asarray(array)
            if not array.flags.c_contiguous:
                raise ValueError('output arrays must be C-contiguous')
            data = array.reshape(-1).view(np.uint8)
            for i in range(0, data.size, _BLOCK):
                block = data[i : i + _BLOCK]
                f.write(block)
                digest.update(block)
    return digest.hexdigest()


def count(config, emit):
    """Count curated pairs over one owned spike row range and write raw results."""
    start, stop = int(config['start']), int(config['stop'])
    batch_size, tail_rows = int(config['batch_size']), int(config['tail_rows'])
    num_samples = int(config['num_samples'])
    if not 0 <= start < stop or batch_size <= 0 or tail_rows < 0:
        raise ValueError('invalid row range or bounds')
    collect = bool(config['collect'])
    grid = CorrelogramGrid(**config['grid'])
    n_clusters = len(config['expressions'])
    labeler = CuratedLabels(config['expressions'])
    cls = _RawNearAccumulator if collect else PairAccumulator
    accumulator = cls(
        grid,
        config['pairs'],
        batch_size=batch_size,
        max_tail=tail_rows,
        max_bytes=config['memory_bytes'],
        **({} if collect else config['policy']),
    )
    names = tuple(config['descriptors'])
    arrays = PinnedArrays(config['descriptors'])
    reader = None
    try:
        if config.get('history') is not None:
            reader = HistoryReader(**config['history'])
        arrays.check()

        first = _scalar(arrays, start)
        previous = _scalar(arrays, start - 1) if start else 0
        if previous > first:
            raise ValueError('previous spike row is after the first owned row')
        seed = _seed_start(arrays, start, first - grid.max_lag, tail_rows)
        batch = _read(arrays, names, reader, seed, start)
        ticks = _ticks(batch[_TIMES], start - seed, 0, num_samples)
        labels = _labels(labeler, batch, start - seed, n_clusters)
        keep = labels >= 0
        accumulator.seed_context(ticks[keep], labels[keep])

        populations = np.zeros(n_clusters, dtype=np.int64)
        for i in range(start, stop, batch_size):
            j = min(i + batch_size, stop)
            batch = _read(arrays, names, reader, i, j)
            ticks = _ticks(batch[_TIMES], j - i, previous, num_samples)
            labels = _labels(labeler, batch, j - i, n_clusters)
            previous = int(ticks[-1])
            keep = labels >= 0
            populations += np.bincount(labels[keep], minlength=n_clusters)
            accumulator.feed(ticks[keep], labels[keep])
            emit(('progress', j - start))

        arrays.check()
        outputs = [populations, accumulator.counts]
        if collect:
            outputs.append(accumulator.near_counts)
        digest = _write(config['output'], outputs)
        arrays.check()
    finally:
        if reader is not None:
            reader.close()
        arrays.close()
    emit(('done', stop - start, digest))
