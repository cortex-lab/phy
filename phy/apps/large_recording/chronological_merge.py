"""Bounded array merge of authenticated per-root timestamp chunks.

The caller admits one chunk of at most ``batch_size`` rows per stream at 512
bytes/row, separately from decoder and index state. The existing ``_unit_batches``
schema has at most five scalar columns (40 bytes/row). Simultaneous working data
comprises retained input columns, concatenated prefixes, root indices, a sort
permutation and sort workspace, and one gathered output batch. These fit within
that allowance without allocating anything proportional to total recording rows.
"""

from contextlib import ExitStack

import numpy as np

from .preparation_resources import check_cancel


def merge_chunks(streams, batch_size, cancel=None):
    """Merge ordered root chunks without a Python operation for every row.

    Roots retain their input indices as the final ordering key. With global row
    coordinates the order is ``(tick, global_order, root_index)``; legacy streams
    use ``(tick, root_index)``. Equal keys within a root preserve source order.

    A root iterator is advanced only after every output containing its current
    rows has been consumed. Natural EOF can therefore authenticate completion
    without announcing a root whose final rows are still pending in this merge.
    All iterators are closed on success, failure, cancellation or abandonment.
    """
    batch_size = int(batch_size)
    if batch_size <= 0:
        raise ValueError('Chronological merge batch size must be positive.')
    with ExitStack() as cleanup:
        readers = []
        for stream in streams:
            reader = iter(stream)
            readers.append(reader)
            close = getattr(reader, 'close', None)
            if callable(close):
                cleanup.callback(close)
        active, positions = {}, {}
        columns = None

        def refill(root):
            nonlocal columns
            while True:
                check_cancel(cancel)
                chunk = next(readers[root], None)
                if chunk is None:
                    active.pop(root, None)
                    positions.pop(root, None)
                    return
                if 'spike_times.npy' not in chunk:
                    raise ValueError('Chronological chunks require timestamps.')
                if columns is None:
                    columns = tuple(chunk)
                if set(chunk) != set(columns):
                    raise ValueError('Chronological chunk columns changed.')
                ticks = chunk['spike_times.npy']
                if not isinstance(ticks, np.ndarray) or ticks.ndim != 1:
                    raise ValueError('Chronological timestamps must be scalar arrays.')
                count = len(ticks)
                if count > batch_size:
                    raise ValueError('Chronological input chunk exceeds admitted row budget.')
                if any(
                    not isinstance(values, np.ndarray) or values.shape != (count,)
                    for values in chunk.values()
                ):
                    raise ValueError('Chronological chunk columns must align with timestamps.')
                if count:
                    active[root], positions[root] = chunk, 0
                    return

        for root in range(len(readers)):
            refill(root)
        ordered = columns is not None and 'global_order' in columns

        def last_key(root):
            chunk = active[root]
            tick = int(chunk['spike_times.npy'][-1])
            if ordered:
                return tick, int(chunk['global_order'][-1]), root
            return tick, root

        while active:
            check_cancel(cancel)
            watermark = min(last_key(root) for root in active)
            pieces, owners, exhausted = [], [], []
            for root, chunk in active.items():
                start = positions[root]
                ticks = chunk['spike_times.npy'][start:]
                first = int(np.searchsorted(ticks, watermark[0], side='left'))
                last = int(np.searchsorted(ticks, watermark[0], side='right'))
                if ordered:
                    order = chunk['global_order'][start + first : start + last]
                    side = 'right' if root <= watermark[2] else 'left'
                    count = first + int(np.searchsorted(order, watermark[1], side=side))
                else:
                    count = last if root <= watermark[1] else first
                if count:
                    stop = start + count
                    pieces.append({name: chunk[name][start:stop] for name in columns})
                    owners.append((root, count))
                    positions[root] = stop
                    if stop == len(chunk['spike_times.npy']):
                        exhausted.append(root)
            # The root supplying the watermark always contributes its last row.
            # At least one chunk is exhausted, so each iteration makes progress.
            keys, root_indices = None, None
            if len(pieces) == 1:
                merged, permutation = pieces[0], None
            else:
                merged = {
                    name: np.concatenate([piece[name] for piece in pieces]) for name in columns
                }
                root_indices = np.repeat(
                    np.array([root for root, _ in owners], dtype=np.int64),
                    [count for _, count in owners],
                )
                keys = (root_indices, merged['spike_times.npy'])
                if ordered:
                    keys = (root_indices, merged['global_order'], merged['spike_times.npy'])
                permutation = np.lexsort(keys)
            check_cancel(cancel)
            count = len(merged['spike_times.npy'])
            for start in range(0, count, batch_size):
                check_cancel(cancel)
                rows = (
                    slice(start, start + batch_size)
                    if permutation is None
                    else permutation[start : start + batch_size]
                )
                yield {name: values[rows] for name, values in merged.items()}
            del merged, pieces, permutation, rows, keys, root_indices
            # Refill only after ALL sorted prefixes have passed through the caller.
            # Pulling the next chunk may perform the iterator's EOF checksum check.
            for root in exhausted:
                refill(root)
