"""Compile captured memberships once per child, then label bounded source batches.

Map ordinary source units and merges directly. Group the remaining rows by
source unit and evaluate only their split predicates or inherited token sets.
"""

import numpy as np

from .curation import evaluate_predicate
from .parent_history import TOKENS

CLUSTERS = 'spike_clusters.npy'
TIMES = 'spike_times.npy'
DENSE_LIMIT = 1 << 16
_COMPLEX = -2
_ROWS = np.empty(0, dtype=np.intp)
_MASK = np.empty(0, dtype=bool)


def _column(batch, name, n=None):
    try:
        column = np.asarray(batch[name])
    except KeyError:
        raise KeyError(f'batch is missing required attribute {name!r}') from None
    if column.ndim < 1 or (n is not None and len(column) != n):
        raise ValueError(f'attribute {name!r} is not aligned with {CLUSTERS!r}')
    return column


class CuratedLabels:
    """Map batch rows to dense unit labels ``0..n-1`` (expression order), ``-1`` if none."""

    def __init__(self, expressions):
        self._compile(expressions)

    def _intern(self, key):
        nid = self._ids.get(key)
        if nid is None:
            nid = self._ids[key] = len(self._nodes)
            self._nodes.append(key)
        return nid

    def _compile_expr(self, expr, seen):
        if not isinstance(expr, dict):
            raise TypeError(f'curated expression must be a dict, not {type(expr).__name__}')
        if id(expr) in seen:
            return seen[id(expr)]
        kind = expr.get('kind')
        if kind == 'source':
            nid = self._intern(('source', int(expr['unit'])))
        elif kind == 'union':
            parts = expr.get('parts')
            if not isinstance(parts, (list, tuple)) or not parts:
                raise ValueError("union expression needs a non-empty 'parts' list")
            ids = tuple(dict.fromkeys(self._compile_expr(p, seen) for p in parts))
            nid = ids[0] if len(ids) == 1 else self._intern(('union', ids))
        elif kind == 'split':
            predicate, selected = expr.get('predicate'), expr.get('selected')
            if not isinstance(predicate, dict) or not isinstance(predicate.get('attribute'), str):
                raise ValueError("split expression needs a predicate with an 'attribute'")
            if not isinstance(selected, (bool, np.bool_)):
                raise ValueError("split expression needs a boolean 'selected'")
            parent = self._compile_expr(expr.get('parent'), seen)
            test = self._intern(('test', parent, tuple(sorted(predicate.items()))))
            self._predicates.setdefault(test, predicate)
            nid = self._intern(('split', test, bool(selected)))
        elif kind == 'inherited':
            tokens = expr.get('tokens')
            if not isinstance(tokens, (list, tuple)) or not tokens:
                raise ValueError("inherited expression needs an integer 'tokens' list")
            tokens = tuple(sorted({int(t) for t in tokens}))
            nid = self._intern(('inherited', int(expr['unit']), tokens))
            self._tokens.setdefault(nid, np.array(tokens, dtype=np.int64))
        else:
            raise ValueError(f'unknown curated expression kind: {kind!r}')
        seen[id(expr)] = nid
        return nid

    def _compile(self, expressions):
        self._nodes, self._ids, self._predicates, self._tokens = [], {}, {}, {}
        seen = {}
        self._roots = [self._compile_expr(e, seen) for e in expressions]
        self._children = []
        for key in self._nodes:
            if key[0] == 'union':
                self._children.append(key[1])
            elif key[0] == 'test':
                self._children.append((key[1],))
            elif key[0] == 'split':
                self._children.append((key[1], self._nodes[key[1]][1]))
            else:
                self._children.append(())
        # Clusters touched by each unit, and those it fully owns (no split/token filter).
        touched, pure, self._members = {}, {}, []
        for label, root in enumerate(self._roots):
            members, stack, visited = set(), [(root, True)], set()
            while stack:
                item = stack.pop()
                if item in visited:
                    continue
                visited.add(item)
                nid, is_pure = item
                members.add(nid)
                key = self._nodes[nid]
                if key[0] in ('source', 'inherited'):
                    touched.setdefault(key[1], set()).add(label)
                    if is_pure and key[0] == 'source':
                        pure.setdefault(key[1], set()).add(label)
                elif key[0] == 'union':
                    stack.extend((child, is_pure) for child in key[1])
                else:
                    members.add(key[1])
                    stack.append((self._nodes[key[1]][1], False))
            self._members.append(members)
        self._touched = touched
        codes = {
            u: next(iter(labels)) if len(labels) == 1 and u in pure else _COMPLEX
            for u, labels in touched.items()
        }
        ids = np.fromiter(codes, dtype=np.int64, count=len(codes))
        values = np.fromiter(codes.values(), dtype=np.int64, count=len(codes))
        dense = (ids >= 0) & (ids < DENSE_LIMIT)
        size = int(ids[dense].max()) + 1 if dense.any() else 0
        self._lut = np.full(size, -1, dtype=np.int64)
        self._lut[ids[dense]] = values[dense]
        order = np.argsort(ids[~dense])
        self._sparse_ids, self._sparse_values = ids[~dense][order], values[~dense][order]
        self._has_complex = _COMPLEX in codes.values()

    def _lookup(self, clusters):
        lut, keys = self._lut, self._sparse_ids
        labels = np.full(clusters.size, -1, dtype=np.int64)
        if not clusters.size or not (lut.size or keys.size):
            return labels
        lo, hi = clusters.min(), clusters.max()
        if lut.size:
            if lo >= 0 and hi < lut.size:
                return lut[clusters.astype(np.intp, copy=False)]
            inside = np.flatnonzero((clusters >= 0) & (clusters < lut.size))
            labels[inside] = lut[clusters[inside]]
        if keys.size and hi >= keys[0] and lo <= keys[-1]:
            rows = np.flatnonzero((clusters >= keys[0]) & (clusters <= keys[-1]))
            values = clusters[rows].astype(np.int64)
            pos = np.searchsorted(keys, values)
            hit = keys[pos] == values
            labels[rows[hit]] = self._sparse_values[pos[hit]]
        return labels

    def _test(self, nid, rows, batch, idx, n):
        if not rows.size:
            return _MASK, _MASK
        predicate = self._predicates[nid]
        values = _column(batch, predicate['attribute'], n)[idx[rows]]
        hits = evaluate_predicate(values, predicate)
        return hits, ~hits

    def _evaluate(self, nid, results, runs, batch, idx, n):
        key = self._nodes[nid]
        if key[0] == 'source':
            return runs.get(key[1], _ROWS)
        if key[0] == 'inherited':
            rows = runs.get(key[1], _ROWS)
            if rows.size:
                tokens = _column(batch, TOKENS, n)
                rows = rows[np.isin(tokens[idx[rows]], self._tokens[nid])]
            return rows
        if key[0] == 'union':
            parts = [results[c] for c in key[1] if results[c].size]
            if len(parts) < 2:
                return parts[0] if parts else _ROWS
            return np.unique(np.concatenate(parts))
        if key[0] == 'split':
            selected, rejected = results[key[1]]
            return results[self._nodes[key[1]][1]][selected if key[2] else rejected]
        return self._test(nid, results[key[1]], batch, idx, n)

    @staticmethod
    def _assign(labels, rows, label):
        if not rows.size:
            return
        previous = labels[rows]
        clash = previous >= 0
        if clash.any():
            raise ValueError(
                f'spike rows are selected by distinct curated units '
                f'{int(previous[clash][0])} and {label}'
            )
        labels[rows] = label

    def __call__(self, batch):
        """Return int64 labels aligned with the batch rows (``-1`` = unselected)."""
        clusters = _column(batch, CLUSTERS)
        if clusters.ndim != 1 or clusters.dtype.kind not in 'iu':
            raise ValueError(f'{CLUSTERS!r} must be a 1D integer array')
        n = clusters.size
        _column(batch, TIMES, n)
        labels = self._lookup(clusters)
        idx = np.flatnonzero(labels == _COMPLEX) if self._has_complex else _ROWS
        if not idx.size:
            return labels
        labels[idx] = -1
        # Group complex rows by cluster: each run holds ascending positions into idx.
        sub = clusters[idx]
        order = np.argsort(sub, kind='stable')
        sub = sub[order]
        cuts = np.flatnonzero(sub[1:] != sub[:-1]) + 1
        bounds = zip(np.r_[0, cuts].tolist(), np.r_[cuts, sub.size].tolist())
        runs = {int(sub[a]): order[a:b] for a, b in bounds}
        units = sorted(set().union(*(self._touched[u] for u in runs)))
        nodes = sorted(set().union(*(self._members[label] for label in units)))
        pending, owners = dict.fromkeys(nodes, 0), {}
        for nid in nodes:
            for child in self._children[nid]:
                pending[child] += 1
        for label in units:
            owners.setdefault(self._roots[label], []).append(label)
        # Evaluate shared nodes once, children first, freeing results when consumed.
        results = {}
        for nid in nodes:
            results[nid] = self._evaluate(nid, results, runs, batch, idx, n)
            for label in owners.get(nid, ()):
                self._assign(labels, idx[results[nid]], label)
            for child in self._children[nid]:
                pending[child] -= 1
                if not pending[child]:
                    del results[child]
            if not pending[nid]:
                del results[nid]
        return labels
