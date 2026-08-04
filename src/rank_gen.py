"""
Vectorized batch generation of digit-multisets by rank, using the
combinatorial number system. Given a batch of ranks (positions in the
lexicographic ordering of non-decreasing digit sequences of length d over
{0..9}), unranks ALL of them simultaneously via array ops -- no per-item
Python-level loop, so this is suitable for both numpy (CPU) and torch (GPU)
backends with the same logic.

At each of the d sequence positions, every batch item independently picks
its digit for that position via a vectorized searchsorted against a small
(11-entry) cumulative-count table that only depends on the position (not on
the individual batch item), so the table is computed once per position and
shared across the whole batch.
"""
from math import comb
import numpy as np

from core import num_multisets


def position_tables(d):
    """
    tables[pos] = cumulative-count array P of length 11 for the sub-problem
    at sequence position `pos` (0-indexed), where remaining = d - pos
    positions (including this one) are still to be filled.

    P[v] = number of length-`remaining` non-decreasing sequences (alphabet
    0..9) whose first element is < v. P[0] = 0, P[10] = total count for
    this position (i.e. num_multisets(remaining, 0)).
    """
    tables = []
    for pos in range(d):
        remaining = d - pos
        P = [0] * 11
        for v in range(10):
            P[v + 1] = P[v] + num_multisets(remaining - 1, v)
        tables.append(np.array(P, dtype=np.int64))
    return tables


def unrank_batch_numpy(d, ranks: np.ndarray, tables=None):
    """ranks: 1D int64 array of global ranks in [0, total_multisets(d)).
    Returns (len(ranks), d) int16 array of digit sequences."""
    if tables is None:
        tables = position_tables(d)
    n = ranks.shape[0]
    lo = np.zeros(n, dtype=np.int64)
    r = ranks.astype(np.int64).copy()
    out = np.empty((n, d), dtype=np.int16)

    for pos in range(d):
        P = tables[pos]
        P_lo = P[lo]                     # global-equivalent offset per item
        target = r + P_lo
        Q = P[1:]                        # length-10 cumulative, Q[v] = P[v+1]
        v = np.searchsorted(Q, target, side='right')
        out[:, pos] = v
        r = target - P[v]
        lo = v

    return out
