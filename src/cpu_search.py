"""
CPU search pipeline: multiprocessing over balanced shards, numpy-vectorized
pre-filtering, exact big-integer verification only for survivors.

Two independent necessary conditions (both order-independent so they can be
computed straight from a digit *multiset*, no need to test permutations)
prune the vast majority of candidates before we pay for exact arithmetic:

  1. mod-9 rule: for ANY number, N mod 9 == digitsum(N) mod 9. If a
     multiset were the digit-set of a real Armstrong number, its
     power-sum's residue mod 9 must equal the multiset's own digit-sum mod
     9. Rejects ~8/9 of candidates.

  2. last-digit membership: N mod 10 is literally N's last digit, so it
     must be a member of the candidate multiset. Rejects ~9/10 of what's
     left, independent-ish of (1).

Combined, well under 1% of candidates ever reach the expensive exact
big-integer check.
"""
import itertools
import time
import numpy as np

from core import pow_tables, shard_iter, build_shards, total_multisets
from verify import exact_check


def filter_survivors(arr: np.ndarray, pow_mod9, pow_mod10, pow_float, lo_f, hi_f) -> np.ndarray:
    pow9 = np.asarray(pow_mod9, dtype=np.int64)
    pow10 = np.asarray(pow_mod10, dtype=np.int64)

    val9 = pow9[arr].sum(axis=1) % 9
    digitsum9 = arr.sum(axis=1) % 9
    mask = val9 == digitsum9

    val10 = pow10[arr].sum(axis=1) % 10
    mask &= (arr == val10[:, None]).any(axis=1)

    approx = pow_float[arr].sum(axis=1)
    mask &= (approx >= lo_f) & (approx < hi_f)

    return arr[mask]


def gen_batches(prefix, start_digit, remaining_len, d, batch_size):
    """Fast flattened generation: np.fromiter over chained tuples avoids
    building an intermediate list-of-tuples before conversion."""
    it = shard_iter(prefix, start_digit, remaining_len)
    while True:
        chunk_flat = np.fromiter(
            itertools.chain.from_iterable(itertools.islice(it, batch_size)),
            dtype=np.int16, count=-1,
        )
        if chunk_flat.size == 0:
            return
        yield chunk_flat.reshape(-1, d)


def process_shard(task):
    """task = (d, prefix, start_digit, remaining_len, batch_size)"""
    d, prefix, start_digit, remaining_len, batch_size = task
    pow_exact, pow_mod9, pow_mod10 = pow_tables(d)
    pow_float = np.array([float(k) ** d for k in range(10)], dtype=np.float64)
    lo_f, hi_f = 10.0 ** (d - 1), 10.0 ** d

    found = []
    checked = 0
    for arr in gen_batches(prefix, start_digit, remaining_len, d, batch_size):
        checked += len(arr)
        surv = filter_survivors(arr, pow_mod9, pow_mod10, pow_float, lo_f, hi_f)
        if len(surv):
            found.extend(exact_check(surv, pow_exact, d))
    return d, checked, found


def make_tasks(min_d: int, max_d: int, shard_threshold: int, batch_size: int):
    tasks = []
    for d in range(min_d, max_d + 1):
        for prefix, start_digit, remaining_len, _size in build_shards(d, shard_threshold):
            tasks.append((d, prefix, start_digit, remaining_len, batch_size))
    return tasks


def run(min_d, max_d, workers, shard_threshold=2_000_000, batch_size=200_000,
        progress_cb=None):
    import multiprocessing as mp

    tasks = make_tasks(min_d, max_d, shard_threshold, batch_size)
    total_space = sum(total_multisets(d) for d in range(min_d, max_d + 1))

    results_by_d = {}
    checked_total = 0
    t0 = time.time()

    with mp.Pool(processes=workers) as pool:
        for d, checked, found in pool.imap_unordered(process_shard, tasks, chunksize=1):
            checked_total += checked
            if found:
                results_by_d.setdefault(d, []).extend(found)
            if progress_cb:
                progress_cb(checked_total, total_space, time.time() - t0)

    all_found = sorted(n for lst in results_by_d.values() for n in lst)
    return all_found, checked_total, time.time() - t0
