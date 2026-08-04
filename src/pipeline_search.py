"""
Pipelined GPU+CPU search: overlaps the two hardware-bound stages instead of
alternating between them.

The plain gpu_search.search_digit_length does: GPU generates+filters a
batch -> CPU (single process, in-line) exact-checks the survivors -> GPU
generates the next batch. GPU sits idle during the CPU stage and vice
versa -- pure alternation, no real concurrency.

Here the GPU stays in the driver process doing back-to-back batches with
no waiting, and each batch's survivors are handed off to a multiprocessing
pool via apply_async (non-blocking) so a pool of CPU workers verifies
batch N while the GPU is already generating batch N+1, N+2, .... This
also parallelizes the exact-check step itself across cores, not just
overlaps it with the GPU.
"""
import multiprocessing as mp
import numpy as np
import torch

from core import pow_tables, total_multisets
from rank_gen_gpu import position_tables_torch, unrank_batch_torch
from gpu_search import filter_survivors_gpu
# imported from verify (not defined here) so that pickling this callable
# for a worker process only pulls in numpy, never torch/CUDA -- see
# verify.py's docstring for why that matters.
from verify import exact_check_worker as _exact_check_worker


def search_digit_length_pipelined(d, batch_size=8_000_000, device='cuda',
                                   pool=None, progress_cb=None):
    total = total_multisets(d)
    pow_exact, pow_mod9, pow_mod10 = pow_tables(d)

    tables = position_tables_torch(d, device)
    pow9_t = torch.tensor(pow_mod9, dtype=torch.int32, device=device)
    pow10_t = torch.tensor(pow_mod10, dtype=torch.int32, device=device)
    powf_t = torch.tensor([float(k) ** d for k in range(10)], dtype=torch.float64, device=device)
    lo_f, hi_f = 10.0 ** (d - 1), 10.0 ** d

    max_elems = 400_000_000
    batch_size = max(1, min(batch_size, max_elems // max(d, 1)))

    own_pool = pool is None
    if own_pool:
        pool = mp.Pool(processes=max(1, mp.cpu_count() - 1))

    pending = []
    checked = 0
    start = 0
    while start < total:
        end = min(start + batch_size, total)
        ranks = torch.arange(start, end, dtype=torch.int64, device=device)
        arr = unrank_batch_torch(d, ranks, tables, device)
        surv = filter_survivors_gpu(arr, pow9_t, pow10_t, powf_t, lo_f, hi_f)
        checked += ranks.shape[0]

        if surv.shape[0]:
            surv_np = surv.cpu().numpy().astype(np.int16)
            # non-blocking: GPU moves on to the next batch immediately
            pending.append(pool.apply_async(_exact_check_worker, ((surv_np, pow_exact, d),)))

        del ranks, arr, surv
        if progress_cb:
            progress_cb(d, checked, total)
        start = end

        # keep the in-flight queue from growing without bound if CPU
        # verification falls behind GPU generation
        if len(pending) > 64:
            pending[0].wait()

    found = []
    for r in pending:
        found.extend(r.get())

    if own_pool:
        pool.close()
        pool.join()

    # `tables`/pow9_t/pow10_t/powf_t are shaped by this d and go out of
    # scope now; without this, torch's caching allocator keeps every
    # differently-sized block "reserved" rather than reusing/releasing it,
    # which grows unboundedly across a d=1..N sweep (observed: ~13GB
    # reserved with 0 actually in use by d=22) until the GPU is full.
    del tables, pow9_t, pow10_t, powf_t
    torch.cuda.empty_cache()

    return d, checked, sorted(found)
