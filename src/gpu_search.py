"""
GPU search pipeline for a single digit-length d: generates digit-multiset
batches directly on the GPU via combinatorial-rank unranking (no CPU-side
itertools involved at all), filters on GPU, and only pulls the (tiny)
surviving batch back to the CPU for exact big-integer verification.

Same three necessary conditions as the CPU pipeline (mod-9 residue,
last-digit membership, order-of-magnitude), computed as batched tensor ops.
"""
import torch
import numpy as np

from core import pow_tables, total_multisets
from rank_gen_gpu import position_tables_torch, unrank_batch_torch
from verify import exact_check


def filter_survivors_gpu(arr: torch.Tensor, pow9_t, pow10_t, powf_t, lo_f, hi_f):
    # arr is int8 (n, d). Gathering into int64/float64 tensors of the same
    # shape is the memory-heavy part (n*d elements each) -- keep dtypes as
    # narrow as correctness allows and let each temporary be freed before
    # the next is built, rather than upcasting once and reusing.
    arr_i32 = arr.to(torch.int32)

    digitsum9 = (arr_i32.sum(dim=1) % 9)
    val9 = (pow9_t[arr_i32].sum(dim=1) % 9)
    mask = val9 == digitsum9
    del val9, digitsum9

    val10 = pow10_t[arr_i32].sum(dim=1) % 10
    mask &= (arr_i32 == val10.unsqueeze(1)).any(dim=1)
    del val10

    approx = powf_t[arr_i32].sum(dim=1)
    mask &= (approx >= lo_f) & (approx < hi_f)
    del approx, arr_i32

    return arr[mask]


def search_digit_length(d: int, batch_size: int = 50_000_000, device='cuda', progress_cb=None):
    total = total_multisets(d)
    pow_exact, pow_mod9, pow_mod10 = pow_tables(d)

    tables = position_tables_torch(d, device)
    pow9_t = torch.tensor(pow_mod9, dtype=torch.int32, device=device)
    pow10_t = torch.tensor(pow_mod10, dtype=torch.int32, device=device)
    powf_t = torch.tensor([float(k) ** d for k in range(10)], dtype=torch.float64, device=device)
    lo_f, hi_f = 10.0 ** (d - 1), 10.0 ** d

    # The filter stage builds several (n, d) temporaries at int32/float64
    # width; keep n*d bounded so peak GPU memory stays well under budget
    # regardless of how large a batch_size the caller asked for.
    max_elems = 400_000_000
    batch_size = max(1, min(batch_size, max_elems // max(d, 1)))

    found = []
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
            found.extend(exact_check(surv_np, pow_exact, d))
        del ranks, arr, surv
        if progress_cb:
            progress_cb(d, checked, total)
        start = end

    # see pipeline_search.py: without this, torch's caching allocator
    # keeps every differently-shaped block reserved across a d=1..N sweep
    # and eventually exhausts the GPU even though nothing is actually
    # in use.
    del tables, pow9_t, pow10_t, powf_t
    torch.cuda.empty_cache()

    return d, checked, found
