"""Torch/CUDA port of the vectorized rank->digit-multiset unranking."""
import torch


def position_tables_torch(d, device):
    from rank_gen import position_tables
    tables = position_tables(d)
    return [torch.as_tensor(t, device=device, dtype=torch.int64) for t in tables]


def unrank_batch_torch(d, ranks: torch.Tensor, tables, device):
    n = ranks.shape[0]
    lo = torch.zeros(n, dtype=torch.int64, device=device)
    r = ranks.to(torch.int64)
    out = torch.empty((n, d), dtype=torch.int8, device=device)

    for pos in range(d):
        P = tables[pos]
        P_lo = P[lo]
        target = r + P_lo
        Q = P[1:]
        v = torch.searchsorted(Q, target, right=True)
        out[:, pos] = v.to(torch.int8)
        r = target - P[v]
        lo = v

    return out
