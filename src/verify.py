"""
Pure-CPU, torch-free exact verification. Deliberately has zero dependency
on gpu_search/torch: this module gets imported fresh in every
multiprocessing worker process (Windows uses 'spawn', which re-imports
everything), and importing torch/CUDA in each of a dozen-plus worker
processes was blowing up RAM (each process pulling in the full CUDA
runtime) badly enough to cause allocation failures on plain 70MB arrays.
Keeping this import-light fixes that.
"""
import numpy as np


def exact_check(arr_np: np.ndarray, pow_exact, d: int):
    """Rows are already non-decreasing (from combinatorial generation), and
    the big-integer power-sum is computed as one vectorized object-array
    reduction rather than a Python-level inner loop per row."""
    if arr_np.shape[0] == 0:
        return []
    pow_obj = np.array(pow_exact, dtype=object)
    sums = pow_obj[arr_np].sum(axis=1)

    found = []
    for row, s in zip(arr_np, sums):
        if s <= 0:
            continue
        sd = str(s)
        if len(sd) == d and sorted(sd) == sorted(str(int(x)) for x in row):
            found.append(int(s))
    return found


def exact_check_worker(args):
    """multiprocessing entry point. Defined here (not in pipeline_search.py)
    so that pickling/importing it in a worker process does NOT transitively
    import gpu_search -> torch -> CUDA runtime into every worker."""
    arr_np, pow_exact, d = args
    return exact_check(arr_np, pow_exact, d)
