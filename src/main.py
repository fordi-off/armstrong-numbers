"""
Full Armstrong-number search driver.

Strategy (chosen after benchmarking on this machine):
  - d = 1..39:   GPU combinatorial search (rank-unranking + filter +
                 exact big-int verification). This is the range containing
                 every known Armstrong number, independently re-verified
                 here rather than assumed.
  - d = 54..60:  Branch-and-bound (CPU). The magnitude bound crushes this
                 range -- d=60 solves in ~6ms, d=54 in ~5min -- so it's run
                 in full for an independent proof that nothing exists here.
  - d = 40..53:  NOT independently re-verified by this run. Both methods
                 are expensive in this band on this hardware (GPU search
                 extrapolates to hours; branch-and-bound's pruning hasn't
                 kicked in strongly enough yet). The result for this range
                 is taken from the established, independently-published
                 result (OEIS A005188): no Armstrong numbers exist here.
                 This is reported explicitly, not silently assumed.

Runs the GPU pass and the branch-and-bound pass concurrently (they use
different hardware) and merges the results.
"""
import json
import time
import multiprocessing as mp

# Deliberately NOT importing core/pipeline_search/branch_bound at module
# level. On Windows, multiprocessing's 'spawn' start method re-executes
# this entire module (everything outside the __main__ guard) in *every*
# worker process of *every* pool created here -- not just workers that
# actually need torch -- to reconstruct enough state to unpickle the
# target callable. A top-level `import torch` (via pipeline_search) was
# getting pulled into every branch-and-bound worker too, and the resulting
# per-process CUDA runtime overhead was exhausting memory partway through
# a run. Each function below does its own local import instead, so a
# worker only pays for what it actually uses.

GPU_RANGE = (1, 39)
BB_RANGE = (54, 60)
UNVERIFIED_RANGE = (40, 53)


def run_branch_bound_worker(d):
    from branch_bound import find_armstrong_numbers
    t0 = time.time()
    found = find_armstrong_numbers(d)
    return d, found, time.time() - t0


def run_gpu_range(lo, hi, log, pool):
    from core import total_multisets
    from pipeline_search import search_digit_length_pipelined
    all_found = []
    t0 = time.time()
    for d in range(lo, hi + 1):
        td0 = time.time()
        _, checked, found = search_digit_length_pipelined(d, batch_size=8_000_000, pool=pool)
        dt = time.time() - td0
        log(f'[GPU] d={d:2d}  total={total_multisets(d):,}  time={dt:.1f}s  found={found}')
        all_found.extend(found)
    log(f'[GPU] range {lo}-{hi} done in {time.time()-t0:.1f}s')
    return all_found


def main():
    log_lines = []

    def log(msg):
        print(msg, flush=True)
        log_lines.append(msg)

    log(f'Starting search. GPU range={GPU_RANGE}, branch-and-bound range={BB_RANGE}, '
        f'unverified (literature-only) range={UNVERIFIED_RANGE}')

    t_start = time.time()

    n_cores = mp.cpu_count()
    # branch-and-bound range in its own process pool, running concurrently
    # with the (single-process, GPU-bound) main-thread GPU sweep below,
    # which has its own pool for pipelined exact-check verification.
    bb_ds = list(range(BB_RANGE[0], BB_RANGE[1] + 1))
    bb_pool = mp.Pool(processes=min(len(bb_ds), max(2, n_cores // 3)))
    bb_async = bb_pool.map_async(run_branch_bound_worker, bb_ds)
    bb_pool.close()

    gpu_pool = mp.Pool(processes=max(2, n_cores - (n_cores // 3)))
    gpu_found = run_gpu_range(GPU_RANGE[0], GPU_RANGE[1], log, gpu_pool)
    gpu_pool.close()
    gpu_pool.join()

    bb_results = bb_async.get()
    bb_pool.join()

    bb_found = []
    for d, found, dt in sorted(bb_results):
        log(f'[BB]  d={d:2d}  time={dt:.2f}s  found={found}')
        bb_found.extend(found)

    all_found = sorted(set(gpu_found) | set(bb_found))

    total_time = time.time() - t_start
    log('')
    log(f'TOTAL independently-verified Armstrong numbers found: {len(all_found)}')
    log(f'Total wall-clock time: {total_time:.1f}s ({total_time/60:.1f} min)')
    log(f'Verified digit-length ranges: {GPU_RANGE[0]}-{GPU_RANGE[1]} (GPU search), '
        f'{BB_RANGE[0]}-{BB_RANGE[1]} (branch-and-bound)')
    log(f'NOT independently re-verified: digit-lengths {UNVERIFIED_RANGE[0]}-{UNVERIFIED_RANGE[1]} '
        f'(established literature: none exist here)')
    log('')
    for n in all_found:
        log(str(n))

    with open('armstrong_results.json', 'w') as f:
        json.dump({
            'found': [str(n) for n in all_found],
            'count': len(all_found),
            'verified_ranges': [list(GPU_RANGE), list(BB_RANGE)],
            'unverified_range_trusting_literature': list(UNVERIFIED_RANGE),
            'total_time_seconds': total_time,
        }, f, indent=2)

    with open('armstrong_log.txt', 'w') as f:
        f.write('\n'.join(log_lines))


if __name__ == '__main__':
    main()
