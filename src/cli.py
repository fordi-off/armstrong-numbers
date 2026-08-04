"""
Interactive Armstrong-number finder.

Prompts for a digit-length range, then searches it using whichever method
fits each digit-length best:
  - GPU pipelined search (rank-unranking + filter, CPU pool verifies
    survivors concurrently) for digit-lengths where that's fast.
  - Branch-and-bound (pure CPU, magnitude-pruned) for the top of the range,
    where it demolishes digit-lengths GPU search would take a long time on.

Shows a live progress bar per digit-length: candidates/sec, how far
through the current digit-length's search space we are, and overall ETA.
"""
import multiprocessing as mp
import time

from tqdm import tqdm

from core import total_multisets, digits_exceed_bound
from pipeline_search import search_digit_length_pipelined
from branch_bound import find_armstrong_numbers

# Which method wins is NOT simply a function of the raw search-space size
# (total_multisets(d) is monotonically increasing in d, but branch-and-bound
# gets *faster* as d approaches 60 and explosively *slower* below ~55 --
# its pruning strength depends on how few non-9 digits are still
# magnitude-feasible, not on the space size). Thresholds below are picked
# from measured timings on this machine:
#   branch-and-bound: d=60 -> 0.006s, d=58 -> 2.3s, d=56 -> 54s, d=54 -> 296s
#   GPU search:        d=30 -> 62s,   d=40 -> 424s
# so branch-and-bound only wins outright above ~d=55; GPU is the better
# (or only practical) choice everywhere below that.
BRANCH_BOUND_MIN_D = 56


def prompt_range():
    print("Armstrong (narcissistic) number finder")
    print("=" * 60)
    print("A d-digit Armstrong number equals the sum of its own digits")
    print("each raised to the power d (e.g. 153 = 1**3 + 5**3 + 3**3).")
    print(f"No Armstrong number can have more than 60 digits (mathematically")
    print(f"provable), and the largest ever found has 39 digits.")
    print()

    def ask_int(prompt, default, lo, hi):
        while True:
            raw = input(f"{prompt} [{default}]: ").strip()
            if not raw:
                return default
            try:
                v = int(raw)
            except ValueError:
                print("  please enter a whole number")
                continue
            if not (lo <= v <= hi):
                print(f"  must be between {lo} and {hi}")
                continue
            return v

    min_d = ask_int("Smallest digit-length to search", 1, 1, 60)
    max_d = ask_int("Largest digit-length to search", 60, min_d, 60)
    return min_d, max_d


def search_range(min_d, max_d, log=print):
    all_found = []
    t_start = time.time()

    plan = []
    for d in range(min_d, max_d + 1):
        if digits_exceed_bound(d):
            continue  # provably impossible, skip entirely
        total = total_multisets(d)
        method = 'branch_bound' if d >= BRANCH_BOUND_MIN_D else 'gpu'
        plan.append((d, total, method))

    if any(46 <= d < BRANCH_BOUND_MIN_D for d, _, _ in plan):
        print("NOTE: digit-lengths 46-55 have no fast method on this machine yet")
        print("      (branch-and-bound's pruning isn't strong enough there, and")
        print("      GPU search would take a very long time). This range will")
        print("      use GPU search anyway, which may run for hours per digit-length.")
        print()

    overall_total = sum(t for _, t, _ in plan)
    overall_bar = tqdm(total=overall_total, unit='cand', unit_scale=True,
                        desc='OVERALL', position=0)

    needs_gpu_pool = any(method == 'gpu' for _, _, method in plan)
    pool = mp.Pool(processes=max(1, mp.cpu_count() - 1)) if needs_gpu_pool else None

    for d, total, method in plan:
        d_bar = tqdm(total=total, unit='cand', unit_scale=True,
                     desc=f'd={d:2d} ({method})', position=1, leave=False)

        def cb(dd, checked, tot, _last=[0]):
            delta = checked - _last[0]
            d_bar.update(delta)
            overall_bar.update(delta)
            _last[0] = checked

        if method == 'branch_bound':
            t0 = time.time()
            found = find_armstrong_numbers(d)
            d_bar.update(total)
            overall_bar.update(total)
            dt = time.time() - t0
        else:
            t0 = time.time()
            _, checked, found = search_digit_length_pipelined(d, pool=pool, progress_cb=cb)
            dt = time.time() - t0

        d_bar.close()
        if found:
            log(f"  d={d}: found {found}")
        all_found.extend(found)

    if pool is not None:
        pool.close()
        pool.join()

    overall_bar.close()
    return sorted(all_found), time.time() - t_start


def main():
    min_d, max_d = prompt_range()
    print()
    print(f"Searching digit-lengths {min_d}..{max_d} ...")
    print()

    found, elapsed = search_range(min_d, max_d)

    print()
    print("=" * 60)
    print(f"Found {len(found)} Armstrong number(s) in {elapsed:.1f}s:")
    for n in found:
        print(f"  {n}")


if __name__ == '__main__':
    mp.freeze_support()
    main()
