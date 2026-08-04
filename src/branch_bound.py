"""
Branch-and-bound search for Armstrong numbers of a fixed digit-length d.

We build the digit multiset one digit-value at a time, from 9 down to 0,
deciding how many copies of each value to use. The key speedup over
"try every count, recurse, let the child prune itself" is solving for the
*feasible range* of counts directly with a closed-form inequality instead
of blindly spawning a child call per candidate count -- the naive version
still pays O(remaining) recursive-call overhead per node even though only
a narrow slice of counts can possibly survive.

At a node we've fixed digits 9..next_digit+1 (contributing `current_sum`)
and have `remaining` positions left, to be filled with digits in
[0, next_digit]. Let P = next_digit**d and Pn = (next_digit-1)**d (the
best a single one of the remaining-after-this-choice positions can do).
For a candidate count c (0 <= c <= remaining) of `next_digit`:

  - Upper feasibility: current_sum + c*P must not already exceed the
    d-digit ceiling (the rest can only add >= 0), giving c <= (hi_bound -
    current_sum) // P.
  - Lower feasibility: even if all (remaining - c) leftover positions take
    the next-best value (next_digit - 1), the total must still be able to
    reach the d-digit floor: current_sum + c*P + (remaining-c)*Pn >=
    lo_bound, giving c >= ceil((lo_bound - current_sum - remaining*Pn) / (P - Pn)).

Both bounds are exact (integer) so no valid solution is ever excluded --
this only skips counts that are provably impossible, it changes nothing
about correctness, only how many nodes get visited.
"""
from math import ceil


def find_armstrong_numbers(d: int):
    pow_exact = [k ** d for k in range(10)]
    lo_bound = 10 ** (d - 1)
    hi_bound = 10 ** d - 1

    results = []
    counts = [0] * 10

    def recurse(next_digit, remaining, current_sum):
        if remaining == 0:
            if lo_bound <= current_sum <= hi_bound:
                s = str(current_sum)
                digit_str = ''.join(str(v) for v in range(10) for _ in range(counts[v]))
                if sorted(s) == sorted(digit_str):
                    results.append(current_sum)
            return

        if next_digit == 0:
            # only digit 0 left; it contributes nothing, so this only
            # works if current_sum is already in range (0**d == 0)
            counts[0] = remaining
            if lo_bound <= current_sum <= hi_bound:
                s = str(current_sum)
                digit_str = ''.join(str(v) for v in range(10) for _ in range(counts[v]))
                if sorted(s) == sorted(digit_str):
                    results.append(current_sum)
            counts[0] = 0
            return

        P = pow_exact[next_digit]
        Pn = pow_exact[next_digit - 1]

        c_max = min(remaining, (hi_bound - current_sum) // P) if P > 0 else remaining
        if c_max < 0:
            return

        if P == Pn:
            c_min = 0
        else:
            need = lo_bound - current_sum - remaining * Pn
            c_min = 0 if need <= 0 else ceil(need / (P - Pn))
        c_min = max(0, c_min)

        if c_min > c_max:
            return

        for c in range(c_max, c_min - 1, -1):
            counts[next_digit] = c
            recurse(next_digit - 1, remaining - c, current_sum + c * P)
        counts[next_digit] = 0

    recurse(9, d, 0)
    return sorted(results)
