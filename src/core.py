"""
Core math for the Armstrong (narcissistic) number search.

Key idea: an Armstrong number of length d is a number N with d decimal digits
such that N == sum(digit_i ** d). Checking every integer up to 10^d is
infeasible for d > ~10. Instead we enumerate DIGIT MULTISETS (unordered
combinations of digits with repetition) of length d -- there are only
C(d+9, 9) of these, which is polynomial in d instead of exponential.

For each multiset we compute the digit-power-sum once (order doesn't matter
for the sum) and check whether that sum's own digits are a permutation of
the multiset we started from.

Search bound: the largest possible digit-power-sum for a d-digit number is
d * 9**d (all digits = 9). The smallest d-digit number is 10**(d-1). Once
d * 9**d < 10**(d-1), no d-digit Armstrong number can exist. That crossover
happens at d = 61, so d = 1..60 is a mathematically complete search --
this is not a heuristic cutoff.
"""
from math import comb
import itertools

MAX_MEANINGFUL_D = 60  # proven bound: d*9**d < 10**(d-1) for all d > 60


def digits_exceed_bound(d: int) -> bool:
    return d * (9 ** d) < 10 ** (d - 1)


def pow_tables(d):
    """Exact (bigint) and mod-9 / mod-10 power tables for digits 0..9."""
    pow_exact = [k ** d for k in range(10)]
    pow_mod9 = [p % 9 for p in pow_exact]
    pow_mod10 = [p % 10 for p in pow_exact]
    return pow_exact, pow_mod9, pow_mod10


def num_multisets(length: int, min_digit: int) -> int:
    """Count of non-decreasing digit sequences of given length using
    digits in [min_digit, 9] (stars-and-bars)."""
    if length == 0:
        return 1
    alphabet = 10 - min_digit
    if alphabet <= 0:
        return 0
    return comb(length + alphabet - 1, alphabet - 1)


def total_multisets(d: int) -> int:
    return num_multisets(d, 0)


def build_shards(d: int, threshold: int):
    """
    Recursively split the digit-multiset search space for length d into
    shards no larger than `threshold`, each described as
    (prefix_tuple, start_digit, remaining_len, size).

    Each shard is independently generated with
    itertools.combinations_with_replacement(range(start_digit, 10), remaining_len)
    prefixed by prefix_tuple -- i.e. plain fast C-level iteration, no
    per-item Python overhead for the split itself.

    Naive single-level splitting by first digit is badly unbalanced for
    large d (the "starts with 0" branch alone holds ~d/(d+9) of all the
    mass), so we recurse only into branches that are still oversized.
    """
    shards = []

    def recurse(prefix, start_digit, remaining_len):
        size = num_multisets(remaining_len, start_digit)
        if size <= threshold or remaining_len == 0 or start_digit >= 10:
            shards.append((prefix, start_digit, remaining_len, size))
            return
        for v in range(start_digit, 10):
            recurse(prefix + (v,), v, remaining_len - 1)

    recurse((), 0, d)
    return shards


def unrank_multiset(d: int, r: int):
    """Return the r-th (0-indexed, lexicographic) non-decreasing digit
    sequence of length d over {0..9}. Used only for tests / GPU seeding,
    not on the hot path (each call is O(d*10))."""
    result = []
    lo = 0
    remaining = d
    for _ in range(d):
        for v in range(lo, 10):
            c = num_multisets(remaining - 1, v)
            if r < c:
                result.append(v)
                lo = v
                remaining -= 1
                break
            r -= c
    return tuple(result)


def shard_iter(prefix, start_digit, remaining_len):
    """Yield full digit tuples (prefix + combinations) for one shard."""
    if remaining_len == 0:
        yield prefix
        return
    for tail in itertools.combinations_with_replacement(range(start_digit, 10), remaining_len):
        yield prefix + tail
