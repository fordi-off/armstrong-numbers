"""Dumb, unquestionably-correct reference check for small ranges only."""


def brute_force(max_n: int):
    found = []
    for n in range(1, max_n + 1):
        s = str(n)
        d = len(s)
        if sum(int(c) ** d for c in s) == n:
            found.append(n)
    return found
