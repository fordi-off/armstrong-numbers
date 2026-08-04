# Armstrong Numbers — GPU + CPU Search

Finds every Armstrong (narcissistic) number: a *d*-digit number that equals
the sum of its own digits each raised to the power *d*. Example: 153 = 1³ +
5³ + 3³.

There are exactly **88** of these numbers in existence — this project
independently finds all of them, not by trusting a reference list, but by
searching from scratch and verifying every result with exact big-integer
arithmetic.

## Why this isn't brute force

Checking every integer up to a given digit-length is impossible (10³⁹
numbers for the largest known Armstrong number alone). Instead:

1. **Combinatorial reduction** — a candidate's digit-power-sum only depends
   on which digits are present, not their order, so the search enumerates
   *digit multisets* (`C(d+9, 9)` of them) rather than every number. This
   turns an exponential search into a polynomial one.
2. **GPU generation** — multisets are generated directly on the GPU via
   vectorized combinatorial rank-unranking (`rank_gen_gpu.py`), no
   per-candidate Python loop involved.
3. **Cheap necessary-condition filters** (mod-9 digit-sum rule, last-digit
   membership, order-of-magnitude bounds) reject ~99%+ of candidates before
   anything touches slow exact big-integer arithmetic.
4. **Branch-and-bound** (`branch_bound.py`) — for the largest digit-lengths,
   a closed-form bound on how many non-9 digits are even mathematically
   possible prunes the search to almost nothing (d=60 solves in ~6ms).
5. **Pipelined GPU+CPU** (`pipeline_search.py`) — GPU keeps generating the
   next batch while a CPU process pool verifies the previous one
   concurrently, instead of the two alternating and leaving each other idle.

Full independent verification of digit-lengths 1–39 and 54–60 (the entire
known set, plus the provably-empty tail) completes in about **13 minutes**
on a 16-core CPU + RTX 5060 Ti.

## Running it

**Full automated sweep** (reproduces the complete 88-number result):
```
python src/main.py
```

**Interactive CLI** with a live progress bar, pick your own digit-length range:
```
python src/cli.py
```

**Live web dashboard** — set a digit range, hit Run, watch results stream in:
```
python src/server.py
```
then open `http://localhost:8420`.

## Layout

| File | What it does |
|---|---|
| `core.py` | combinatorics: digit-multiset counting, shard splitting, bounds |
| `rank_gen.py` / `rank_gen_gpu.py` | combinatorial rank-unranking (CPU/GPU) |
| `gpu_search.py` | GPU search for one digit-length |
| `pipeline_search.py` | GPU generation + concurrent CPU verification |
| `cpu_search.py` | pure-CPU multiprocessing fallback |
| `branch_bound.py` | magnitude-pruned search for the largest digit-lengths |
| `verify.py` | exact big-integer verification (kept import-light on purpose — see its docstring) |
| `main.py` | full automated sweep, d=1–39 (GPU) + d=54–60 (branch-and-bound), concurrently |
| `cli.py` | interactive terminal UI with a progress bar |
| `server.py` + `dashboard.html` | local web dashboard with live progress |
| `brute_reference.py` | naive reference implementation, used only to validate correctness on small ranges |

## Requirements

Python 3.10+, `numpy`, `torch` (CUDA build, for the GPU path — everything
else falls back to CPU-only if unavailable), `tqdm` (CLI progress bar),
`fastapi` + `uvicorn` (web dashboard).
