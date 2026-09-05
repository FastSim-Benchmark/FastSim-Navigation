# Synthetic success-rate evaluation

The current 20-second defaults solved **180 of 180 known-feasible tasks** in a
complete rerun, including all eight failures from the former configuration.
Median plan latency was 26.69 ms, p95 1000.59 ms, and maximum 2874.66 ms.
These are empirical rates on the generator below, not a prediction for live 1e
or arbitrary maps and not a completeness guarantee.

The former 5-second configuration solved **172 / 180 (95.56%)**, compared with
**86 / 180 (47.78%)** using complete-route seeds alone. The historical baseline
and selected failure diagnoses are preserved below. Current source defaults are
20 seconds, 20,000,000 poses and 1,000,000 search records, with storage grown on
demand and immediate return after a fully validated solution.

## Method

Run on RTX 5090, driver 595.84, CUDA 12.8, Release, CPython 3.12 in `isaac6`.
The source build contains the default native architecture set and PTX. GPU access
was shared with the workstation; latency is not an isolated hardware benchmark.

- Six map families, three footprint types, ten geometry variants per combination:
  180 distinct requests. The earlier 18-task pilot is a subset, not extra evidence.
- Geometry seed `20260905`, planner seed `7`. Variants change global orientation,
  endpoint headings, dimensions, clearance, footprint scale (0.85–1.15), and map
  resolution (0.025, 0.05, 0.1 m). Each attempt uses a fresh planner, so no preceding
  task or mode supplies cached goal fields. CUDA initialization/upload is excluded
  from plan latency; final planner validation is included.
- The baseline advanced API used the standard `PlannerConfig` motion, penalty and sampling
  defaults then: 5 seconds, 1,000,000 evaluated poses, 50,000 search records, 0.1 m / 72
  heading bins, 128 seeds per batch, at most eight seed batches. In-place rotation
  is allowed and penalized; reverse is prohibited.
- Both modes receive the same overall time/work limit. Complete-route seeds may
  use the whole work budget in seed-only mode. Full mode reserves at least half
  for search. This compares complete policies, not an identical seed work count.
- Each positive map is generated around an independently constructed reference
  route of forward straight segments and permitted in-place rotations. NumPy
  geometry carves the swept footprint and clearance; the native CPU checker must
  validate the reference at 5 mm before the task enters the denominator. Invalid
  fixtures abort evaluation rather than being silently discarded.
- Every returned success must independently pass 5 mm CPU collision validation,
  exact endpoint/revision checks, and forward/curvature checks. Failures must have
  no partial path. None of the returned successes failed these checks.

The footprint groups are a small circle, a rectangular chassis, and 54 polygons
whose union is the chassis plus a payload extending 0.8 m forward before scaling.
Most additional components lie inside the chassis. Different footprint groups
receive their own sampled layouts, so their rates do not isolate component count
from footprint geometry or task difficulty.

## Current default results (20 seconds / 20 million poses / 1 million records)

All 180 tasks were rerun with the same geometry seed, footprints and map hashes;
all returned routes passed the same independent validation. Eighteen separating-
wall controls again returned `NO_PATH` without a route.

| Footprint | Successes | Median latency | p95 latency |
|---|---:|---:|---:|
| Circle | 60 / 60 | 1.77 ms | 26.31 ms |
| Chassis polygon | 60 / 60 | 48.97 ms | 639.37 ms |
| 54 components with protruding payload | 60 / 60 | 201.88 ms | 2184.78 ms |
| **All** | **180 / 180** | **26.69 ms** | **1000.59 ms** |

The difficult payload subsets both recovered completely: alternating turns
10 / 10 and staggered openings 10 / 10. The slowest task took 2.875 seconds.
The largest observed search stored 82,430 records; the largest observed pose work
was 2,422,268. No task needed to fill the new capacity or wait for the deadline.
The larger configuration remains a ceiling, not a minimum work requirement.

Compared with the baseline, the engine also caps seed preparation at the smaller
of one second and 40% of the deadline, and caps seed work at the smaller of one
million and half the total. Goal connections are validated before inserting
unrelated children from the completed batch. Therefore this is a comparison of
the delivered configurations, not an isolated causal timing experiment on one
numeric parameter.

## Former default results (5 seconds / 1 million poses / 50,000 records)

| Map family | Seed-only successes | Full planner successes |
|---|---:|---:|
| Clutter with a guaranteed connecting corridor | 30 / 30 | 30 / 30 |
| Two-turn dogleg | 11 / 30 | 30 / 30 |
| Hairpin detour | 10 / 30 | 30 / 30 |
| Repeated alternating turns | 2 / 30 | 26 / 30 |
| Narrow straight passage with turning space at endpoints | 30 / 30 | 30 / 30 |
| Rooms with staggered openings | 3 / 30 | 26 / 30 |
| **Total** | **86 / 180 (47.78%)** | **172 / 180 (95.56%)** |

| Footprint | Full successes | Median latency | p95 latency |
|---|---:|---:|---:|
| Circle | 60 / 60 | 1.63 ms | 24.91 ms |
| Chassis polygon | 60 / 60 | 44.72 ms | 571.38 ms |
| 54 components with protruding payload | 52 / 60 | 156.44 ms | 2030.16 ms |
| **All** | **172 / 180** | **26.28 ms** | **774.24 ms** |

The difficult payload subset deserves separate attention: alternating turns
and staggered openings each succeeded in 6 / 10 tasks, **12 / 20 (60%)** combined.
The overall 95.56% should not obscure this concentrated weakness.

Latency quantiles include successful and unsuccessful attempts. They describe
different generated tasks, unlike the repeated warm-plan timings in the CUDA
guide. All eight full-planner failures returned `MAX_NODES_EXCEEDED` after using
almost exactly 1,000,000 poses. There were no timeouts or invalid successful paths.

## Failure diagnosis

All eight default failures involve the payload: four alternating-turn cases
and four staggered-opening cases. Their known reference routes remain valid.

| Follow-up on these failures | Result |
|---|---|
| Same default limits, seeds 1, 19 and 101 | 0 / 24 successful attempts across the same eight tasks |
| 2,000,000 poses, original seed 7 and 50,000 records | 6 / 8 recovered |
| 4,000,000 poses, original seed 7 and 50,000 records | 6 / 8 recovered; remaining two hit the record limit |
| Those remaining two, 4,000,000 poses and 200,000 records | 2 / 2 recovered, in 1081.97 ms and 333.21 ms |

The last two successful searches stored 61,232 and 82,650 records and evaluated
2,422,268 and 2,206,381 poses. Their deadline remained five seconds. These measured
requirements exceed both default resource limits, while remaining below the
deadline on this GPU. The selected retries are not an all-180-task rerun with the
larger configuration and must not be advertised as a new 100% overall rate.

Thus the observed former-default failures are resource-limited. Merely resampling is
ineffective in this subset. Increasing the pose budget alone eventually runs
into the separate state-storage limit. This supports testing an adaptive work and
state budget for difficult payload tasks; it does not establish completeness.
The subsequent increase in defaults follows an explicit requirement to permit
more exploration for up to 20 seconds while returning immediately on success.

These follow-ups are selected failure diagnoses, not a fresh estimate of overall
success rate. Increasing budgets also changes how much work the seed phase can
consume, so success and latency are not assumed to be monotonic.

Eighteen additional impossible tasks use a wall spanning the entire map between
two independently checked valid endpoint poses. All footprint types contain their
reference point, making the separating-wall argument applicable. All 18 were
rejected without a path. These controls are excluded from the 180-task denominator.
An additional 18-task check through the actual `HybridAStar` public API matched
the advanced API's equivalent-default statuses; all its successes were validated.

## Scope and reproduction

This generator conditions maps on a feasible reference route. It does not model
the distribution of real 1e tasks, dynamic obstacles, perception/projection error,
unknown cells, arbitrary concave loads, or every dead-end topology. In particular,
the straight-passage family should not be read as evidence for arbitrary narrow
curved corridors. The equal family weights are a test design, not deployment
frequencies. A generic binomial confidence interval would not resolve that gap.

From the repository in the configured development environment:

```bash
conda run -n isaac6 python benchmarks/cuda_success_rate.py \
  --build-dir /tmp/navigation-cuda-build --negative-controls 6 \
  --output /tmp/navigation-success.json
```

Without overrides the script reads time/work/state limits from the loaded
library's current defaults. Pass `--seconds 5 --work 1000000 --states 50000`
to evaluate the former resource limits. Exact historical timing/policy replay
also requires the former source version: the current engine caps seed preparation
at a one-second batch boundary and validates goal connections before growing
unrelated children.

The output records each task's map hash, reference route, generation parameters,
each attempt's status/message/work/state counts, and grouped summaries. Example
failure reproduction without changing the planner implementation:

```bash
conda run -n isaac6 python benchmarks/cuda_success_rate.py \
  --build-dir /tmp/navigation-cuda-build --modes full \
  --case-ids rooms/payload_54/1 rooms/payload_54/5 \
  --work 4000000 --states 200000 --output /tmp/navigation-failures.json
```

Use `--planner-seeds 1 19 101` for seed sensitivity, and retain those repetitions
as attempts on the same tasks. Do not count them as additional independent maps.
