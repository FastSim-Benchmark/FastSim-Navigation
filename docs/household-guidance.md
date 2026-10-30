# Bounded household guidance

The seed policy now checks four direct motion variants per goal before spending
work on random intermediate waypoints. Nontrivial routes use a CPU grid guide
with physical clearance preferences and doorway entrance/throat/exit anchors.
The guide's default resolution is 0.2 m. Occupancy is conservatively pooled;
when this closes a doorway, the planner retries finer grids down to the original
map resolution within a separate 20 ms budget. A failed or expired guide does
**not** establish `NO_PATH`: global samples and the existing SE(2) frontier remain
available under the original total deadline/work ceiling.

The nominal mixture is 50% guided, 30% global, 20% start/goal corridor proposals.
These quotas use the full batch index, independently of the forward/reverse and
curved/rotation variants. If no guide exists, its quota becomes global sampling.
Invalid, oversized, or yaw-incompatible proposals can reduce the submitted
fractions; diagnostics report proposals separately from GPU-admitted seeds.
Guidance is a point-robot proposal with a soft footprint-radius preference.
Every admitted path still uses all supplied footprint parts at the original
collision resolution. It is not a coarse footprint collision certificate.

After a validated route, a short bounded refinement can reconnect analytic
curve boundaries and points inside long segments. Candidates must reduce both
length and the configured motion score, satisfy the yaw interval, pass swept
GPU collision checks, and pass independent CPU validation. A failed refinement
retains the original path. Explicit cancellation still wins. Sampling budget
accounting includes shortcut evaluation. This is neither an optimal planner nor
a completeness guarantee; GPU launches and individual geometry queries remain
nonpreemptible, so deadlines are cooperative rather than hard real time.

## Adaptive sweep certification

The CUDA sweep allowance is a numerical motion certificate, not additional
user-requested obstacle padding. A fixed 10 mm allowance used to reject valid
start/goal poses with only a few millimetres of remaining clearance, even when
the CPU endpoint checks accepted the unchanged supplied footprint.

CUDA now checks the midpoint of each analytic sample interval with a bound of
half its translation plus half its rotation times the particular footprint
part's radius. This bounds both the analytic sweep and position-linear playback
between the exported endpoint samples. Ambiguous intervals go to a separate
GPU queue for subdivision; each leaf must receive a positive swept certificate.
Subdivision separately bounds analytic motion and original sample playback.
Actual collisions, unresolved intervals, and queue overflow remain rejected.
The per-interval ceilings are six bisection levels and sixteen visited intervals;
the queue holds at most 1,048,576 intervals. These are conservative work limits,
not a proof that a rejected continuous route is infeasible.

A sparse preliminary pass rejects an entire candidate if its start, analytic
segment midpoint, or segment endpoint actually collides. It only proves
collision, never free space. Dense checks then skip those already blocked
candidates. This keeps extra precision work off the common collision kernel.
Maps, supplied footprint padding, endpoint coordinates, motion constraints, and
planning time/work configuration are unchanged.

Both CPU and CUDA collision checking use an exact zero-cost rectangle test
before expensive geometry. A summed-area index includes every nonzero cell,
including soft costs and unknown cells; only all-zero rectangles bypass the
original checks. CUDA additionally groups uniform 8 × 8 tiles into exact
equal-cost rectangles; mixed and boundary tiles retain individual cell checks.
CPU indices belong to immutable `Costmap` contents and follow
copy/assignment. GPU indices are rebuilt on map patches, with stable allocations
for CUDA Graph replay. Memory is approximately 8 bytes per cell on CPU and
4 bytes per cell on GPU, in addition to the original map. Native CPU path
validation now checks cancellation/deadline between interpolation samples.

## Configuration

`PlannerConfig` and `CudaSeedConfig` expose the same guide settings. Guidance is
enabled by default. Set `enable_guided_sampling=False` to use the legacy seed
policy; the exact free-space collision acceleration remains active. Existing
motion-cost defaults are preserved. The measured G2 profile in
[`examples/household_profile.py`](../examples/household_profile.py) additionally
sets rotation cost to 0.6 m/rad, curved-motion surcharge to 0.1, reverse surcharge
to 0.25, and direction-transition cost to 0.2. Those are tuning choices for the
tested base/posture, not a universal robot configuration. The historical API now
also exposes `in_place_rotation_penalty` explicitly.

| Setting | Default | Meaning |
|---|---:|---|
| `guide_resolution` | 0.2 | Initial guide cell size in metres; never finer than input |
| `guide_time_budget_seconds` | 0.02 | Total guide work across all goals |
| `guided_seed_fraction` | 0.5 | Guided proposal fraction |
| `global_seed_fraction` | 0.3 | Global proposal fraction; remainder is corridor sampling |
| `guide_corridor_width` | 0.6 | Total perpendicular jitter width in metres |
| `quality_time_budget_seconds` | 0.03 | Local analytic refinement budget; zero disables it |

The implementation may also spend up to this quality interval on another seed
batch after a direct route with significant detour. Existing continuity
refinement has its separate budget. Bounded-yaw requests retain certified
straight/arc/rotation segments; the existing uncertified Bezier heading refiner
remains disabled for those requests. Rebuild the C++ library and both Python
modules together; this change adds public struct members and is not ABI-compatible
with previously compiled clients.

## Reproducing the household experiments

Build the untouched baseline and the working source in separate directories
with identical Release/CUDA/OMPL settings. Do not load both native versions in
one Python process. The harness imports the exact supplied build directory;
it does not silently use an installed wheel.

```bash
python benchmarks/household_assets.py --urdf /path/to/robot.urdf \
  --posture /path/to/navigation-pose.yaml --output /tmp/g2_footprint.json
python benchmarks/household.py --build-dir /path/to/baseline_build \
  --footprint /tmp/g2_footprint.json --mode baseline --seeds 7 19 41 \
  --output /tmp/baseline.json
python benchmarks/household.py --build-dir /path/to/optimized_build \
  --footprint /tmp/g2_footprint.json --mode calibrated --seeds 7 19 41 \
  --output /tmp/optimized.json
python benchmarks/validate_household.py --build-dir /path/to/baseline_build \
  --footprint /tmp/g2_footprint.json --results /tmp/optimized.json \
  --workers 4 --output /tmp/independent-validation.json
```

Extraction uses the local G2 URDF and authored `forward_camera_carry` posture,
forward kinematics relative to `mobile_base_link`, all 57 collision parts,
per-part XY convex hulls, and a conservative 5 mm square margin. Source-file
hashes and geometry bounds are saved. No generic circular robot replaces the
asset, and no payload is assumed. Dependencies for the optional experiment
scripts include NumPy, SciPy, trimesh, PyYAML, matplotlib, numba, and pxr for USD export;
none are new dependencies of the native planner.

There are 24 deterministic layouts/pose variants across open rooms, furniture,
two rooms, four rooms, staggered partitions, and narrow doors. Main maps use
5 cm cells, matching the examined integration configuration. `--dense` adds
1,000 × 1,000 maps with 4 mm cells and 2 mm rollout displacement. All successful
paths are checked at 5 mm interpolation spacing and against physical yaw bounds
`[-pi, pi]`; dense rollout samples are already more closely spaced. Path quality
must be compared only on paired successful runs, with new successes reported
separately. Report mean, median, and P95 including failed calls. Costmap build,
planner construction, cold warmup, and independent verification are outside the
warm planning timer and are recorded separately.

Use serial GPU processes for timing comparisons. Functional validation may run
concurrently; local tests use up to four processes, single-threaded numerical
libraries, and builds use at most 16 CPU jobs. The regression suite covers coarse
false negatives, zero guide budget with fine-search recovery, mixture quotas,
map updates, soft/unknown-cost parity, bounded CPU validation, configuration
validation, and the public API. Existing GPU/CPU collision parity, direction,
goal-set, yaw, continuity, and CLI tests also remain required.

`plot_household.py` produces paired route/footprint plots.
`export_household_usd.py` creates self-contained USD household scenes and
kinematic playback using the actual URDF collision mesh assembly at the fixed
navigation posture. These tests are geometric navigation simulation, not an
Isaac physics/controller execution or a dynamic-obstacle evaluation. World base
translations are used without the URDF's illustrative prismatic travel limits;
the physical yaw interval is enforced. Furniture height is visual context: the
planner uses conservative 2D obstacle projections.

## Local real-scene validation snapshot

The current implementation was also evaluated on 300 prevalidated feasible
start/goal pairs across 30 scanned household scenes using the complete local
G2 footprint. Maps use 2 cm cells, XY scene scale 1.2, retracted room-door
leaves, and ignored carpets. Of these tasks, 270 have a straight-line distance
of at least 8 m, 68 at least 12 m, and 199 have multiple furniture objects
blocking the straight connection. Reference routes establish reachability;
they are not supplied to either planner and are not shortest-path ground truth.

The baseline is commit `aca80fdae08ce00c6940715d575b8ef2f17eedac`. Both methods
used the same 5 s soft deadline, 2 million base-sample ceiling, 128 seeds per
batch, physical yaw bounds, and movement-cost settings. Exactly one GPU plan
was active at a time, with alternating method order and excluded warmups; CPU
verification and plotting ran concurrently under a 20-core limit.

| Metric | Baseline | Current implementation |
|---|---:|---:|
| Successful plans | 255/300 (85%) | 279/300 (93%) |
| Mean planning time, including failed calls | 3.813 s | 2.259 s |
| Mean length on 252 paired successful tasks | 12.244 m | 12.225 m |
| Mean accumulated yaw on those tasks | 7.225 rad | 7.051 rad |
| Mean in-place rotation episodes on those tasks | 1.91 | 2.85 |

All 534 successful main-test trajectories passed a separately built frozen
baseline CPU checker. The current method solved 27 baseline failures but lost
three baseline successes (094, 162, 282). Length is approximately unchanged,
while the increased rotation count is a quality tradeoff. These results do not
establish completeness or uniform improvement on every task.

Separate 10 s/4 million and 20 s/8 million budget probes recovered 19 of the
current method's 21 failed tasks, including all three lost baseline successes.
The remaining two tasks (019, 097) were still unsolved after 20 s probes using
5 cm search positions with 16 or 72 heading bins. Their reference routes passed
independent 0.5 mm interpolation checks. The exact remaining failure mechanism
is unresolved; a planning failure must not be interpreted as physical
infeasibility. Probe results are excluded from the 5 s comparison above.

These are local geometric planning results, not closed-loop robot execution.
The local 300-case harness, scene/robot assets, case manifests, and rendered
results are not bundled here. The optional scripts above provide the portable
synthetic evaluation and asset-extraction tools; no private USD/URDF assets or
compiled binaries are required by the native regression tests.
