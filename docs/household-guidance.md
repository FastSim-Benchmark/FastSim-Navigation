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
policy and single point-distance frontier; the exact free-space collision
acceleration remains active. Existing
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

## Local real-scene validation snapshot before frontier recovery

Commit `de00b71` was also evaluated on 300 prevalidated feasible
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

| Metric | Baseline | Implementation before frontier recovery |
|---|---:|---:|
| Successful plans | 255/300 (85%) | 279/300 (93%) |
| Mean planning time, including failed calls | 3.813 s | 2.259 s |
| Mean length on 252 paired successful tasks | 12.244 m | 12.225 m |
| Mean accumulated yaw on those tasks | 7.225 rad | 7.051 rad |
| Mean in-place rotation episodes on those tasks | 1.91 | 2.85 |

All 534 successful main-test trajectories passed a separately built frozen
baseline CPU checker. That version solved 27 baseline failures but lost
three baseline successes (094, 162, 282). Length is approximately unchanged,
while the increased rotation count is a quality tradeoff. These results do not
establish completeness or uniform improvement on every task.

Separate 10 s/4 million and 20 s/8 million budget probes recovered 19 of the
then-current method's 21 failed tasks, including all three lost baseline successes.
The remaining two tasks (019, 097) were still unsolved after 20 s probes using
5 cm search positions with 16 or 72 heading bins. Their reference routes passed
independent 0.5 mm interpolation checks. The failure mechanism was unresolved
in that snapshot (see the recovery below); a planning failure must not be interpreted as physical
infeasibility. Probe results are excluded from the 5 s comparison above.

These are local geometric planning results, not closed-loop robot execution.
The local 300-case harness, scene/robot assets, case manifests, and rendered
results are not bundled here. The optional scripts above provide the portable
synthetic evaluation and asset-extraction tools; no private USD/URDF assets or
compiled binaries are required by the native regression tests.

## Footprint lattice recovery

Tasks 019 and 097 exposed two related search approximations. A point-distance
field prefers small gaps and diagonal obstacle contacts a full body cannot
cross. Also, the systematic search retains only one continuous representative
per XY/heading bin: a curved primitive can replace the straight/rotation pose
needed by a feasible manoeuvre. Their reference routes passed the original GPU
swept certificate (194 and 122 primitive edges); removing yaw limits or making
collision sampling finer did not resolve either task. References are used only
for independent diagnosis, never as planner inputs.

After seed failure, cheap-in-place-turning robots now try an independent,
online footprint lattice before the original continuous-primitive search.
This phase uses eight heading classes and straight forward/reverse moves of
one or two lattice cells, with diagonal lengths scaled to cover the same axis
spacing. Its XY spacing is max(0.1 m, configured search spacing). Heading bins
use nearest-bin quantization, avoiding floating-point boundary aliasing between
adjacent lattice headings. Every edge receives the same full-footprint swept
GPU admission and final CPU validation; no circular robot replaces the asset.
The usual bounded analytic shortcut pass remains available after a valid path.

The lattice's point-distance field adds a large finite cost only where an
origin-centred disk contained in an actual footprint part cannot fit anywhere
in the cell. A two-pass chamfer distance reaches an occupied cell centre or map
boundary. Adding the query cell's half diagonal and a numerical guard gives an
upper distance bound for all reference positions inside that cell. A cost of
100 per metre applies only below the contained-disk radius; feasible narrow
passages receive no proximity surcharge. No free cell is removed or inflated
in the actual collision map. The disk radius is min(0.6 * bounding radius,
largest origin-centred disk contained in one part); a body with no positive
such disk retains an unmodified point field. Fields are cancellable and cached
by goals, unknown/cost policy and this footprint-dependent scale.

This phase is enabled only with guidance and in-place rotation, when rotation
cost is at most twice the minimum turning radius in metres per radian. Robots
that strongly favour moving turns retain the original search. Lattice storage
is capped at min(100,000, configured state limit). It gets at most 4 s and 80%
of the original total deadline, and at most 80% of the remaining sample budget.
Failure, state/work exhaustion, or this local timeout always falls back to the
original fine search if the overall deadline permits. The latter keeps its
configured XY/heading resolution, curved primitives and original point field.
State tables are separate between phases; the original overall deadline and
sample ceiling remain shared, and phase storage is released before fallback.
A coarse failure never establishes continuous infeasibility.

This bounded first-feasible portfolio does not provide optimality or continuous
completeness. The lattice is an approximation for arbitrary headings and narrow
passages; fine fallback remains necessary. Collision map, supplied footprint,
physical yaw winding, endpoints, and full validation requirements are unchanged.

Collinear straight lattice edges are coalesced without changing their admitted
polyline or interval count before optional refinement. Otherwise long routes
can exceed the analytic builder's 96-segment limit despite having few actual
corners. The local G2 example profile uses a 5 s total deadline and 120 ms
quality budget (previously 2 s and 30 ms); the library-wide quality default
remains 30 ms. The real-scene recovery regression compares against historical
5 s/30 ms results, keeps the same 2-million-sample ceiling and physical
constraints, and records this profile change explicitly.

### Recovery regression on the same 300 frozen real-scene tasks

Only the repaired implementation was rerun. The prior implementation is the
retained `de00b71` dataset, not a freshly paired timing run; wall-time comparisons
are historical references. Both use a 5 s soft total deadline, 2 million samples,
the same 57-part G2 footprint, maps, starts/goals, yaw bounds and motion costs.
The repaired G2 profile allocates 120 ms rather than 30 ms to optional quality
refinement. GPU planning is serial; independent CPU validation and figures run
concurrently under the 20-core limit.

| Metric | Before recovery | Repaired implementation |
|---|---:|---:|
| Successful plans | 279/300 (93%) | 297/300 (99%) |
| Mean planning time including failures | 2.259 s | 1.457 s |
| Mean length, 277 paired successes | 12.299 m | 12.113 m |
| Mean accumulated yaw, same pairs | 7.249 rad | 5.123 rad |
| Mean in-place rotation episodes, same pairs | 2.913 | 3.755 |
| Mean gear changes, same pairs | 1.152 | 0.773 |

Twenty previously failed tasks recovered. Two previously successful tasks,
060 and 221, missed the 5 s budget; 234 also remained unsolved in that budget.
They are preserved as failures in the primary statistics. Separate diagnostics
found 060 in 7.062 s and 221 in 6.793 s with a 10 s/4-million-sample limit.
Task 234 timed out at 10 s and succeeded in 13.809 s with a 20 s/8-million limit.
These longer-budget probes are not mixed into the 5 s success rate. Every one
of the 300 tasks therefore has a validated repaired-planner route across the
reported budgets; this is not a claim of 300/300 in one uniform-budget run.

019 succeeded in 1.865 s with a 19.091 m route; 097 in 1.245 s with a 12.138 m
route. Three further repetitions per task all succeeded: 019 took 1.833–1.856 s,
097 1.204–1.232 s. All six repeated pose arrays exactly match their respective
primary paths, which passed a separately built frozen CPU checker at 0.5 mm
interpolation. All 297 primary successes, six repetitions and three successful
longer-budget probes passed independent 5 mm checks, including endpoints and
physical yaw bounds. Native CTest passed 7/7.

The repaired mean length is about 1.5% shorter and accumulated yaw about 29.3%
lower on paired successes, with about 0.84 more in-place rotation episodes.
Thus feasibility and planning time improve, while stops remain a quality
tradeoff. Significant-change lists use 30% and 200 ms for timing, 5% for length,
and two episodes for in-place turns, always on paired successful tasks. The
local report includes all 300 original-left/repaired-right figures, CSV data,
input/source/binary hashes, and separate longer-budget figures. Private scene
and robot assets remain outside this source repository.

### Follow-up: convex collision acceleration and 060/221/234 recovery

The 060/221 regressions above consumed their coarse-phase allowance before
reaching a solution, leaving insufficient time for the fine fallback. Task 234
also failed in the original baseline. Profiling exposed the cost of applying
the general polygon/cell intersection routine to the G2 asset's 57 parts and
2,862 vertices. These parts are convex; repeated point-in-polygon and edge
intersection operations were unnecessary.

The CUDA checker now verifies convexity when preparing a footprint and uses
separating-axis tests for convex parts: the polygon AABB supplies the two cell
axes, and polygon edge normals supply the remaining axes. Clockwise input and
collinear edges are supported. Concave or degenerate parts retain the general
intersection implementation. Full footprint geometry, cell resolution, sweep
bounds/subdivision, unknown policy and collision admission remain unchanged.
No search ordering, phase allocations, sampling limits or quality budgets were
changed in this follow-up.

On the same frozen 300 positive-feasibility tasks, all 300 succeeded inside
the unchanged 5 s soft budget (previously 297). Mean planning time including
failures fell from the historical 1.457 s to 0.254 s; current P95 is 0.472 s.
The historical comparison is not a freshly paired end-to-end timing run.
Primary 060/221/234 times were 0.539/0.523/0.606 s. Five further repetitions
per task took 0.533–0.552/0.522–0.541/0.606–0.625 s, all successful.
019 and 097 also passed five repetitions each. All 300 primary paths and all
25 repeated paths passed the frozen independent CPU checker at 5 mm; the five
target paths additionally passed 0.5 mm checks, and their repeated pose arrays
are identical. Native CTest passed 7/7, including convex/concave CPU parity,
clockwise and high-vertex-count polygons, contact cases and swept collisions.

A separate audit submitted 49,152 identical motion candidates to the old and
new GPU implementations, alternating execution order with CUDA graphs both
on and off. Collision decisions and free-candidate costs matched throughout;
aggregate GPU time decreased from 6,973.60 ms to 695.725 ms. Reference poses
were used only to locate this collision audit, never as planner input.

On 297 paired successes against the immediately preceding implementation,
mean length was 12.412 to 12.406 m, cumulative yaw 5.288 to 5.250 rad, and
in-place rotation episodes 3.943 to 3.845. None crossed the established
regression thresholds (time: 30% and 200 ms; length: 5%; rotations: two
episodes). This does not mean every path improves or that the planner is
complete. In particular, 234's fast lattice route has nine rotation episodes;
the earlier 13.809 s fine-search route had one, under a different budget.
