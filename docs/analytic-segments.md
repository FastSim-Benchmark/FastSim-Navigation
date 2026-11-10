# Analytic paths and bounded position playback

Version 0.1.5 retains the primitives already used by CUDA rollout in
`PlannerResult.segments`, for both seed and systematic-search results. The
historical `HybridAStar` facade returns the same data. `path` and `directions`
remain available for visualization and sampled-path consumers. CSV remains a
sample export; JSON now also contains `segments`. Rebuild native consumers for
the changed result layout; old binaries are not ABI compatible.

Each `PathSegment` contains:

| Field | Meaning |
|---|---|
| `start` | World-frame `Pose2D`, metres and radians |
| `length` | Signed travelled distance; negative for reverse |
| `curvature` | Signed heading change per signed metre |
| `rotation` | In-place heading change; zero for translating primitives |
| `sample_count` | Positive number of validated intervals, excluding the start |

For normalized progress `s` in `[0, 1]`, translating primitives have
`yaw(s) = start.yaw + length * curvature * s`. Their position follows the
corresponding circle, or a straight line when curvature is zero. Rotation
primitives keep position fixed and use `yaw(s) = start.yaw + rotation * s`.
Consumers must preserve continuous yaw winding. The sum of `sample_count` is
`len(path) - 1`; stationary plans have no segments. Failure results clear both
samples and segments. These are actual planner primitives, not curves fitted to
the exported points after collision checking.

Candidate admission also checks every sample against its retained analytic
primitive, using a 1e-7 metre Euclidean position bound and a 1e-7 radian wrapped
yaw bound. Replacing a near endpoint with the exact selected goal must satisfy
the same check. Inconsistent candidates are rejected and search continues;
arrival tolerances and collision checks do not change. This prevents a tiny
Dubins endpoint discrepancy from reaching a timing consumer as a successful
but internally inconsistent path.

## Collision envelope for a timing consumer

Let `step` be the planner's effective collision sampling step, and `R` the
maximum footprint-point distance from the base origin. Each primitive's
subdivision bounds `abs(length) + R * abs(yaw_change)` per interval by `step`,
with a separate angular sampling bound. GPU collision admission expands the
tested footprint by `step` for both planning stages.

To use the envelope with position-linear control, the consumer must:

1. Keep the accepted map, footprint and planning dependencies unchanged.
2. Preserve these primitives and include curvature/direction-changing junctions
   in its output frames. Equal-curvature segments may merge if the original
   sampling bound is preserved across the whole merged segment.
3. Advance monotonically by at most `1 / sample_count` in each frame interval.
4. Interpolate continuous, unwrapped yaw along with x/y.

An arbitrary curve endpoint is at most half a validated swept step from a
validated sample. An interpolated position frame is at most half a swept step
from its nearer endpoint. The triangle inequality gives a total displacement
of at most `step` for every footprint point, covered by the GPU envelope.
This includes circular-arc chords emitted by a position-only controller.
The wider envelope can reject very narrow clearances that the previous
half-step envelope admitted. Actual tracking error is not covered by this
reference-path statement and still needs its own physical margin.

The consumer must not infer new arcs from point headings, skip the sampling
bound, or reuse this statement for modified geometry. Those operations require
their own planning-time collision admission.

## Dynamics remain a separate responsibility

Heading at a point alone does not define the interpolation between points.
Nor does an arc's geometric continuity prove dynamic feasibility. A timing
consumer must include curvature terms in acceleration and jerk. Equal-curvature
primitives of the same travel direction may merge; a curvature jump changes yaw
velocity at nonzero speed. Mission stops at remaining curvature discontinuities, reversals and rotation
transitions. The planner-side refinement below can replace curvature junctions
with independently admitted smooth geometry; timing alone does not change it.

## Continuous-motion preference (0.1.7)

`PlannerConfig.prefer_continuous_motion` and the corresponding `CudaSeedConfig`
field default to `true`. After the existing search admits a route, a bounded
planner-side refinement tries to remove translating curvature junctions. It
retains the admitted route when refinement is unsuitable. Reversals and
translation/rotation transitions remain stop junctions.

The refinement trims adjoining primitives and inserts a degree-seven Cartesian
Bezier curve matching position and the first three Cartesian derivatives with
respect to signed parameter distance. Heading follows the tangent, including
reverse travel; it is not interpolated independently. Thus pose geometry is C2
at accepted joins, including yaw. Bernstein derivative hulls certify nonzero
tangents, the minimum turning radius and the footprint sampling displacement.

If the original maximum-curvature primitives cannot accept a blend, a single
translating run may try direct Dubins alternatives at 1.4 and 1.8 times the
minimum radius, capped at 1.25 times the retained parameter length. This bounded
local preference is not a global continuous-curvature search and does not prove
that a retained stop is unavoidable. Optional refinement receives at most 50 ms
and 10% of the remaining planning deadline. Cancellation remains authoritative.

`PathSegment.control_points` is empty for the original primitive types and holds
eight world-frame `Point2D` values for a Bezier. For a Bezier, `length` is the
signed **parameter span**, `curvature` and `rotation` are zero, and heading is the
forward/reverse tangent unwrapped relative to `start.yaw`. The curve remains in
that tangent hemisphere. `samplePathSegment(segment, progress)` in C++ and
`segment.position(progress)` in Python evaluate every segment type. JSON retains
the same information in `control_points`; CSV is still sampled output only.
Rebuild C++ consumers and both Python extensions together: this changes the C++
result layout. Mission requires Navigation >=0.1.7 for the extended contract.

New geometry is checked against the original costmap and unknown-space policy.
A circle is expanded by one swept sampling step; each polygon component is
conservatively enclosed by its local bounding rectangle expanded by that step.
Separate polygon components remain separate. This can retain more stops than an
exact polygon offset in tight spaces, but never accepts geometry by shrinking the
footprint. Wider-radius alternatives recheck their entire geometry, not only the
blend. Existing admitted primitives keep their original collision envelope.

A timing consumer may move across an accepted C2 join without emitting a frame
exactly at the join, provided the sum of swept footprint distances over each
frame interval stays within one admitted step. Mission enforces this through
per-segment progress-rate limits. It shares nonzero junction velocities and zero
scalar acceleration, uses each segment's own Ruckig limits, and applies one time
scale to a whole continuous run. It therefore accelerates on long straights
without inheriting the slowest blend's speed limit. It retains actual geometric
stops and all velocity, acceleration and jerk constraints. Linear position-only
playback and physical tracking error retain the limitations described above.

Diagnostics expose `continuity_blends`, `continuity_stops`,
`continuity_collision_rejections`, `continuity_geometry_rejections` and
`continuity_budget_exhausted`. Rejection counts describe attempted refinements;
they are not counts of infeasible goals. `smoothing_time_ms` measures optional
refinement. Disable the preference explicitly for baseline comparisons; failed
refinement never turns an already admitted route into `NO_PATH`.
