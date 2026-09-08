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
velocity at nonzero speed. Mission therefore stops at curvature changes,
reversals, and rotation transitions while moving continuously through samples
inside an arc. Curvature-continuous blending across such junctions would require
new geometric planning, rather than a timing-only change.
