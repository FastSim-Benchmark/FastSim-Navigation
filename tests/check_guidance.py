"""Behavioral regression: coarse failure is not a feasibility certificate."""
import argparse
import importlib
import math
import sys
import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument("--build-dir", required=True)
args = parser.parse_args()
sys.path.insert(0, args.build_dir)
core, cuda = importlib.import_module("_se2_planner"), importlib.import_module("_se2_cuda")

cells = np.zeros((120, 160), dtype=np.uint8)
cells[:64, 78:82] = 254
cells[87:, 78:82] = 254
costmap = core.Costmap(cells, .05, 0., 0.)
request = core.PlanRequest()
request.start, request.goal = core.Pose2D(1.5, 2, 0), core.Pose2D(6.5, 2, 0)
request.footprint = core.CircleFootprint(.2)
request.yaw_bounds = [-math.pi, math.pi]
config = cuda.CudaSeedConfig()
config.enable_guided_sampling = True
config.guide_resolution = 1.0
config.guide_time_budget_seconds = .1
config.max_planning_time_seconds = 5.
planner = cuda.CudaSeedPlanner(costmap)
result = planner.plan(request, config)
assert result.status == core.PlannerStatus.SUCCESS, result.message
assert result.diagnostics.guide_failures > 0  # 1 m max-pooling closes the door.
assert result.diagnostics.guide_attempts > result.diagnostics.guide_failures
assert not core.CollisionChecker(costmap).validate_path(result.path, request.footprint, .005).collision
assert result.diagnostics.guided_seeds % 64 == 0
assert result.diagnostics.global_seeds % 38 == 0
assert result.diagnostics.corridor_seeds % 26 == 0

# The guide gets no CPU time. The unchanged fine SE(2) search must still run.
config.guide_time_budget_seconds = 0.
config.max_batches = 2
config.seeds_per_batch = 4
result = planner.plan(request, config)
assert result.status == core.PlannerStatus.SUCCESS, result.message
assert result.cuda.systematic_search_used
assert not core.CollisionChecker(costmap).validate_path(result.path, request.footprint, .005).collision

# Cached GPU shortcut storage must never retain obstacles after a map change.
blocked = cells.copy()
blocked[:, 78:82] = 254
planner.update_costmap(core.Costmap(blocked, .05, 0., 0.))
assert planner.plan(request, config).status != core.PlannerStatus.SUCCESS

for cls in (core.PlannerConfig, cuda.CudaSeedConfig):
    for field, value in (("guide_resolution", 0), ("guide_time_budget_seconds", -1),
                         ("guided_seed_fraction", math.nan), ("global_seed_fraction", .8),
                         ("quality_time_budget_seconds", math.inf), ("guide_time_budget_seconds", 1e100)):
        invalid = cls()
        setattr(invalid, field, value)
        assert invalid.validate(), (cls, field)

# Historical API forwards the new policy and diagnostics to the same engine.
public = core.PlannerConfig()
public.enable_guided_sampling = True
public.guide_resolution = 1.
public.max_planning_time_seconds = 5.
result = core.HybridAStar(costmap).plan(request, public)
assert result.status == core.PlannerStatus.SUCCESS, result.message
assert result.diagnostics.guide_attempts > 0
print("guidance fallback, mixture, update invalidation, configuration, and public API passed")
