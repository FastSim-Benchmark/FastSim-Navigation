"""Bounded continuous yaw is a planning constraint, not an execution repair."""
import math

import fastsim_navigation as nav
import numpy as np
import pytest
from fastsim_navigation import cuda


def problem():
    costmap = nav.Costmap(np.zeros((80, 80), dtype=np.uint8), 0.1, 0., 0.)
    request = nav.PlanRequest()
    request.start = nav.Pose2D(4., 4., 0.)
    request.goal = nav.Pose2D(4., 4., -.2)
    request.footprint = nav.CircleFootprint(.1)
    config = cuda.CudaSeedConfig()
    config.allow_in_place_rotation = True
    config.allow_reverse = True
    config.max_planning_time_seconds = 5.
    return costmap, request, config


def assert_bounded(costmap, request, result):
    assert result.status == nav.PlannerStatus.SUCCESS, result.message
    yaw = request.start.yaw
    low, high = request.yaw_bounds
    for segment in result.segments:
        assert not segment.control_points
        yaw += segment.rotation or segment.length * segment.curvature
        assert low <= yaw <= high
    lifted = np.unwrap(result.path_array[:, 2])
    lifted += request.start.yaw - lifted[0]
    assert lifted.min() >= low - 1e-10
    assert lifted.max() <= high + 1e-10
    assert not nav.CollisionChecker(costmap, False).validate_path(result.path, request.footprint, .005).collision


@pytest.mark.parametrize('sign', [-1, 1])
def test_search_uses_other_winding_when_short_rotation_exceeds_bound(sign):
    costmap, request, config = problem()
    request.start = nav.Pose2D(4., 4., sign * .05)
    request.goal = nav.Pose2D(4., 4., -sign * .2)
    request.yaw_bounds = (0., 2*math.pi) if sign == 1 else (-2*math.pi, 0.)
    # Only four direct seeds; recovery must explore retained winding states.
    config.seeds_per_batch = 4
    config.max_batches = 1
    result = cuda.CudaSeedPlanner(costmap).plan(request, config)
    assert_bounded(costmap, request, result)
    assert result.cuda.systematic_search_used
    assert abs(np.unwrap(result.path_array[:, 2])[-1] - request.start.yaw) > math.pi


@pytest.mark.parametrize('start,goal,bounds', [
    (math.pi-.05, -math.pi+.05, (3., 3.5)),
    (-math.pi+.05, math.pi-.05, (-3.5, -3.)),
    (0., .2, (0., math.inf)),
    (0., -.2, (-math.inf, 0.)),
])
def test_crossing_wrapped_boundary_and_one_sided_limits(start, goal, bounds):
    costmap, request, config = problem()
    request.start = nav.Pose2D(4., 4., start)
    request.goal = nav.Pose2D(4., 4., goal)
    request.yaw_bounds = bounds
    assert_bounded(costmap, request, cuda.CudaSeedPlanner(costmap).plan(request, config))


@pytest.mark.parametrize('bounds', [(1., -1.), (float('nan'), 1.), (.1, 1.), (math.inf, math.inf)])
def test_invalid_bounds_rejected(bounds):
    costmap, request, config = problem()
    request.yaw_bounds = bounds
    result = cuda.CudaSeedPlanner(costmap).plan(request, config)
    assert result.status == nav.PlannerStatus.INVALID_REQUEST
    assert not result.path


def test_infeasible_yaw_and_goalset():
    costmap, request, config = problem()
    request.yaw_bounds = (0., 0.)
    # No motion can connect to a nonzero goal heading within a zero-width range.
    config.max_evaluated_samples = 100000
    result = cuda.CudaSeedPlanner(costmap).plan(request, config)
    assert result.status != nav.PlannerStatus.SUCCESS and not result.path
    request.goals = [request.goal, nav.Pose2D(5., 4., 0.)]
    result = cuda.CudaSeedPlanner(costmap).plan(request, config)
    assert_bounded(costmap, request, result)
    assert result.goal_index == 1


def test_default_and_historical_entry_point():
    costmap, request, config = problem()
    assert request.yaw_bounds is None
    planner = cuda.CudaSeedPlanner(costmap)
    a = planner.plan(request, config)
    request.yaw_bounds = None
    b = planner.plan(request, config)
    np.testing.assert_array_equal(a.path_array, b.path_array)
    request.yaw_bounds = (-.3, .3)
    legacy = nav.PlannerConfig()
    legacy.allow_in_place_rotation = True
    assert_bounded(costmap, request, nav.HybridAStar(costmap).plan(request, legacy))
