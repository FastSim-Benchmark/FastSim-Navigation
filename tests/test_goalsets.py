"""Installed C++ and CUDA bindings preserve goal selection and revisions."""

import fastsim_navigation as nav
import numpy as np
import pytest
from fastsim_navigation import cuda


@pytest.mark.parametrize("native_cuda", [False, True])
def test_native_goalset_preserves_original_selection_and_uses_one_problem(native_cuda):
    cells = np.zeros((60, 60), dtype=np.uint8)
    cells[28:33, 28:33] = 254
    costmap = nav.Costmap(cells, 0.1, 0.0, 0.0)
    planner = cuda.CudaSeedPlanner(costmap) if native_cuda else nav.HybridAStar(costmap)
    config = cuda.CudaSeedConfig() if native_cuda else nav.PlannerConfig()
    request = nav.PlanRequest()
    request.start = nav.Pose2D(1, 1, 0)
    request.footprint = nav.CircleFootprint(0.1)
    request.goals = [nav.Pose2D(3, 3, 0), nav.Pose2D(2, 1, 0)]
    request.map_revision, request.goal_revision, request.robot_revision = 3, 4, 5
    result = planner.plan(request, config)
    assert result.status == nav.PlannerStatus.SUCCESS
    assert result.goal_index == 1
    assert result.matches_revisions(3, 4, 5)
    np.testing.assert_allclose(result.path_array[-1], [2, 1, 0], atol=1e-9)
    assert not nav.CollisionChecker(costmap, False).validate_path(
        result.path, request.footprint, 0.005,
    ).collision
    request.goals = [nav.Pose2D(3, 3, 0)]
    failed = planner.plan(request, config)
    assert failed.status == nav.PlannerStatus.GOAL_IN_COLLISION
    assert failed.goal_index == -1 and len(failed.path) == 0
