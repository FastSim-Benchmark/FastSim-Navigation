"""Native resident-map updates must affect both GPU search and CPU validation."""
import numpy as np
import pytest
import fastsim_navigation as nav


def test_resident_map_patch_insert_remove_and_reframe():
    cells = np.zeros((40, 40), dtype=np.uint8)
    planner = nav.HybridAStar(nav.Costmap(cells, 0.1, 0.0, 0.0))
    request = nav.PlanRequest()
    request.start = nav.Pose2D(1.0, 1.0, 0.0)
    request.goal = nav.Pose2D(2.0, 1.0, 0.0)
    request.footprint = nav.CircleFootprint(0.1)
    config = nav.PlannerConfig()
    assert planner.plan(request, config).status == nav.PlannerStatus.SUCCESS
    cells[8:13, 8:13] = 254
    planner.update_costmap(nav.Costmap(cells, 0.1, 0.0, 0.0))
    result = planner.plan(request, config)
    assert result.status == nav.PlannerStatus.START_IN_COLLISION
    cells[:] = 0
    planner.update_costmap(nav.Costmap(cells, 0.1, 0.0, 0.0))
    assert planner.plan(request, config).status == nav.PlannerStatus.SUCCESS
    planner.update_costmap(nav.Costmap(cells, 0.1, 10.0, 10.0))
    assert planner.plan(request, config).status == nav.PlannerStatus.START_OUT_OF_BOUNDS
    with pytest.raises(ValueError):
        planner.update_costmap(nav.Costmap(np.zeros((1, 4097), dtype=np.uint8), 0.1, 0.0, 0.0))
    assert planner.plan(request, config).status == nav.PlannerStatus.START_OUT_OF_BOUNDS
