"""Exercise the independently built or installed CUDA Python API."""

import argparse
import importlib
import math
import os
import subprocess
import sys
import unittest
from pathlib import Path

import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument("--build-dir", type=Path)
options = parser.parse_args()
if options.build_dir is not None:
    sys.path.insert(0, str(options.build_dir.resolve()))
    core = importlib.import_module("_se2_planner")
    cuda = importlib.import_module("_se2_cuda")
else:
    core = importlib.import_module("fastsim_navigation")
    cuda = importlib.import_module("fastsim_navigation.cuda")


class CudaBindingsTest(unittest.TestCase):
    def setUp(self):
        self.costmap = core.Costmap(np.zeros((100, 100), dtype=np.uint8), 0.05, 0.0, 0.0)
        self.planner = cuda.CudaSeedPlanner(self.costmap, device_id=0)
        self.request = core.PlanRequest()
        self.request.start = core.Pose2D(1.0, 1.0, 0.0)
        self.request.goal = core.Pose2D(3.0, 3.0, 1.0)
        self.request.footprint = core.CircleFootprint(0.15)
        self.request.map_revision = 7
        self.request.goal_revision = 8
        self.request.robot_revision = 9

    def test_near_collinear_goal_keeps_exact_samples_and_analytic_segments(self):
        self.request.start = core.Pose2D(3.0239229795399076, 2.8103657091830545, 2.4141095405006605)
        self.request.goal = core.Pose2D(2.8745525541210384, 2.943364286324128, 2.4141093812425183)
        self.request.yaw_bounds = (-63.44543735929487, 62.21826655916216)
        for facade in (False, True):
            with self.subTest(facade=facade):
                planner = core.HybridAStar(self.costmap) if facade else self.planner
                config = core.PlannerConfig() if facade else cuda.CudaSeedConfig()
                config.allow_reverse = False
                config.allow_in_place_rotation = True
                config.collision_check_step = 0.01
                config.path_output_spacing = 0.01
                result = planner.plan(self.request, config)
                self.assertEqual(result.status, core.PlannerStatus.SUCCESS, result.message)
                np.testing.assert_allclose(
                    result.path_array[-1],
                    [self.request.goal.x, self.request.goal.y, self.request.goal.yaw],
                    atol=1e-12, rtol=0,
                )
                offset = 0
                for segment in result.segments:
                    for index in range(segment.sample_count + 1):
                        expected = segment.position(index / segment.sample_count)
                        actual = result.path_array[offset + index]
                        self.assertLessEqual(math.hypot(actual[0] - expected.x, actual[1] - expected.y), 1e-7)
                        self.assertLessEqual(abs(math.atan2(math.sin(actual[2] - expected.yaw),
                                                           math.cos(actual[2] - expected.yaw))), 1e-7)
                    offset += segment.sample_count
                self.assertEqual(offset, len(result.path_array) - 1)
                self.assertFalse(core.CollisionChecker(self.costmap, False).validate_path(
                    result.path, self.request.footprint, 0.005,
                ).collision)

    def test_plan_and_revisions(self):
        config = cuda.CudaSeedConfig()
        self.assertEqual(config.validate(), [])
        self.assertEqual(config.max_planning_time_seconds, 20.0)
        self.assertEqual(config.max_evaluated_samples, 20000000)
        self.assertEqual(config.search_max_states, 1000000)
        result = self.planner.plan(self.request, config)
        self.assertIsInstance(result, core.PlannerResult)
        self.assertEqual(result.status, core.PlannerStatus.SUCCESS)
        self.assertTrue(result.matches_revisions(7, 8, 9))
        self.assertEqual(result.path_array.shape[1], 3)
        self.assertEqual(result.path_array.shape[0], len(result.directions_array))
        self.assertGreater(result.cuda.gpu_time_ms, 0)
        self.assertGreater(result.cuda.graph_replays, 0)
        self.assertEqual(result.cuda.batches, 1)
        self.assertFalse(result.cuda.systematic_search_used)
        self.assertEqual(result.cuda.device_id, 0)
        self.assertEqual(result.diagnostics.in_place_rotation_count, 0)
        self.assertTrue(self.planner.device_name)
        offset = 0
        self.assertGreater(len(result.segments), 0)
        self.assertLess(len(result.segments), len(result.path))
        for segment in result.segments:
            self.assertGreater(segment.sample_count, 0)
            for i in range(segment.sample_count + 1):
                t = i / segment.sample_count
                if segment.control_points:
                    points = np.array([(p.x, p.y) for p in segment.control_points])
                    weights = [math.comb(7, j) * t**j * (1-t)**(7-j) for j in range(8)]
                    x, y = np.asarray(weights) @ points
                    derivatives = 7 * np.diff(points, axis=0)
                    weights = [math.comb(6, j) * t**j * (1-t)**(6-j) for j in range(7)]
                    vx, vy = np.asarray(weights) @ derivatives
                    yaw = math.atan2(vy, vx) + (math.pi if segment.length < 0 else 0)
                else:
                    angle = t * (segment.rotation or segment.length * segment.curvature)
                    half = angle / 2
                    travel = t * segment.length * (math.sin(half) / half if half else 1)
                    x = segment.start.x + travel * math.cos(segment.start.yaw + half)
                    y = segment.start.y + travel * math.sin(segment.start.yaw + half)
                    yaw = segment.start.yaw + angle
                actual = result.path_array[offset + i]
                np.testing.assert_allclose(actual[:2], [x, y], atol=1e-10)
                self.assertLess(abs(math.atan2(math.sin(actual[2] - yaw), math.cos(actual[2] - yaw))), 1e-10)
            offset += segment.sample_count
        self.assertEqual(offset + 1, len(result.path))

    def test_invalid_and_cancelled(self):
        config = cuda.CudaSeedConfig()
        config.seeds_per_batch = 0
        self.assertTrue(config.validate())
        self.assertEqual(self.planner.plan(self.request, config).status, core.PlannerStatus.INVALID_REQUEST)
        token = core.CancellationToken()
        token.cancel()
        result = self.planner.plan(self.request, cuda.CudaSeedConfig(), token)
        self.assertEqual(result.status, core.PlannerStatus.CANCELLED)
        self.assertEqual(result.path_array.shape[0], 0)
        self.assertEqual(result.segments, [])
        self.assertGreater(result.diagnostics.total_time_ms, 0)
        with self.assertRaises(ValueError):
            cuda.CudaSeedPlanner(self.costmap, -1)

    def test_existing_api_uses_cuda_and_defaults(self):
        config = core.PlannerConfig()
        self.assertTrue(config.allow_in_place_rotation)
        self.assertFalse(config.allow_reverse)
        self.assertEqual(config.max_planning_time_seconds, 20.0)
        self.assertEqual(config.max_expanded_nodes, 20000000)
        # Both pre-existing Python constructors must retain their signatures.
        planners = [core.HybridAStar(self.costmap),
                    core.HybridAStar(np.zeros((100, 100), dtype=np.uint8), 0.05, 0., 0.)]
        for planner in planners:
            result = planner.plan(self.request, config)
            self.assertIsInstance(result, core.PlannerResult)
            self.assertEqual(result.status, core.PlannerStatus.SUCCESS)
            self.assertIn("CUDA", result.message)
            self.assertTrue(result.matches_revisions(7, 8, 9))
            self.assertGreater(result.diagnostics.collision_check_time_ms, 0)
            self.assertGreater(result.diagnostics.expanded_nodes, 0)
            self.assertEqual(result.diagnostics.in_place_rotation_count, 0)
            self.assertFalse(np.any(result.directions_array < 0))
            self.assertFalse(core.CollisionChecker(self.costmap, False).validate_path(
                result.path, self.request.footprint, 0.005).collision)
        config.max_expanded_nodes = 1
        limited = planners[0].plan(self.request, config)
        self.assertEqual(limited.status, core.PlannerStatus.MAX_NODES_EXCEEDED)
        self.assertEqual(limited.path_array.shape[0], 0)
        config.max_expanded_nodes = 1000000
        config.minimum_turning_radius = float("nan")
        invalid = planners[0].plan(self.request, config)
        self.assertEqual(invalid.status, core.PlannerStatus.INVALID_REQUEST)
        self.assertTrue(invalid.matches_revisions(7, 8, 9))
        config.minimum_turning_radius = 0.4
        config.allow_in_place_rotation = False
        self.assertEqual(planners[0].plan(self.request, config).status, core.PlannerStatus.SUCCESS)
        token = core.CancellationToken()
        token.cancel()
        self.assertEqual(planners[0].plan(self.request, config, token).status, core.PlannerStatus.CANCELLED)
        config.max_planning_time_seconds = 1e-12
        self.assertEqual(planners[0].plan(self.request, config).status, core.PlannerStatus.TIMEOUT)

    def test_systematic_recovery(self):
        cells = np.full((160, 200), 254, dtype=np.uint8)
        cells[20:40, 20:100] = 0
        cells[20:130, 80:100] = 0
        costmap = core.Costmap(cells, 0.05, 0., 0.)
        planner = cuda.CudaSeedPlanner(costmap)
        request = core.PlanRequest()
        request.start = core.Pose2D(1.5, 1.5, 0.)
        request.goal = core.Pose2D(4.5, 6., np.pi / 2)
        request.footprint = core.CircleFootprint(0.15)
        config = cuda.CudaSeedConfig()
        config.seeds_per_batch, config.max_batches = 4, 1
        config.enable_systematic_search = False
        self.assertEqual(planner.plan(request, config).status, core.PlannerStatus.NO_PATH)
        config.enable_systematic_search = True
        result = planner.plan(request, config)
        self.assertEqual(result.status, core.PlannerStatus.SUCCESS)
        self.assertTrue(result.cuda.systematic_search_used)
        self.assertGreater(result.cuda.search_gpu_time_ms, 0)
        self.assertGreater(result.cuda.search_expanded_states, 0)
        self.assertFalse(core.CollisionChecker(costmap, False).validate_path(
            result.path, request.footprint, 0.005).collision)

    def test_large_budget_recovers_payload_failure(self):
        # This fixture formerly needed large budgets. Improved collision
        # certification may solve it sooner; test genuine tiny resource limits.
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
        try:
            from cuda_success_rate import (
                config_like_public,
                independently_valid,
                make_task,
            )
        finally:
            sys.path.pop(0)
        costmap, request, _ = make_task(core, "rooms", "payload_54", 5, 20260905)
        planner = core.HybridAStar(costmap)
        limited = core.PlannerConfig()
        limited.max_expanded_nodes = 1
        self.assertEqual(planner.plan(request, limited).status, core.PlannerStatus.MAX_NODES_EXCEEDED)
        result = planner.plan(request, core.PlannerConfig())
        self.assertEqual(result.status, core.PlannerStatus.SUCCESS)
        self.assertTrue(independently_valid(core, costmap, request, result))

        advanced = cuda.CudaSeedPlanner(costmap)
        config = config_like_public(core, cuda, "full", 7, 20.0, 20000000, 1000000, 0.1)
        full_limit = config.search_max_states
        config.search_max_states = 16
        config.max_batches = 1
        config.seeds_per_batch = 4
        self.assertEqual(advanced.plan(request, config).status, core.PlannerStatus.MAX_NODES_EXCEEDED)
        config.search_max_states = full_limit
        recovered = advanced.plan(request, config)
        self.assertEqual(recovered.status, core.PlannerStatus.SUCCESS)
        self.assertGreater(recovered.cuda.search_discovered_states, 16)
        self.assertTrue(independently_valid(core, costmap, request, recovered))

    def test_missing_device_is_explicit(self):
        script = f"""
import sys
sys.path[:] = {sys.path!r}
import importlib
import numpy as np
core = importlib.import_module({core.__name__!r})
cuda = importlib.import_module({cuda.__name__!r})
for planner_type in (cuda.CudaSeedPlanner, core.HybridAStar):
    try:
        planner_type(core.Costmap(np.zeros((10, 10), dtype=np.uint8), 0.1, 0., 0.))
    except (RuntimeError, ValueError):
        pass
    else:
        raise AssertionError('CUDA silently succeeded without a visible device')
"""
        subprocess.run(
            # Keep editable-install import hooks; -S discards the .pth hook
            # that resolves the installed extension beside the source package.
            [sys.executable, "-c", script],
            env=dict(os.environ, CUDA_VISIBLE_DEVICES=""),
            check=True,
            timeout=15,
        )


unittest.main(argv=[sys.argv[0]])
