"""Paired success-rate evaluation on reproducible, known-feasible synthetic tasks.

The reference route is constructed without the planner and CPU-validated before
each task enters the denominator. Repetitions with different planner seeds are
reported separately from distinct tasks. This measures this generator's task
distribution, not success probability in a live FastSim scene.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
import time
from collections import Counter
from itertools import pairwise
from pathlib import Path

import numpy as np
from cuda_seeds import footprint, load_bindings

FAMILIES = ("clutter", "dogleg", "hairpin", "slalom", "narrow", "rooms")
ROBOTS = ("circle", "chassis", "payload_54")


def wrap(angle):
    return (angle + math.pi) % (2 * math.pi) - math.pi


def shape(core, robot, scale):
    if robot == "circle":
        return core.CircleFootprint(0.15 * scale), [], 0.15 * scale
    assembly = footprint(core, 54 if robot == "payload_54" else 1)
    polygons = [core.PolygonFootprint([
        core.Point2D(p.x * scale, p.y * scale) for p in polygon.points
    ]) for polygon in assembly.polygons]
    rectangles = [np.array([-0.35, -0.27, 0.35, 0.27]) * scale]
    if robot == "payload_54":
        rectangles.append(np.array([0.30, -0.08, 0.80, 0.08]) * scale)
    radius = max(math.hypot(p.x, p.y) for polygon in polygons for p in polygon.points)
    return core.MultiPolygonFootprint(polygons), rectangles, radius


def reference_route(points, start_yaw, goal_yaw):
    route = [(points[0, 0], points[0, 1], start_yaw)]
    for a, b in pairwise(points):
        yaw = math.atan2(b[1] - a[1], b[0] - a[0])
        route.extend([(a[0], a[1], yaw), (b[0], b[1], yaw)])
    route.append((points[-1, 0], points[-1, 1], goal_yaw))
    return np.asarray(route)


def swept_free_mask(route, width, height, origin, resolution, radius, rectangles, clearance):
    """Carve a conservative superset of a known route, using NumPy geometry.

    Rectangle union equals the supplied footprint's union; extra payload parts
    are contained by its chassis. Half-cell diagonal and interpolation padding
    keep every touched cell free. Independent native checking is still required.
    """
    free = np.zeros((height, width), dtype=bool)
    step = 0.02
    padding = clearance + resolution / math.sqrt(2) + step / 2
    bound = radius + padding * math.sqrt(2)
    for a, b in pairwise(route):
        delta = b - a
        delta[2] = wrap(delta[2])
        count = max(1, math.ceil((np.linalg.norm(delta[:2]) + radius * abs(delta[2])) / step))
        for t in np.linspace(0, 1, count + 1):
            x, y, yaw = a + delta * t
            lo = np.maximum(0, np.floor((np.array([x, y]) - bound - origin) / resolution).astype(int))
            hi = np.minimum([width, height], np.ceil((np.array([x, y]) + bound - origin) / resolution).astype(int))
            gx = origin[0] + (np.arange(lo[0], hi[0]) + 0.5) * resolution - x
            gy = origin[1] + (np.arange(lo[1], hi[1]) + 0.5) * resolution - y
            dx, dy = np.meshgrid(gx, gy)
            if not rectangles:
                mask = dx * dx + dy * dy <= (radius + padding) ** 2
            else:
                u, v = math.cos(yaw) * dx + math.sin(yaw) * dy, -math.sin(yaw) * dx + math.cos(yaw) * dy
                mask = np.zeros(dx.shape, dtype=bool)
                for x0, y0, x1, y1 in rectangles:
                    mask |= (u >= x0 - padding) & (u <= x1 + padding) & (v >= y0 - padding) & (v <= y1 + padding)
            free[lo[1]:hi[1], lo[0]:hi[0]] |= mask
    return free


def make_task(core, family, robot, variant, geometry_seed):
    rng = np.random.default_rng(np.random.SeedSequence([
        geometry_seed, FAMILIES.index(family), ROBOTS.index(robot), variant,
    ]))
    length, height = rng.uniform(3.0, 5.0), rng.uniform(2.2, 3.5)
    if family in ("clutter", "narrow"):
        points = np.array([(0, 0), (length + 2, 0)])
    elif family == "dogleg":
        points = np.array([(0, 0), (length, 0), (length, height), (length + 2.0, height)])
    elif family == "hairpin":
        points = np.array([(0, 0), (length, 0), (length, height), (0, height)])
    else:
        points = np.array([(0, 0), (2, 0), (2, height), (4, height), (4, 0), (6, 0), (6, height), (8, height)])
    angle = rng.uniform(-math.pi, math.pi)
    rotation = np.array([[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]])
    points = points @ rotation.T + rng.uniform(-0.15, 0.15, 2)
    route = reference_route(points, wrap(angle + rng.uniform(-math.pi, math.pi)),
                            wrap(angle + rng.uniform(-math.pi, math.pi)))
    scale = rng.uniform(0.85, 1.15)
    body, rectangles, radius = shape(core, robot, scale)
    resolution = (0.025, 0.05, 0.1)[variant % 3]
    clearance = rng.uniform(*{
        "clutter": (0.20, 0.50), "dogleg": (0.10, 0.30), "hairpin": (0.04, 0.18),
        "slalom": (0.06, 0.22), "narrow": (0.005, 0.045), "rooms": (0.04, 0.18),
    }[family])
    origin = np.floor((points.min(axis=0) - radius - 1.0) / resolution) * resolution
    width, height_cells = np.ceil((points.max(axis=0) + radius + 1.0 - origin) / resolution).astype(int)
    free = swept_free_mask(route, width, height_cells, origin, resolution, radius, rectangles, clearance)
    cells = np.full(free.shape, 254, dtype=np.uint8)
    if family == "clutter":
        cells[:] = 0
        for _ in range(60):
            x, y = rng.integers([0, 0], [width, height_cells])
            sx, sy = np.maximum(1, (rng.uniform(0.15, 0.9, 2) / resolution).astype(int))
            cells[y:y + sy, x:x + sx] = 254
    elif family == "rooms":
        gx, gy = np.meshgrid(origin[0] + (np.arange(width) + 0.5) * resolution,
                             origin[1] + (np.arange(height_cells) + 0.5) * resolution)
        # Parallel walls are cut by the guaranteed swept route at staggered heights.
        local_x = math.cos(angle) * (gx - points[0, 0]) + math.sin(angle) * (gy - points[0, 1])
        cells[:] = 0
        for x in (1.0, 3.0, 5.0, 7.0):
            cells[np.abs(local_x - x) < 0.10] = 254
    cells[free] = 0
    costmap = core.Costmap(cells, resolution, float(origin[0]), float(origin[1]))
    request = core.PlanRequest()
    request.start, request.goal = core.Pose2D(*route[0]), core.Pose2D(*route[-1])
    request.footprint = body
    request.map_revision, request.goal_revision, request.robot_revision = 1, 2, 3
    reference = [core.Pose2D(*pose) for pose in route]
    if core.CollisionChecker(costmap, False).validate_path(reference, body, 0.005).collision:
        raise AssertionError(f"Invalid reference fixture: {family}/{robot}/{variant}")
    # By construction reference segments are forward straight motion or rotation.
    metadata = {
        "id": f"{family}/{robot}/{variant}", "family": family, "robot": robot,
        "variant": variant, "resolution": resolution, "scale": scale, "carve_clearance": clearance,
        "shape": list(cells.shape), "origin": origin.tolist(),
        "map_sha256": hashlib.sha256(cells.tobytes()).hexdigest(),
        "reference_route": route.tolist(), "reference_cpu_step": 0.005,
    }
    return costmap, request, metadata


def config_like_public(core, cuda, mode, seed, seconds, work, states, xy):
    original, config = core.PlannerConfig(), cuda.CudaSeedConfig()
    for field in ("minimum_turning_radius", "allow_in_place_rotation", "allow_reverse", "allow_unknown",
                  "collision_check_step", "path_output_spacing", "cost_penalty", "reverse_penalty",
                  "non_straight_penalty", "direction_switch_penalty", "steering_change_penalty"):
        setattr(config, field, getattr(original, field))
    config.search_angle_bins = original.angle_bins
    config.cache_search_heuristic = original.cache_obstacle_heuristic
    config.max_planning_time_seconds = seconds
    config.max_evaluated_samples = work
    config.enable_systematic_search = mode == "full"
    config.random_seed = seed
    config.search_max_states, config.search_xy_resolution = states, xy
    return config


def independently_valid(core, costmap, request, result):
    if not result.matches_revisions(1, 2, 3) or len(result.path) < 2:
        return False
    poses = result.path_array
    directions = result.directions_array
    if len(poses) != len(directions) or np.any(directions < 0) or not np.isfinite(poses).all():
        return False
    for actual, expected in ((poses[0], request.start), (poses[-1], request.goal)):
        if math.hypot(actual[0] - expected.x, actual[1] - expected.y) > 1e-8 or abs(wrap(actual[2] - expected.yaw)) > 1e-8:
            return False
    delta = np.diff(poses, axis=0)
    distance = np.linalg.norm(delta[:, :2], axis=1)
    moving = distance > 1e-8
    angles = wrap(delta[:, 2])
    middle = poses[:-1, 2] + angles / 2
    forward = delta[:, 0] * np.cos(middle) + delta[:, 1] * np.sin(middle)
    sideways = -delta[:, 0] * np.sin(middle) + delta[:, 1] * np.cos(middle)
    if np.any(forward[moving] < -1e-8) or np.any(np.abs(sideways[moving]) > 1e-6):
        return False
    if np.any(2 * np.abs(np.sin(angles[moving] / 2)) / distance[moving] > 1 / 0.4 + 1e-5):
        return False
    return not core.CollisionChecker(costmap, False).validate_path(result.path, request.footprint, 0.005).collision


def summarize(rows):
    groups = {}
    for row in rows:
        for key in (row["mode"], row["mode"] + "/" + row["family"], row["mode"] + "/" + row["robot"],
                    row["mode"] + "/" + row["family"] + "/" + row["robot"]):
            groups.setdefault(key, []).append(row)
    summary = {}
    for key, group in groups.items():
        times = sorted(r["wall_ms"] for r in group)
        summary[key] = {
            "attempts": len(group), "distinct_tasks": len({r["id"] for r in group}),
            "successes": sum(r["valid_success"] for r in group),
            "success_rate": sum(r["valid_success"] for r in group) / len(group),
            "statuses": dict(Counter(r["status"] for r in group)),
            "median_ms_all_attempts": statistics.median(times),
            "p95_ms_all_attempts": times[math.ceil(len(times) * 0.95) - 1],
        }
    return summary


def negative_controls(core, cuda, variants, geometry_seed, seconds, work, states, xy):
    """A boundary-to-boundary wall separates two valid endpoint poses.

    Every tested footprint contains its reference point, so crossing this wall
    is impossible. These controls never enter the known-feasible denominator.
    """
    rows = []
    for robot in ROBOTS:
        for variant in range(variants):
            rng = np.random.default_rng(np.random.SeedSequence([geometry_seed, 99, ROBOTS.index(robot), variant]))
            body, _, _ = shape(core, robot, rng.uniform(0.85, 1.15))
            cells = np.zeros((160, 240), dtype=np.uint8)
            cells[:, 115:125] = 254
            costmap = core.Costmap(cells, 0.05, 0.0, 0.0)
            request = core.PlanRequest()
            request.start = core.Pose2D(2.0, rng.uniform(1.5, 6.5), rng.uniform(-math.pi, math.pi))
            request.goal = core.Pose2D(10.0, rng.uniform(1.5, 6.5), rng.uniform(-math.pi, math.pi))
            request.footprint = body
            checker = core.CollisionChecker(costmap, False)
            if checker.check(request.start, body).collision or checker.check(request.goal, body).collision:
                raise AssertionError("Negative control has an invalid endpoint")
            planner = cuda.CudaSeedPlanner(costmap)
            config = config_like_public(core, cuda, "full", 7, seconds, work, states, xy)
            result = planner.plan(request, config)
            if result.status == core.PlannerStatus.SUCCESS or len(result.path):
                raise AssertionError("Planner crossed a separating wall")
            row = {"robot": robot, "variant": variant, "status": str(result.status), "message": result.message}
            rows.append(row)
            print(json.dumps({"negative_control": row}), flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-dir", type=Path)
    parser.add_argument("--geometry-seed", type=int, default=20260905)
    parser.add_argument("--variants", type=int, default=10)
    parser.add_argument("--families", nargs="+", choices=FAMILIES, default=list(FAMILIES))
    parser.add_argument("--robots", nargs="+", choices=ROBOTS, default=list(ROBOTS))
    parser.add_argument("--case-ids", nargs="+", help="Optional exact IDs to reproduce selected failures")
    parser.add_argument("--planner-seeds", nargs="+", type=int, default=[7])
    parser.add_argument("--modes", nargs="+", choices=("seed_only", "full"), default=["seed_only", "full"])
    parser.add_argument("--seconds", type=float, help="Defaults to PlannerConfig's time budget")
    parser.add_argument("--work", type=int, help="Defaults to PlannerConfig's pose-work budget")
    parser.add_argument("--states", type=int, help="Defaults to CudaSeedConfig's record limit")
    parser.add_argument("--xy", type=float, default=0.1)
    parser.add_argument("--negative-controls", type=int, default=0, help="Additional infeasible controls per robot")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.variants < 1 or args.negative_controls < 0:
        parser.error("variants must be positive and negative-controls nonnegative")
    available_ids = {f"{family}/{robot}/{variant}" for family in args.families
                     for robot in args.robots for variant in range(args.variants)}
    if args.case_ids and not set(args.case_ids).issubset(available_ids):
        parser.error("case-ids must belong to the selected families, robots and variant range")
    core, cuda = load_bindings(args.build_dir)
    if args.seconds is None:
        args.seconds = core.PlannerConfig().max_planning_time_seconds
    if args.work is None:
        args.work = core.PlannerConfig().max_expanded_nodes
    if args.states is None:
        args.states = cuda.CudaSeedConfig().search_max_states
    report = {"settings": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
              "core_module": core.__file__, "cuda_module": cuda.__file__,
              "numpy_version": np.__version__, "tasks": [], "rows": []}
    started = time.perf_counter()
    for family in args.families:
        for robot in args.robots:
            for variant in range(args.variants):
                task_id = f"{family}/{robot}/{variant}"
                if args.case_ids and task_id not in args.case_ids:
                    continue
                costmap, request, metadata = make_task(core, family, robot, variant, args.geometry_seed)
                report["tasks"].append(metadata)
                for seed in args.planner_seeds:
                    for mode in args.modes:
                        config = config_like_public(core, cuda, mode, seed, args.seconds, args.work, args.states, args.xy)
                        if config.validate():
                            raise ValueError(config.validate())
                        # Fresh per attempt: no prior mode's guide/heuristic cache or graph warmup.
                        planner = cuda.CudaSeedPlanner(costmap)
                        report["device"] = planner.device_name
                        tick = time.perf_counter()
                        result = planner.plan(request, config)
                        wall_ms = (time.perf_counter() - tick) * 1000
                        success = result.status == core.PlannerStatus.SUCCESS
                        valid = success and independently_valid(core, costmap, request, result)
                        if not success and len(result.path):
                            raise AssertionError("Failure returned a partial route")
                        row = {
                            "id": task_id, "family": family, "robot": robot, "mode": mode, "planner_seed": seed,
                            "status": str(result.status), "valid_success": valid, "invalid_success": success and not valid,
                            "message": result.message, "wall_ms": wall_ms,
                            "search_used": result.cuda.systematic_search_used,
                            "search_states": result.cuda.search_expanded_states,
                            "stored_states": result.cuda.search_discovered_states,
                            "poses": result.diagnostics.expanded_nodes,
                            "oversized": result.cuda.oversized_seeds,
                            "gpu_ms": result.cuda.gpu_time_ms, "path_length": result.diagnostics.path_length,
                        }
                        report["rows"].append(row)
                        print(json.dumps(row), flush=True)
                        del planner
                report["summary"] = summarize(report["rows"])
                report["elapsed_seconds"] = time.perf_counter() - started
                args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if args.negative_controls:
        report["negative_controls"] = negative_controls(
            core, cuda, args.negative_controls, args.geometry_seed, args.seconds, args.work, args.states, args.xy)
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["summary"], indent=2), flush=True)


if __name__ == "__main__":
    main()
