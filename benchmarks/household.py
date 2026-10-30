"""Paired static household navigation benchmark with an extracted local robot.

Run each implementation in a separate process. Never compare latency from
concurrent GPU processes. Cold construction/warmup and independent validation
are excluded from the measured planning call and reported separately.
"""
from __future__ import annotations

import argparse
import importlib
import json
import math
from pathlib import Path
import sys
import time

import numpy as np


def scenarios(resolution=0.05):
    result = []
    for family in ("open", "furniture", "two_rooms", "four_rooms", "staggered", "narrow_door"):
        for variant in range(4):
            boxes = [(0, 0, 12, .15), (0, 9.85, 12, 10), (0, 0, .15, 10), (11.85, 0, 12, 10)]
            start = [1.5, 1.5, [0, math.pi/2, -math.pi/2, math.pi][variant]]
            goal = [10.5, 8.5, [math.pi/2, 0, -math.pi/2, -math.pi][variant]]
            if family == "furniture":
                boxes += [(3, 2, 4.8, 3.2), (6.3, 5.4, 9.5, 6.5), (2, 6.5, 3, 8.8), (8.7, 1.5, 10.5, 2.8)]
            if family in ("two_rooms", "four_rooms", "narrow_door"):
                door = [2.25, 3.35, 6.4, 7.3][variant]
                width = [1.1, 1.3, 1.5, 1.8][variant] if family != "narrow_door" else 1.05
                boxes += [(5.9, 0, 6.1, door), (5.9, door+width, 6.1, 10)]
                if family == "narrow_door":
                    start, goal = [2, door+width/2, 0], [10, door+width/2, 0]
                else:
                    boxes += [(2.7, 3.6, 4.6, 4.5), (8, 4, 10.5, 5)]
            if family == "four_rooms":
                boxes += [(0, 5.9, 2, 6.1), (3.5, 5.9, 6, 6.1), (6.1, 5.9, 8.2, 6.1), (9.7, 5.9, 12, 6.1)]
                if variant % 2:
                    start, goal = [1.5, 8, -math.pi/2], [10.5, 1.5, math.pi/2]
            if family == "staggered":
                boxes += [(3.7, 0, 3.9, 6.6), (7.4, 3.2, 7.6, 10), (9, 4.7, 10.5, 6.2)]
                if variant % 2:
                    start, goal = goal, start
            cells = np.zeros((round(10/resolution), round(12/resolution)), dtype=np.uint8)
            for x0, y0, x1, y1 in boxes:
                cells[math.floor(y0/resolution):math.ceil(y1/resolution), math.floor(x0/resolution):math.ceil(x1/resolution)] = 254
            result.append(dict(name=f"{family}_{variant}", family=family, start=start, goal=goal, resolution=resolution, boxes=boxes, cells=cells))
    return result


def dense_scenarios():
    """4 mm map cells, 2 mm maximum collision rollout displacement."""
    result=[]
    for variant in range(2):
        resolution=.004
        boxes=[(0,0,4,.1),(0,3.9,4,4),(0,0,.1,4),(3.9,0,4,4)]
        start,goal=[.85,.85,0.],[3.15,3.15,math.pi/2]
        if variant:
            boxes.append((1.8,.7,2.15,2.2))
        cells=np.zeros((1000,1000),dtype=np.uint8)
        for x0,y0,x1,y1 in boxes:
            cells[math.floor(y0/resolution):math.ceil(y1/resolution),math.floor(x0/resolution):math.ceil(x1/resolution)]=254
        result.append(dict(name=f"dense_4mm_{variant}",family="dense",start=start,goal=goal,resolution=resolution,boxes=boxes,cells=cells,size=[4,4]))
    return result


def metrics(path):
    poses = np.array([[p.x, p.y, p.yaw] for p in path])
    delta = np.diff(poses, axis=0)
    lengths = np.linalg.norm(delta[:, :2], axis=1)
    angles = np.abs((delta[:, 2]+np.pi) % (2*np.pi)-np.pi)
    moving = lengths > 1e-7
    rotation = (~moving) & (angles > 1e-7)
    direction = np.sign(delta[:, 0]*np.cos(poses[:-1, 2])+delta[:, 1]*np.sin(poses[:-1, 2]))
    gears = direction[moving]
    return dict(length=float(lengths.sum()), yaw_travel=float(angles.sum()),
                rotation_episodes=int(np.count_nonzero(rotation & ~np.r_[False, rotation[:-1]])),
                gear_changes=int(np.count_nonzero(np.diff(gears))),
                motion_time_proxy_s=float(np.maximum(lengths/.5, angles/1.0).sum()), poses=poses.tolist())


def run(args):
    sys.path.insert(0, str(args.build_dir.resolve()))
    core, cuda = importlib.import_module("_se2_planner"), importlib.import_module("_se2_cuda")
    asset = json.loads(args.footprint.read_text())
    footprint = core.MultiPolygonFootprint([core.PolygonFootprint([core.Point2D(*p) for p in poly]) for poly in asset["polygons"]])
    config = cuda.CudaSeedConfig()
    config.allow_reverse = True
    config.non_straight_penalty = 1.05
    config.reverse_penalty = 2.0
    config.direction_switch_penalty = 2.0
    config.steering_change_penalty = .05
    config.max_planning_time_seconds = args.timeout
    config.max_evaluated_samples = 2000000
    if hasattr(config, "enable_guided_sampling"):
        config.enable_guided_sampling = args.mode != "baseline"
    if args.mode != "baseline":
        config.enable_guided_sampling = True
        if args.mode == "calibrated":
            config.in_place_rotation_penalty = .6
            config.non_straight_penalty = .1
            config.reverse_penalty = .25
            config.direction_switch_penalty = .2
    if args.guide_resolution is not None:
        config.guide_resolution = args.guide_resolution
    rows = []
    cases = dense_scenarios() if args.dense else scenarios()
    if args.pilot:
        cases = [c for c in cases if c["name"].endswith("_0") or c["name"] == "open_2"]
    if args.case:
        cases = [c for c in cases if c["name"] in args.case.split(",")]
    metadata = dict(mode=args.mode, module=core.__file__, footprint=str(args.footprint.resolve()), timeout=args.timeout,
                    settings={k: getattr(config, k) for k in dir(config) if not k.startswith("_") and not callable(getattr(config, k))},
                    note="2D geometric simulation, real G2 collision parts and authored pose; physical yaw [-pi, pi]; no dynamics execution")
    output = dict(metadata=metadata, rows=rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for case in cases:
        begin = time.perf_counter()
        costmap = core.Costmap(case["cells"], case["resolution"], 0., 0.)
        map_build_ms = (time.perf_counter()-begin)*1000
        begin = time.perf_counter()
        planner = cuda.CudaSeedPlanner(costmap, 0)
        constructor_ms = (time.perf_counter()-begin)*1000
        request = core.PlanRequest()
        request.start, request.goal = core.Pose2D(*case["start"]), core.Pose2D(*case["goal"])
        request.footprint = footprint
        request.yaw_bounds = [-math.pi, math.pi]
        checker = core.CollisionChecker(costmap, False)
        assert not checker.check(request.start, footprint).collision, case["name"]+" start collision"
        assert not checker.check(request.goal, footprint).collision, case["name"]+" goal collision"
        config.random_seed = 7
        begin = time.perf_counter()
        planner.plan(request, config)
        cold_ms = (time.perf_counter()-begin)*1000
        for seed in args.seeds:
            config.random_seed = seed
            begin = time.perf_counter()
            result = planner.plan(request, config)
            wall_ms = (time.perf_counter()-begin)*1000
            row = {k: v for k, v in case.items() if k != "cells"}
            row.update(seed=seed, status=result.status.name, wall_ms=wall_ms, constructor_ms=constructor_ms, cold_ms=cold_ms, map_build_ms=map_build_ms)
            for prefix, obj in (("diag", result.diagnostics), ("cuda", result.cuda)):
                row[prefix] = {k: getattr(obj, k) for k in dir(obj) if not k.startswith("_") and not callable(getattr(obj, k))}
            if result.status == core.PlannerStatus.SUCCESS:
                begin = time.perf_counter()
                row.update(metrics(result.path))
                collision = checker.validate_path(result.path, footprint, .005).collision
                yaw = np.unwrap(np.array(row["poses"])[:, 2])
                row["valid"] = not collision and float(yaw.min()) >= -math.pi-2e-5 and float(yaw.max()) <= math.pi+2e-5
                row["validation_ms"] = (time.perf_counter()-begin)*1000
                assert row["valid"], f"Invalid returned path: {case['name']} seed {seed}"
            rows.append(row)
            args.output.write_text(json.dumps(output, indent=2)+"\n")
            print(f"{args.mode} {case['name']} seed={seed} {row['status']} {wall_ms:.1f}ms length={row.get('length',0):.2f}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-dir", type=Path, required=True)
    parser.add_argument("--footprint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mode", choices=("baseline", "guided", "calibrated"), required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[7])
    parser.add_argument("--timeout", type=float, default=2.)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--dense", action="store_true")
    parser.add_argument("--case")
    parser.add_argument("--guide-resolution", type=float)
    run(parser.parse_args())
