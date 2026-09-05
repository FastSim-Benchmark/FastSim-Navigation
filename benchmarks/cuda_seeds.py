"""Simulator-free CUDA seed benchmark with synthetic type-1e-sized inputs.

These inputs reproduce the motion mode and approximate scale, not the live
scene015 capture or G2 collision assembly. The original public API and advanced API use the same CUDA engine. Constructor/cold-plan/warm-plan timing is separate.
"""

from __future__ import annotations

import argparse
import importlib
import json
import math
import statistics
import sys
import time
from pathlib import Path

import numpy as np


def load_bindings(build_dir: Path | None):
    if build_dir is not None:
        sys.path.insert(0, str(build_dir.resolve()))
        return importlib.import_module("_se2_planner"), importlib.import_module("_se2_cuda")
    return importlib.import_module("fastsim_navigation"), importlib.import_module("fastsim_navigation.cuda")


def make_case(core, name: str):
    cells = np.zeros((160, 240), dtype=np.uint8)
    if name == "wall_gap":
        cells[:100, 100:103] = 254
        cells[125:, 100:103] = 254
    elif name == "two_walls":
        cells[78:, 145:148] = 254
        cells[:100, 85:88] = 254
    costmap = core.Costmap(cells, 0.05, -2.0, 0.0)
    request = core.PlanRequest()
    request.start = core.Pose2D(6.55486, 5.55, -math.pi)
    request.goal = core.Pose2D(0.656, 4.54, -math.pi / 2)
    request.map_revision = 1
    request.goal_revision = 2
    request.robot_revision = 3
    return costmap, request


def footprint(core, parts: int):
    def rectangle(x0, y0, x1, y1):
        return core.PolygonFootprint([
            core.Point2D(x0, y0), core.Point2D(x1, y0),
            core.Point2D(x1, y1), core.Point2D(x0, y1),
        ])

    polygons = [rectangle(-0.35, -0.27, 0.35, 0.27)]
    for i in range(parts - 1):
        x, y = -0.22 + (i % 5) * 0.09, -0.16 + ((i // 5) % 4) * 0.09
        polygons.append(rectangle(x - 0.04, y - 0.04, x + 0.04, y + 0.04))
    if parts > 1:
        # A carried assembly protrudes beyond the chassis; it must participate
        # in both translation and rotation checks, not just add GPU workload.
        polygons[-1] = rectangle(0.30, -0.08, 0.80, 0.08)
    return core.MultiPolygonFootprint(polygons)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-dir", type=Path)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--runs", type=int, default=10)
    parser.add_argument("--public-api", action="store_true", help="Also time the established HybridAStar API on CUDA")
    parser.add_argument("--public-timeout", type=float, default=2.0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.runs < 1 or not math.isfinite(args.public_timeout) or args.public_timeout <= 0:
        parser.error("runs and public-timeout must be positive")
    core, cuda = load_bindings(args.build_dir)
    output = {"core_module": core.__file__, "cuda_module": cuda.__file__, "runs": args.runs, "cases": []}
    for name in ("empty", "wall_gap", "two_walls"):
        for parts in (1, 54):
            costmap, request = make_case(core, name)
            request.footprint = footprint(core, parts)
            config = cuda.CudaSeedConfig()
            config.max_planning_time_seconds = 2.0
            start = time.perf_counter()
            planner = cuda.CudaSeedPlanner(costmap, args.device)
            constructor_ms = (time.perf_counter() - start) * 1000
            output["device"] = planner.device_name
            output["device_id"] = planner.device_id
            rows = []
            for _ in range(args.runs + 1):
                start = time.perf_counter()
                result = planner.plan(request, config)
                wall_ms = (time.perf_counter() - start) * 1000
                if result.status == core.PlannerStatus.SUCCESS:
                    assert not core.CollisionChecker(costmap, False).validate_path(
                        result.path, request.footprint, 0.005
                    ).collision
                    assert result.matches_revisions(1, 2, 3)
                rows.append({
                    "status": str(result.status), "message": result.message,
                    "wall_ms": wall_ms, "gpu_ms": result.cuda.gpu_time_ms,
                    "cpu_seed_ms": result.cuda.seed_generation_time_ms,
                    "cpu_validation_ms": result.cuda.validation_time_ms,
                    "batches": result.cuda.batches,
                    "seeds": result.cuda.seeds_evaluated,
                    "graph_replays": result.cuda.graph_replays,
                    "rotation_radians": result.cuda.in_place_rotation_radians,
                    "path_length_m": result.diagnostics.path_length,
                })
            warm = sorted(row["wall_ms"] for row in rows[1:])
            entry = {
                "case": name, "footprint_components": parts, "constructor_ms": constructor_ms,
                "cold": rows[0], "warm_median_ms": statistics.median(warm),
                "warm_p95_ms": warm[math.ceil(0.95 * len(warm)) - 1],
                "successes": sum(row["status"] == "PlannerStatus.SUCCESS" for row in rows),
                "samples": rows,
            }
            if args.public_api:
                public_config = core.PlannerConfig()
                public_config.allow_in_place_rotation = True
                public_config.allow_reverse = False
                public_config.position_tolerance = 0.025
                public_config.yaw_tolerance = 0.05
                public_config.max_planning_time_seconds = args.public_timeout
                public_planner = core.HybridAStar(costmap)
                start = time.perf_counter()
                result = public_planner.plan(request, public_config)
                public_wall_ms = (time.perf_counter() - start) * 1000
                if result.status == core.PlannerStatus.SUCCESS:
                    assert not core.CollisionChecker(costmap, False).validate_path(
                        result.path, request.footprint, 0.005
                    ).collision
                    assert result.matches_revisions(1, 2, 3)
                entry["public_api_cuda"] = {
                    "status": str(result.status), "wall_ms": public_wall_ms,
                    "expanded_nodes": result.diagnostics.expanded_nodes,
                    "collision_ms": result.diagnostics.collision_check_time_ms,
                }
            output["cases"].append(entry)
            print(json.dumps({k: v for k, v in entry.items() if k not in ("samples", "cold")}), flush=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
