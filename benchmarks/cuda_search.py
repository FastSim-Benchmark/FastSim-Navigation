"""Measure recovery from deliberately poor seeds on independent synthetic maps.

Four seeds in one batch isolate the systematic-search phase. This is not a
statistical success-rate study or a measurement of a live FastSim scene.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import time
from pathlib import Path

import numpy as np
from cuda_seeds import footprint, load_bindings


def make_case(core, name: str, components: int):
    cells = np.full((160, 200), 254, dtype=np.uint8)
    request = core.PlanRequest()
    request.map_revision, request.goal_revision, request.robot_revision = 1, 2, 3
    if name == "zigzag":
        cells[:] = 0
        for index, x in enumerate((40, 70, 100, 130, 160)):
            if index % 2:
                cells[:130, x:x + 2] = 254
            else:
                cells[30:, x:x + 2] = 254
        request.start = core.Pose2D(1.0, 4.0, 0.0)
        request.goal = core.Pose2D(9.0, 4.0, 0.0)
    else:
        cells[20:40, 20:100] = 0
        cells[20:130, 80:100] = 0
        request.start = core.Pose2D(1.5, 1.5, 0.0)
        request.goal = core.Pose2D(4.5, 6.0, math.pi / 2)
        if components > 1:
            request.goal = core.Pose2D(4.35, 5.5, math.pi / 2)
    request.footprint = core.CircleFootprint(0.15) if components == 1 else footprint(core, components)
    return core.Costmap(cells, 0.05, 0.0, 0.0), request


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-dir", type=Path)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--runs", type=int, default=10)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("runs must be positive")
    core, cuda = load_bindings(args.build_dir)
    report = {"runs": args.runs, "seed_budget": "4 seeds / 1 batch", "cases": []}
    for name, components in (("corner", 1), ("corner", 2), ("corner", 54), ("zigzag", 1)):
        costmap, request = make_case(core, name, components)
        start = time.perf_counter()
        planner = cuda.CudaSeedPlanner(costmap, args.device)
        constructor_ms = (time.perf_counter() - start) * 1000
        report["device"] = planner.device_name
        config = cuda.CudaSeedConfig()
        config.seeds_per_batch = 4
        config.max_batches = 1
        config.max_planning_time_seconds = 2.0
        config.max_evaluated_samples = 1000000
        config.enable_systematic_search = False
        baseline = planner.plan(request, config)
        assert baseline.status == core.PlannerStatus.NO_PATH, baseline.message
        config.enable_systematic_search = True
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
                assert not np.any(result.directions_array < 0)
            rows.append({
                "status": str(result.status), "message": result.message,
                "wall_ms": wall_ms, "search_gpu_ms": result.cuda.search_gpu_time_ms,
                "search_ms": result.cuda.systematic_search_time_ms,
                "search_batches": result.cuda.search_batches,
                "states": result.cuda.search_expanded_states,
                "evaluated_poses": result.diagnostics.expanded_nodes,
                "heuristic_cache_hit": result.cuda.search_heuristic_cache_hit,
            })
        warm = sorted(row["wall_ms"] for row in rows[1:])
        entry = {
            "case": name, "components": components, "constructor_ms": constructor_ms,
            "seed_only_status": str(baseline.status), "first_search": rows[0],
            "warm_median_ms": statistics.median(warm),
            "warm_p95_ms": warm[math.ceil(0.95 * len(warm)) - 1],
            "successes": sum(row["status"] == "PlannerStatus.SUCCESS" for row in rows),
            "samples": rows,
        }
        report["cases"].append(entry)
        print(json.dumps({k: v for k, v in entry.items() if k != "samples"}), flush=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
