"""Replay saved paths with a separately built, frozen CPU collision checker."""
import argparse
import importlib
import json
import math
from multiprocessing import get_context
from pathlib import Path
import sys

import numpy as np


def validate(task):
    build, footprint_file, row = task
    sys.path.insert(0, build)
    core = importlib.import_module("_se2_planner")
    asset = json.loads(Path(footprint_file).read_text())
    footprint = core.MultiPolygonFootprint([core.PolygonFootprint([core.Point2D(*p) for p in poly]) for poly in asset["polygons"]])
    resolution = row["resolution"]
    width, height = row.get("size", (12, 10))
    cells = np.zeros((round(height/resolution), round(width/resolution)), dtype=np.uint8)
    for x0, y0, x1, y1 in row["boxes"]:
        cells[math.floor(y0/resolution):math.ceil(y1/resolution), math.floor(x0/resolution):math.ceil(x1/resolution)] = 254
    costmap = core.Costmap(cells, resolution, 0., 0.)
    poses = np.array(row["poses"])
    path = [core.Pose2D(*p) for p in poses]
    collision = core.CollisionChecker(costmap).validate_path(path, footprint, .005).collision
    yaw = np.unwrap(poses[:, 2])
    endpoints = np.allclose(poses[0, :2], row["start"][:2], atol=1e-6) and np.allclose(poses[-1, :2], row["goal"][:2], atol=1e-6)
    yaw_end = abs((poses[-1, 2]-row["goal"][2]+math.pi) % (2*math.pi)-math.pi) < 2e-5
    valid = not collision and endpoints and yaw_end and yaw.min() >= -math.pi-2e-5 and yaw.max() <= math.pi+2e-5
    return dict(name=row["name"], seed=row["seed"], valid=bool(valid), poses=len(poses), validator=core.__file__)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-dir", required=True, type=Path)
    parser.add_argument("--footprint", required=True, type=Path)
    parser.add_argument("--results", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    assert 1 <= args.workers <= 20
    rows = json.loads(args.results.read_text())["rows"]
    tasks = [(str(args.build_dir.resolve()), str(args.footprint.resolve()), r) for r in rows if r["status"] == "SUCCESS"]
    with get_context("spawn").Pool(args.workers) as pool:
        checked = pool.map(validate, tasks)
    args.output.write_text(json.dumps(dict(results=str(args.results.resolve()), passed=sum(r["valid"] for r in checked), total=len(checked), rows=checked), indent=2)+"\n")
    assert all(r["valid"] for r in checked), checked
    print(f"Independent frozen checker: {len(checked)}/{len(checked)} passed")
