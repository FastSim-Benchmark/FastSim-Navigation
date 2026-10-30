"""Measure indexing and a one-cell map update separately from warm planning."""
import argparse
import importlib
import json
from pathlib import Path
import sys
import time
import numpy as np

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--build-dir", type=Path, required=True)
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args()
sys.path.insert(0, str(args.build_dir.resolve()))
core, cuda = importlib.import_module("_se2_planner"), importlib.import_module("_se2_cuda")
rows = []
for width, height, resolution in ((240, 200, .05), (1000, 1000, .004)):
    cells = np.zeros((height, width), dtype=np.uint8)
    planner = cuda.CudaSeedPlanner(core.Costmap(cells, resolution, 0., 0.))
    builds, updates = [], []
    for i in range(11):
        cells[height//2, width//2] = 254 if i % 2 else 0
        begin = time.perf_counter()
        costmap = core.Costmap(cells, resolution, 0., 0.)
        built = (time.perf_counter()-begin)*1000
        begin = time.perf_counter()
        planner.update_costmap(costmap)
        updated = (time.perf_counter()-begin)*1000
        if i:
            builds.append(built)
            updates.append(updated)
    rows.append(dict(width=width, height=height, resolution=resolution, map_build_ms=builds, update_ms=updates,
                     mean_map_build_ms=float(np.mean(builds)), mean_update_ms=float(np.mean(updates))))
args.output.write_text(json.dumps(dict(module=core.__file__, rows=rows), indent=2)+"\n")
print(json.dumps(rows, indent=2))
