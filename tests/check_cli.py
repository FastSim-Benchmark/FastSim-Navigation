"""Verify the established CLI and serialized result contract against CUDA."""

import argparse
import json
import subprocess
import tempfile
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--cli", type=Path, required=True)
options = parser.parse_args()
with tempfile.TemporaryDirectory(prefix="navigation-cli-") as temporary:
    root = Path(temporary)
    (root / "map.csv").write_text((",".join(["0"] * 40) + "\n") * 40, encoding="utf-8")
    command = [str(options.cli.resolve()), "--map", "map.csv", "--resolution", "0.1",
               "--start", "1", "1", "0", "--goal", "3", "3", "1",
               "--radius", "0.15", "--max-time", "5", "--forward-only", "--allow-rotation",
               "--angle-bins", "72", "--no-smoothing"]
    completed = subprocess.run(command, cwd=root, check=True, capture_output=True, text=True, timeout=20)
    assert "CUDA" in completed.stdout
    result = json.loads((root / "result.json").read_text())
    assert set(result) == {"status", "message", "revisions", "goal_index", "diagnostics", "path", "segments"}
    assert result["goal_index"] == 0
    assert sum(segment["sample_count"] for segment in result["segments"]) + 1 == len(result["path"])
    assert result["status"] == "SUCCESS"
    assert result["diagnostics"]["in_place_rotation_count"] == 0
    assert all(pose["direction"] == 1 for pose in result["path"])
    assert set(result["path"][0]) == {"x", "y", "yaw", "direction"}
    assert result["path"][-1]["x"] == 3 and result["path"][-1]["y"] == 3
    assert (root / "path.csv").read_text().startswith("x,y,yaw,direction\n")
    assert "<svg" in (root / "plan.svg").read_text()
    limited = subprocess.run(command + ["--max-nodes", "1"], cwd=root,
                             capture_output=True, text=True, timeout=20, check=False)
    assert limited.returncode == 1
    result = json.loads((root / "result.json").read_text())
    assert result["status"] == "MAX_NODES_EXCEEDED" and result["path"] == []
print("CLI arguments, CUDA execution, rejection, CSV/JSON/SVG contracts passed")
