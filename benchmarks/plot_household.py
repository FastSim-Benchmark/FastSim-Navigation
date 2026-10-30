"""Plot paired household paths and the exact robot footprint used in tests."""
import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Polygon

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--results", nargs="+", type=Path, required=True)
parser.add_argument("--footprint", type=Path, required=True)
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--cases", help="Comma-separated subset for a compact figure")
args = parser.parse_args()
datasets = [json.loads(p.read_text()) for p in args.results]
names = list(dict.fromkeys(r["name"] for d in datasets for r in d["rows"]))
if args.cases:
    names = args.cases.split(",")
fig, axes = plt.subplots(int(np.ceil((len(names)+1)/4)), 4, figsize=(18, 4.2*int(np.ceil((len(names)+1)/4))))
polygons = json.loads(args.footprint.read_text())["polygons"]
colors = ["#777777", "#0073bc", "#d75920", "#008764"]
for ax, name in zip(axes.flat, names):
    rows = [next((r for r in d["rows"] if r["name"] == name), None) for d in datasets]
    sample = next(r for r in rows if r)
    for x0, y0, x1, y1 in sample["boxes"]:
        ax.add_patch(Rectangle((x0, y0), x1-x0, y1-y0, color="#263747"))
    for d, row, color in zip(datasets, rows, colors):
        if not row:
            continue
        label = d["metadata"]["mode"]
        if row["status"] == "SUCCESS":
            poses = np.array(row["poses"])
            ax.plot(poses[:, 0], poses[:, 1], color=color, lw=1.7, label=f"{label}: {row['length']:.1f}m / {row['wall_ms']:.0f}ms")
            if d is datasets[-1]:
                for pose in poses[::max(1, len(poses)//7)]:
                    c, s = np.cos(pose[2]), np.sin(pose[2])
                    matrix = np.array([[c, -s], [s, c]])
                    for poly in polygons:
                        ax.add_patch(Polygon(np.array(poly) @ matrix.T + pose[:2], facecolor=color, edgecolor="none", alpha=.05))
        else:
            ax.plot([], [], color=color, label=f"{label}: {row['status']}")
    for pose, color in ((sample["start"], "#169d56"), (sample["goal"], "#c83336")):
        ax.arrow(*pose[:2], .65*np.cos(pose[2]), .65*np.sin(pose[2]), width=.055, color=color)
    ax.set(xlim=(0, 12), ylim=(0, 10), aspect="equal", title=name)
    ax.legend(loc="upper left", fontsize=6.7, framealpha=.9)
    ax.tick_params(labelsize=7)
ax = list(axes.flat)[len(names)]
for poly in polygons:
    ax.add_patch(Polygon(poly, facecolor="#0073bc", edgecolor="#003a5c", alpha=.18, lw=.4))
ax.arrow(0, 0, .7, 0, color="#c83336", width=.01)
ax.set(xlim=(-.65, .8), ylim=(-.65, .65), aspect="equal", title="Local G2 / 57 collision parts / carry pose", xlabel="x (m)", ylabel="y (m)")
for ax in list(axes.flat)[len(names)+1:]:
    ax.axis("off")
fig.suptitle("Static household navigation • actual G2 geometry • physical yaw limits • independent 5 mm path validation", fontsize=13)
fig.tight_layout(rect=(0, 0, 1, .97))
fig.savefig(args.output, dpi=155)
