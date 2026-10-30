"""Render every paired run, including all seeds and failures, as its own image."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import html
import json
from pathlib import Path
import zipfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from matplotlib.patches import Rectangle
import numpy as np

FAMILIES = {"open": "开放空间", "furniture": "家具绕行", "two_rooms": "两房间通行",
            "four_rooms": "四房间通行", "staggered": "交错隔墙", "narrow_door": "窄门通行"}
plt.rcParams.update({"font.family": "Noto Sans CJK JP", "axes.unicode_minus": False})
COLORS = ("#797e83", "#087eae")


def label(row):
    return f"{row['wall_ms']:.0f} ms · {row['length']:.2f} m" if row["status"] == "SUCCESS" else f"{row['status']} · {row['wall_ms']:.0f} ms"


def draw(ax, pair, polygons, compact=False):
    index, baseline, optimized = pair
    for x0, y0, x1, y1 in optimized["boxes"]:
        ax.add_patch(Rectangle((x0, y0), x1-x0, y1-y0, facecolor="#263747", zorder=1))
    for row, color, name in zip((baseline, optimized), COLORS, ("原版", "优化版")):
        if row["status"] == "SUCCESS":
            poses = np.asarray(row["poses"])
            if name == "优化版":
                outlines = []
                for pose in poses[::max(1, len(poses)//6)]:
                    c, s = np.cos(pose[2]), np.sin(pose[2])
                    rotation = np.array([[c, -s], [s, c]])
                    outlines.extend(poly @ rotation.T + pose[:2] for poly in polygons)
                ax.add_collection(PolyCollection(outlines, facecolor=color, edgecolor="none", alpha=.06, zorder=2))
            ax.plot(poses[:, 0], poses[:, 1], color=color, linewidth=2 if compact else 2.4,
                    linestyle="--" if name == "原版" else "-", label=f"{name}  {label(row)}", zorder=3 if name == "原版" else 4)
        else:
            ax.plot([], [], color=color, linestyle="--" if name == "原版" else "-", label=f"{name}  {label(row)}")
    for pose, color, marker in ((optimized["start"], "#128948", "起点"), (optimized["goal"], "#ce3941", "终点")):
        ax.scatter(pose[0], pose[1], s=28, facecolor="white", edgecolor=color, zorder=6)
        ax.arrow(*pose[:2], .65*np.cos(pose[2]), .65*np.sin(pose[2]), width=.047,
                 head_width=.18, color=color, length_includes_head=True, zorder=7)
        if not compact:
            ax.annotate(marker, pose[:2], xytext=(7, -14), textcoords="offset points", color=color, fontsize=10, zorder=8)
    ax.set(xlim=(0, 12), ylim=(0, 10), aspect="equal")
    ax.set_title(f"{index:02d}/72  {FAMILIES[optimized['family']]} · 场景 {optimized['name'].rsplit('_',1)[1]} · seed {optimized['seed']}", fontsize=13 if compact else 16, pad=12)
    ax.legend(loc="upper left", fontsize=8.5 if compact else 10.5, framealpha=.96)
    ax.tick_params(labelsize=9)
    ax.set_xlabel("x / m", fontsize=9)
    ax.set_ylabel("y / m", fontsize=9)
    ax.set_facecolor("#fbfcfd")


def render_one(task):
    pair, polygons, output = task
    index, _, row = pair
    fig, ax = plt.subplots(figsize=(8.6, 8.1))
    draw(ax, pair, polygons)
    fig.text(.5, .024, "本地 G2 · 全部 57 个碰撞部件 · 相同 2 秒预算 · 同一随机种子配对", ha="center", fontsize=10, color="#516371")
    fig.subplots_adjust(top=.91, bottom=.105, left=.095, right=.975)
    name = f"{index:02d}_{row['name']}_seed_{row['seed']}.png"
    fig.savefig(Path(output)/"runs"/name, dpi=160, facecolor="white")
    plt.close(fig)
    return name


def render_sheet(task):
    family, pairs, polygons, output = task
    fig, axes = plt.subplots(4, 3, figsize=(18, 23))
    for ax, pair in zip(axes.flat, pairs):
        draw(ax, pair, polygons, compact=True)
    fig.suptitle(f"{FAMILIES[family]} · 4 个场景 × 3 个随机种子 = 12 次测试", fontsize=23, y=.992)
    fig.text(.5, .005, "灰色虚线：原版   蓝色实线：优化版   绿色箭头：起点   红色箭头：终点   超时结果不绘制虚构路径", ha="center", fontsize=12)
    fig.tight_layout(rect=(0, .02, 1, .977), h_pad=2.3, w_pad=1.6)
    name = f"overview_{family}.png"
    fig.savefig(Path(output)/name, dpi=150, facecolor="white")
    plt.close(fig)
    return name


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--optimized", type=Path, required=True)
    parser.add_argument("--footprint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    assert 1 <= args.workers <= 20
    baseline = json.loads(args.baseline.read_text())["rows"]
    optimized = json.loads(args.optimized.read_text())["rows"]
    base = {(r["name"], r["seed"]): r for r in baseline}
    assert len(base) == len(optimized) == len({(r["name"], r["seed"]) for r in optimized}) == 72
    assert set(base) == {(r["name"], r["seed"]) for r in optimized}
    pairs = [(i, base[r["name"], r["seed"]], r) for i, r in enumerate(optimized, 1)]
    for _, a, b in pairs:
        assert a["start"] == b["start"] and a["goal"] == b["goal"] and a["boxes"] == b["boxes"]
    polygons = [np.asarray(poly) for poly in json.loads(args.footprint.read_text())["polygons"]]
    (args.output/"runs").mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        names = list(pool.map(render_one, [(pair, polygons, args.output) for pair in pairs]))
        print(f"Rendered {len(names)} individual paired images", flush=True)
        sheets = list(pool.map(render_sheet, [(family, [p for p in pairs if p[2]["family"] == family], polygons, args.output) for family in FAMILIES]))
    records = [dict(index=i, name=b["name"], seed=b["seed"], family=b["family"], family_name=FAMILIES[b["family"]], image="runs/"+filename,
                    baseline=label(a), optimized=label(b), failed=b["status"] != "SUCCESS") for (i, a, b), filename in zip(pairs, names)]
    cards = "\n".join(f'<button class="card" data-index="{r["index"]-1}"><img loading="lazy" src="{r["image"]}" alt="第{r["index"]}张"><span><b>{r["index"]:02d} · {r["family_name"]} · seed {r["seed"]}</b><small>{html.escape(r["name"])}<br>原版 {r["baseline"]}<br>优化 {r["optimized"]}</small></span></button>' for r in records)
    options = "".join(f'<option value="{key}">{value}（12 张）</option>' for key, value in FAMILIES.items())
    document = r'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>72 次导航测试 · 完整逐次对比</title>
<style>*{box-sizing:border-box}body{margin:0;background:#eef3f6;color:#203442;font:16px/1.6 system-ui,sans-serif}header{position:sticky;top:0;background:#fffffff2;padding:18px 4vw;border-bottom:1px solid #d6e0e6;z-index:2;backdrop-filter:blur(10px)}h1{margin:0;font-size:26px}p{margin:4px 0 14px;color:#526471}.controls{display:flex;gap:12px;align-items:center;flex-wrap:wrap}select,input{font:inherit;padding:8px 12px;border:1px solid #b8cad5;border-radius:6px;background:white}#grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(330px,1fr));gap:20px;padding:24px 4vw}.card{display:block;border:1px solid #d6e0e6;background:white;text-align:left;border-radius:10px;overflow:hidden;padding:0;cursor:zoom-in;color:inherit;font:inherit;box-shadow:0 3px 10px #1b3b5010}.card:hover{border-color:#087eae}.card img{width:100%;display:block;aspect-ratio:8.6/8.1;object-fit:contain}.card span{display:block;padding:0 16px 16px}.card small{display:block;color:#526471}.card[hidden]{display:none}dialog{border:0;border-radius:10px;padding:12px;max-width:96vw;max-height:96vh;background:#fff}dialog::backdrop{background:#122332d9}.toolbar{display:flex;align-items:center;gap:12px;justify-content:space-between}.toolbar button,.toolbar a{font:inherit;padding:6px 12px;cursor:pointer}#large{display:block;width:auto;height:auto;max-width:92vw;max-height:80vh;margin:auto}#count{font-weight:650;color:#087eae}footer{padding:20px 4vw 40px;color:#526471}</style>
<header><h1>72 次导航测试 · 完整逐次对比</h1><p>24 个场景 × 随机种子 7 / 19 / 41。每张图对应一次真实测试，灰线为原版，蓝线为优化版。点击图片放大，方向键切换。</p><div class="controls"><select id="family"><option value="">全部场景（72 张）</option>OPTIONS</select><input id="search" placeholder="搜索场景名或 seed"><label><input id="failed" type="checkbox">只看优化版超时</label><span id="count">72 / 72 张</span></div></header>
<main id="grid">CARDS</main><footer>本地 G2 全部 57 个碰撞部件，固定导航姿态；两版使用相同地图、起终点与 2 秒规划预算。时间为串行热启动规划时间。失败结果仅显示状态，不虚构路径。图像来源：已保存的原始测试记录，无需重新运行规划器。</footer>
<dialog id="viewer"><div class="toolbar"><button id="prev">← 上一张</button><b id="caption"></b><a id="download" download>原图</a><button id="next">下一张 →</button><button id="close">关闭 ×</button></div><img id="large"></dialog>
<script>const rows=RECORDS;const cards=[...document.querySelectorAll('.card')];const family=document.querySelector('#family'),search=document.querySelector('#search'),failed=document.querySelector('#failed'),viewer=document.querySelector('#viewer');let visible=rows.map((_,i)=>i),current=0;function filter(){const q=search.value.toLowerCase();visible=[];rows.forEach((r,i)=>{const yes=(!family.value||r.family===family.value)&&(!failed.checked||r.failed)&&(!q||(`${r.name} ${r.seed} ${r.family_name}`).toLowerCase().includes(q));cards[i].hidden=!yes;if(yes)visible.push(i)});document.querySelector('#count').textContent=`${visible.length} / 72 张`;}function show(i){current=i;const r=rows[i];document.querySelector('#large').src=r.image;document.querySelector('#large').alt=`${r.index}/72 ${r.name} seed ${r.seed}`;document.querySelector('#caption').textContent=`${r.index}/72 · ${r.name} · seed ${r.seed}`;document.querySelector('#download').href=r.image;if(!viewer.open)viewer.showModal();}function step(d){if(visible.length)show(visible[(visible.indexOf(current)+d+visible.length)%visible.length])}cards.forEach((c,i)=>c.onclick=()=>show(i));family.onchange=filter;search.oninput=filter;failed.onchange=filter;document.querySelector('#prev').onclick=()=>step(-1);document.querySelector('#next').onclick=()=>step(1);document.querySelector('#close').onclick=()=>viewer.close();document.addEventListener('keydown',e=>{if(!viewer.open)return;if(e.key==='ArrowLeft'){e.preventDefault();step(-1)}if(e.key==='ArrowRight'){e.preventDefault();step(1)}});</script></html>'''
    document = document.replace("OPTIONS", options).replace("CARDS", cards).replace("RECORDS", json.dumps(records, ensure_ascii=False))
    (args.output/"index.html").write_text(document)
    manifest = dict(total=72, scenes=24, seeds=[7, 19, 41], runs=records, overview=sheets,
                    source_sha256={str(p.resolve()): hashlib.sha256(p.read_bytes()).hexdigest() for p in (args.baseline, args.optimized, args.footprint)})
    (args.output/"manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2)+"\n")
    assert len(list((args.output/"runs").glob("*.png"))) == 72
    with zipfile.ZipFile(args.output.with_suffix(".zip"), "w", zipfile.ZIP_DEFLATED) as bundle:
        for path in sorted(args.output.rglob("*")):
            if path.is_file():
                bundle.write(path, arcname=str(Path(args.output.name)/path.relative_to(args.output)))
    print(f"Gallery: {args.output/'index.html'}\nZIP: {args.output.with_suffix('.zip')}", flush=True)


if __name__ == "__main__":
    main()
