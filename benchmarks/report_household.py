"""Summarize paired runs without treating failed paths as zero-length paths."""
import argparse
import html
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--baseline", type=Path, required=True)
parser.add_argument("--optimized", type=Path, required=True)
parser.add_argument("--validation", type=Path, required=True)
parser.add_argument("--dense-baseline", type=Path, required=True)
parser.add_argument("--dense-optimized", type=Path, required=True)
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args()
baseline = json.loads(args.baseline.read_text())["rows"]
optimized_data = json.loads(args.optimized.read_text())
optimized = optimized_data["rows"]
validation = json.loads(args.validation.read_text())
assert Path(validation["results"]).resolve() == args.optimized.resolve()
assert validation["passed"] == validation["total"] == sum(r["status"] == "SUCCESS" for r in optimized)
base = {(r["name"], r["seed"]): r for r in baseline}
assert len(base) == len(optimized)
paired = [(base[r["name"], r["seed"]], r) for r in optimized if r["status"] == "SUCCESS" and base[r["name"], r["seed"]]["status"] == "SUCCESS"]
def timing(rows):
    values = [r["wall_ms"] for r in rows]
    return dict(success=sum(r["status"] == "SUCCESS" for r in rows), total=len(rows), mean_ms=float(np.mean(values)), median_ms=float(np.median(values)), p95_ms=float(np.percentile(values, 95)), cold_mean_ms=float(np.mean(list({r["name"]: r["cold_ms"] for r in rows}.values()))))
summary = dict(baseline=timing(baseline), optimized=timing(optimized), paired_count=len(paired), quality={})
for key in ("length", "yaw_travel", "motion_time_proxy_s", "gear_changes", "rotation_episodes"):
    a, b = np.mean([x[key] for x, y in paired]), np.mean([y[key] for x, y in paired])
    summary["quality"][key] = dict(baseline=float(a), optimized=float(b), change_percent=float((b/a-1)*100) if a else None)
summary["regressions_over_3_percent"] = [dict(name=x["name"], seed=x["seed"], baseline=x["length"], optimized=y["length"], percent=(y["length"]/x["length"]-1)*100) for x, y in paired if y["length"] > x["length"]*1.03]
summary["new_failures"] = [dict(name=r["name"], seed=r["seed"], status=r["status"]) for r in optimized if r["status"] != "SUCCESS" and base[r["name"], r["seed"]]["status"] == "SUCCESS"]
summary["remaining_failures"] = [dict(name=r["name"], seed=r["seed"], status=r["status"]) for r in optimized if r["status"] != "SUCCESS"]
args.output.mkdir(parents=True, exist_ok=True)
(args.output/"summary.json").write_text(json.dumps(summary, indent=2)+"\n")
fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
colors = ["#7c8792", "#087caf"]
axes[0].bar(["Baseline", "Optimized"], [summary[k]["success"] for k in ("baseline", "optimized")], color=colors)
axes[0].set(ylim=(0, len(baseline)), ylabel="Successful runs", title="Fixed 2 s planning budget")
for rows, label, color in zip((baseline, optimized), ("Baseline", "Optimized"), colors):
    times = np.sort([r["wall_ms"] for r in rows])
    axes[1].plot(times, np.arange(1, len(times)+1)/len(times), label=label, color=color)
axes[1].set(xscale="log", xlabel="Planning time (ms), including failure", ylabel="Fraction of runs", title="Warm planning latency")
axes[1].legend()
axes[2].hist([(y["length"]/x["length"]-1)*100 for x, y in paired], bins=16, color=colors[1])
axes[2].axvline(0, color="#333333", lw=1)
axes[2].set(xlabel="Path length change (%)", ylabel="Paired successful runs", title="Negative = shorter path")
fig.tight_layout()
fig.savefig(args.output/"metrics.png", dpi=160)

table = ""
for label, key in (("成功次数", "success"), ("平均耗时（包含失败）/ ms", "mean_ms"), ("中位耗时 / ms", "median_ms"), ("P95 耗时 / ms", "p95_ms"), ("首调用平均耗时 / ms", "cold_mean_ms")):
    table += f"<tr><td>{label}</td><td>{summary['baseline'][key]:.2f}</td><td>{summary['optimized'][key]:.2f}</td></tr>"
for label, key in (("平均路径长度 / m", "length"), ("累计绝对转角 / rad", "yaw_travel"), ("运动时间代理 / s", "motion_time_proxy_s"), ("平均原地旋转段数", "rotation_episodes")):
    values = summary["quality"][key]
    table += f"<tr><td>{label}（仅共同成功）</td><td>{values['baseline']:.3f}</td><td>{values['optimized']:.3f}</td></tr>"
dense = ""
for a, b in zip(json.loads(args.dense_baseline.read_text())["rows"], json.loads(args.dense_optimized.read_text())["rows"]):
    dense += f"<tr><td>{a['name']}</td><td>{a['status']}，{a['wall_ms']:.1f} ms</td><td>{b['status']}，{b['wall_ms']:.1f} ms</td></tr>"
text = f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>G2 家庭导航优化实测</title>
<style>body{{max-width:1180px;margin:40px auto;padding:0 24px;font:16px/1.7 system-ui;color:#203344}}h1,h2{{line-height:1.3}}table{{border-collapse:collapse;width:100%;margin:18px 0}}td,th{{padding:9px 14px;border-bottom:1px solid #d8e2e9;text-align:left}}th{{background:#edf5fa}}img{{width:100%;height:auto}}code,pre{{background:#f2f5f7}}pre{{padding:18px;white-space:pre-wrap}}.note{{border-left:4px solid #087caf;padding:12px 20px;background:#edf5fa}}a{{color:#087caf}}</style>
<h1>G2 家庭导航优化实测</h1><p>RTX 5090 · 本地真实 G2 资产 · 24 个场景 × 3 个随机种子 · 同一 2 秒预算</p>
<p class="note">原版 {summary['baseline']['success']}/72 成功，优化版 {summary['optimized']['success']}/72 成功。质量指标只比较双方成功的 {len(paired)} 次。下表使用推荐家庭参数；不是仅修改一个采样比例后的结果。</p>
<table><tr><th>指标</th><th>冻结原版</th><th>优化版与推荐参数</th></tr>{table}</table><img src="metrics.png">
<h2>路径与真实机器人外形</h2><p>灰线为原版，蓝线为优化版；轮廓包含 URDF 中全部 57 个碰撞部件，在 forward_camera_carry 导航姿态下投影并添加 5 mm 保守边界。</p><img src="comparison.png"><p><a href="all_paths.png">查看全部 24 个场景</a></p>
<h2>毫米级压力测试</h2><p>4 mm 地图、2 mm 碰撞采样，1000 × 1000 格，另设 5 秒预算。原版 CPU 验证缺少截止时间检查，可能明显超时；优化版增加按样本中断。GPU 内核仍不可抢占，不能当作硬实时保证。</p><table><tr><th>场景</th><th>原版</th><th>优化版</th></tr>{dense}</table>
<h2>修改内容</h2><ul><li>先检查少量直接连接，再进行 50% 引导、30% 全局、20% 起终点走廊采样；修正旧采样比例随运动模式变化的问题。</li><li>粗网格保守聚合，门洞被粗网格封闭时逐级细化；引导预算独立，粗搜索失败不返回不可达结论。</li><li>保留门口局部方向，在完整解析曲线上尝试捷径；保持曲率、倒车、yaw 范围与完整轮廓碰撞约束。</li><li>CPU/GPU 通过精确空闲区域索引排除不必要检查；GPU 合并完全同代价的栅格块，混合块和障碍边界仍逐细格验证。</li><li>CPU 验证支持截止时间和取消；代价、首次解、引导失败和捷径诊断通过 C++/Python/JSON 暴露。</li></ul>
<h2>复核与局限</h2><p>{validation['passed']}/{validation['total']} 条成功路径通过未修改原版 CPU 检查器的独立 5 mm 验碰、端点与 yaw 复核。源码回归测试日志见 <a href="ctest_final.log">ctest_final.log</a>。</p>
<p>仍有 {len(summary['remaining_failures'])} 次未在 2 秒内成功：{html.escape(str(summary['remaining_failures']))}。出现 {len(summary['regressions_over_3_percent'])} 次路径比原版长超过 3%，详见 <a href="summary.json">完整统计</a>。不能声称每个场景都更短或已经全局最优。降低运动代价也带来取舍：原地旋转段数平均从 0.33 增至 0.45；累计转角下降不等同于停顿更少。</p>
<p>场景为静态几何导航仿真，使用真实资产碰撞网格与固定关节姿态；USD 提供运动学回放，不是 Isaac 物理执行。无动态障碍、跟踪控制、载物碰撞或电机约束验证。累计转角与运动时间代理只能辅助评估自然程度，不能替代实际执行时间和 jerk。代理采用线速度 0.5 m/s、角速度 1 rad/s，不包含加减速。</p>
<h2>可复现资料</h2><p>基线：aca80fdae08ce00c6940715d575b8ef2f17eedac。两版均为 Release，OMPL 1.7、CUDA 12.8、sm_120、Python 3.11。计时串行；冷启动、地图索引构建与独立验证不在热启动计划耗时中。索引维护有开销：百万格地图创建加单格更新约从 0.51 ms 增加到 2.52 ms；详细记录见 updates_baseline.json 与 updates_optimized.json。构建最多 16 核，功能检查最多 4 路并发。</p>
<p><a href="full_baseline.json">原版原始记录</a> · <a href="optimized.json">优化版原始记录</a> · <a href="independent_final.json">独立验证</a> · <a href="g2_footprint.json">资产哈希与轮廓</a> · <a href="run_household.sh">本机重现命令</a> · <a href="scenes/four_rooms_0.usda">四房间 USD 示例</a></p>
<p>推荐参数见源码 examples/household_profile.py；详细方法与使用说明见 docs/household-guidance.md。本次修改未替换系统已有 Python 包。</p><pre>{html.escape(json.dumps(optimized_data['metadata']['settings'], indent=2))}</pre></html>"""
(args.output/"REPORT.html").write_text(text)
print(json.dumps(summary, indent=2))
