"""Render every scanned map and an offline contact sheet; no planner calls."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'
import argparse
import concurrent.futures
import html
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
plt.rcParams.update({'font.family':'Noto Sans CJK JP','axes.unicode_minus':False,'font.size':10})


def rgb(layers, original=False):
    image=np.full((*layers['floor'].shape,3),[232,236,240],np.uint8)
    image[layers['floor']>0]=[255,255,255]
    image[layers['obstacles']>0]=[65,83,99]
    image[layers['walls']>0]=[28,44,58]
    if original:
        if 'original_thresholds' in layers:image[layers['original_thresholds']>0]=[28,44,58]
        image[(layers['rugs']>0)&(layers['obstacles']==0)]=[184,146,211]
        image[layers['closed_doors']>0]=[233,131,73]
    else:
        image[(layers['closed_doors']>0)&(layers['obstacles']==0)]=[142,215,181]
    return image


def draw(ax, report, layers, original=False, detail=False):
    scale=report['applied_world_scale_xyz'][0]
    factor=scale if original else 1.
    x,y=np.asarray(report['origin_xy_m'])/factor
    width=report['width']*report['resolution_m']/factor
    height=report['height']*report['resolution_m']/factor
    ax.imshow(rgb(layers,original),origin='lower',extent=[x,x+width,y,y+height],interpolation='nearest')
    ax.set_aspect('equal');ax.set_xlabel('X / 米');ax.set_ylabel('Y / 米')
    ax.tick_params(labelsize=8)
    if not original and detail:
        if np.any(layers['rugs']):
            xs=x+(np.arange(report['width'])+.5)*report['resolution_m']
            ys=y+(np.arange(report['height'])+.5)*report['resolution_m']
            ax.contour(xs,ys,layers['rugs'],levels=[.5],colors=['#a077c1'],linewidths=.7,linestyles='dashed')
        for i,door in enumerate(report['door_leaves']):
            center=np.asarray(door['bounds_m'])[:,:2].mean(0)
            ax.plot(*center,'o',ms=3,color='#078350',markeredgecolor='white',markeredgewidth=.4)
    if not original:
        for issue in report.get('qa_issues',[]):
            x0,y0=issue['center_xy_m'];ax.scatter([x0],[y0],s=95,facecolors='none',edgecolors='#df4b47',linewidths=1.4,zorder=5)
            ax.annotate('!',(x0,y0),xytext=(7,7),textcoords='offset points',color='#b52d28',weight='bold',fontsize=12)
    ax.grid(False)
    for spine in ax.spines.values():spine.set_color('#d1d9e0')


def render_one(pair):
    source,destination=map(Path,pair);report=json.loads((source/'map.json').read_text());layers=np.load(source/'layers.npz')
    if (source/'door_audit.json').exists():report['qa_issues']=[p for p in json.loads((source/'door_audit.json').read_text())['portals'] if not p['point_crossing_found']]
    fig,axes=plt.subplots(1,2,figsize=(15,8.4),layout='constrained')
    draw(axes[0],report,layers,True,True);draw(axes[1],report,layers,False,True)
    axes[0].set_title('原尺度 XY · 标出原门扇、地毯',fontsize=13,pad=12)
    axes[1].set_title('扫描地图 · XY × 1.2 · 门打开 · 忽略地毯',fontsize=13,pad=12)
    fig.suptitle(f"{report['scene_id']}  |  真实 USD 网格投影",fontsize=19,fontweight='bold')
    fig.legend(handles=[Patch(facecolor='#1c2c3a',label='墙体 / 门框'),Patch(facecolor='#415363',label='家具 / 障碍'),
                        Patch(facecolor='#b892d3',label='原地毯（右图仅虚线）'),Patch(facecolor='#e98349',label='原门扇'),
                        Patch(facecolor='#8ed7b5',label='门扇移开后空出的区域'),Patch(facecolor='#e8ecf0',label='无显式地面覆盖')],
               loc='lower center',ncol=3,bbox_to_anchor=(.5,-.05),frameon=False,fontsize=10)
    fig.text(.5,-.073,f"栅格 {report['resolution_m']*100:.0f} cm  |  {report['width']} × {report['height']}  |  "
             f"地毯 {len(report['ignored_carpet_roots'])} 个  |  门扇 {len(report['door_leaves'])} 个  |  低门轨齐平化 {len(report.get('threshold_edits',[]))} 处  |  Z 不缩放，机器人保持真实尺寸  |  尚未运行导航测试",
             ha='center',fontsize=10,color='#566477')
    fig.savefig(destination/f"{report['scene_id']}.png",dpi=145,bbox_inches='tight',facecolor='white');plt.close(fig)
    return report['scene_id']


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--input',type=Path,required=True);ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--workers',type=int,default=8);a=ap.parse_args()
    os.sched_setaffinity(0,sorted(os.sched_getaffinity(0))[:20]);a.output.mkdir(parents=True,exist_ok=True)
    png=a.output/'maps';png.mkdir(exist_ok=True)
    dirs=sorted(p.parent for p in a.input.glob('*/map.json'))
    with concurrent.futures.ProcessPoolExecutor(max_workers=a.workers) as pool:
        for sid in pool.map(render_one,[(str(d),str(png)) for d in dirs]):print('rendered',sid,flush=True)
    reports=[json.loads((d/'map.json').read_text()) for d in dirs]
    for d,r in zip(dirs,reports):
        if (d/'door_audit.json').exists():r['qa_issues']=[p for p in json.loads((d/'door_audit.json').read_text())['portals'] if not p['point_crossing_found']]
    for page in range((len(dirs)+5)//6):
        fig,axes=plt.subplots(2,3,figsize=(16,11.5),layout='constrained')
        fig.suptitle(f"真实场景地图 · XY × 1.2  /  {page+1}—{(len(dirs)+5)//6}",fontsize=20,fontweight='bold')
        for ax,i in zip(axes.flat,range(page*6,page*6+6)):
            if i>=len(dirs):ax.axis('off');continue
            r=reports[i];draw(ax,r,np.load(dirs[i]/'layers.npz'))
            ax.set_title(f"{r['scene_id']}  ·  地毯 {len(r['ignored_carpet_roots'])}  ·  门扇 {len(r['door_leaves'])}",fontsize=12)
        fig.text(.5,-.012,'深色：真实障碍  ·  绿色：开门释放区域  ·  灰色：无显式地面  ·  红圈：局部门口待复核  |  本轮仅扫描',ha='center',fontsize=11)
        fig.savefig(a.output/f'overview_{page+1}.png',dpi=150,bbox_inches='tight');plt.close(fig)
    cards=[]
    for r in reports:
        sid=html.escape(r['scene_id'])
        note=f' · {len(r["qa_issues"])} 处待复核' if r.get('qa_issues') else ''
        cards.append(f'<article><a href="maps/{sid}.png"><img loading="lazy" src="maps/{sid}.png" alt="{sid} 地图"></a><div><b>{sid}</b><span>{r["width"]} × {r["height"]} · {len(r["door_leaves"])} 门扇 · {len(r["ignored_carpet_roots"])} 地毯{note}</span></div></article>')
    index='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>30 个真实场景 · 地图扫描</title><style>
    *{box-sizing:border-box}body{margin:0;background:#f2f5f8;color:#213447;font:16px system-ui,sans-serif}header{padding:38px max(4vw,22px) 24px;background:#142c3b;color:white}h1{font-size:32px;margin:0 0 14px}p{line-height:1.7;margin:8px 0}.tag{color:#aee4ca}main{padding:26px max(3vw,18px);display:grid;grid-template-columns:repeat(auto-fit,minmax(520px,1fr));gap:24px}article{background:white;border-radius:10px;overflow:hidden;box-shadow:0 3px 14px #2134470c}img{width:100%;display:block}article div{padding:14px 20px;display:flex;justify-content:space-between}span{font-size:13px;color:#687888}footer{padding:24px 4vw 40px;line-height:1.7;color:#566477}a{color:inherit} @media(max-width:600px){main{grid-template-columns:1fr}h1{font-size:24px}article div{display:block}}
    </style><header><div class="tag">FastSim / 真实 USD 场景地图</div><h1>先核对地图，再开始算法对比</h1><p>正式 catalog 的全部 30 个场景。左图展示原尺度，右图 XY 各放大 1.2 倍；Z 与机器人尺寸保持不变。</p><p>门扇按完全打开状态投影，保留墙体与门框；地毯按完整对象排除。点击任意图查看大图。</p><p class="tag">本轮没有运行导航算法，也没有产生新的成功率、耗时或路径长度结果。</p></header><main>'''+''.join(cards)+'''</main><footer>白色为显式地面上的空闲区域，灰色表示没有显式地面覆盖；灰色不代表可行走证明。绿色仅表示原门扇移开后释放的像素，不表示机器人已通过门口。紫色虚线为地毯原位置。<br>地图来自实际网格三角形，按 G2 的高度范围投影；不使用家具包围盒填充。保留原始场景，扫描依据和处理清单另存。</footer></html>'''
    (a.output/'index.html').write_text(index)
    (a.output/'index.json').write_text(json.dumps([{'scene_id':r['scene_id'],'map':str((a.input/r['scene_id']/'map.json').resolve()),'image':f'maps/{r["scene_id"]}.png'} for r in reports],ensure_ascii=False,indent=2))


if __name__=='__main__':main()
