"""Paper diagnostics drawn directly from the paired CSV and frozen summary."""
import csv
from pathlib import Path
import json
import numpy as np
from matplotlib import use
use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm

OUT=Path(__file__).parent/"report"
INK="#162E40"
GREY="#466272"
GRID="#DAE4E8"
COLORS=("#146B81","#AE4C24")


def inputs(name):
    with (OUT/name).open(encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def configure():
    for name in ("Microsoft YaHei","Noto Sans CJK SC","SimHei","DengXian"):
        try:
            fm.findfont(name, fallback_to_default=False)
            plt.rcParams["font.sans-serif"]=[name,"DejaVu Sans"]
            break
        except ValueError:
            continue
    plt.rcParams.update({"axes.unicode_minus":False,"axes.spines.top":False,
            "axes.spines.left":False,"axes.spines.bottom":False,"axes.spines.right":False,
            "text.color":INK,"axes.labelcolor":GREY,"xtick.color":GREY,"ytick.color":GREY,
            "svg.fonttype":"path","font.size":10})


def output(fig,stem):
    for ext in ("png","svg"):
        fig.savefig(OUT/f"{stem}.{ext}",dpi=160,facecolor="white")
    plt.close(fig)


def paired(doc):
    rows=[row for row in inputs("models.csv") if row["cohort"]=="prospective" and row["status"]=="complete"]
    rows.sort(key=lambda r:(-int(r["diff_split"]),int(r["seed"])))
    stats=doc["cohorts"]["prospective"]["metrics"]
    fig,axes=plt.subplots(1,2,figsize=(13,10))
    fig.subplots_adjust(left=.092,right=.962,top=.814,bottom=.105,wspace=.22)
    fig.text(.035,.957,"前瞻复核    /    每个训练种子新增了多少条可认证输入",size=20,weight="bold")
    fig.text(.036,.913,"每行是一个新模型，两个比较按同一顺序排列。横轴按 log10(1 + |净增|) 压缩，柱尾标注实际净增输入数。",size=11,color=GREY)
    for ax,(label,field,metric),color in zip(axes,[
        ("信号切分与中点切分之差","diff_split","split_net_pp"),
        ("同一信号树上加入分组误差界","diff_H","H_net_pp")],COLORS,strict=True):
        m=stats[metric]
        values=np.array([int(r[field]) for r in rows])
        y=np.arange(len(rows))
        coord=np.sign(values)*np.log10(1+abs(values))
        left=min(0,float(coord.min()));right=max(.4,float(coord.max()))
        width=right-left
        ax.set_xlim(left-.06*width,right+.19*width)
        ax.set_ylim(len(rows)-.35,-.7)
        ax.barh(y,coord,height=.62,color=[color if v>=0 else "#A12244" for v in values],zorder=3)
        ax.axvline(0,color="#93AAB4",lw=1.1,zorder=1)
        for j,(v,c) in enumerate(zip(values,coord,strict=True)):
            ax.text(c+.013*width if v>=0 else c-.013*width,j,f"{v:,}",ha="left" if v>=0 else "right",
                    va="center",size=8.2,color=INK if v else "#738A96")
        ticks=[s for s in [-10000,-1000,-100,-10,-1,0,1,3,5,10,30,100,1000,10000]
               if left-.025*width <= np.sign(s)*np.log10(1+abs(s)) <= right+.12*width
               and (s!=5 or width<1.2)
               and (abs(s) not in (3,30) or width<2.1)]
        ax.set_xticks([np.sign(s)*np.log10(1+abs(s)) for s in ticks], [f"{s:,}" for s in ticks])
        ax.set_yticks(y,[r["seed"] for r in rows],fontsize=8.3)
        ax.grid(axis="x",color=GRID,lw=.75)
        ax.tick_params(length=0,pad=5)
        ax.text(0,1.077,label,transform=ax.transAxes,fontsize=14,weight="bold",color=color)
        ax.text(0,1.029,f'{m["positive"]} 个增加     {m["zero"]} 个持平     {m["negative"]} 个减少',
                transform=ax.transAxes,fontsize=10.5,color=GREY)
    fig.text(.036,.032,"两个比较均取第四轮结果。左图两侧都使用分组误差界，右图只切换误差判据。每个模型的输入域有 16,777,216 项。",size=10,color=GREY)
    output(fig,"paired")


def curves(doc):
    data=inputs("curves.csv")
    fig,axes=plt.subplots(1,2,figsize=(13,5.7))
    fig.subplots_adjust(left=.08,right=.95,top=.738,bottom=.19,wspace=.24)
    fig.text(.035,.92,"细化过程中仍有多少正确输入未获证明",size=19,weight="bold")
    fig.text(.036,.85,"纵轴为每个模型平均漏证数，使用对数刻度。两种策略均保留父组证据并使用分组误差界。",size=11,color=GREY)
    for ax,cohort,label in zip(axes,["independent148","prospective"],["官方模型，剔除开发集","前瞻模型"],strict=True):
        parts=sorted([r for r in data if r["type"]=="levels" and r["cohort"]==cohort],key=lambda r:int(r["limit"]))
        for i,(field,name) in enumerate([("middle","中点切分"),("signal","信号切分")]):
            color=COLORS[1-i]
            missed=[(int(r["strict"])-int(r[field+"_half_total"]))/int(r["n"]) for r in parts]
            ax.plot(range(5),missed,"o-",color=color,markersize=5.5,lw=2.4,label=name,zorder=3)
            ax.text(4.08,missed[-1],f"{missed[-1]:,.3f}",fontsize=10.2,weight="bold",va="center",color=color)
        ax.set_yscale("log")
        ax.set_ylim(.075,2800)
        ax.grid(axis="y",color=GRID)
        ax.set_xlim(-.18,4.72)
        ax.set_xticks(range(5),["初始积","第 1 轮","第 2 轮","第 3 轮","第 4 轮"])
        ax.tick_params(length=0,pad=6)
        ax.set_title(f"{label}   ·   n = {parts[0]['n']}",loc="left",pad=13,fontsize=13.5,weight="bold")
    axes[0].legend(frameon=False,loc="lower left",fontsize=10)
    fig.text(.036,.038,"漏证数等于全域严格正确输入数减去直接认证数。曲线不包含任何使用逐输入答案的补查。",size=10,color=GREY)
    output(fig,"coverage")


if __name__=="__main__":
    configure()
    doc=json.loads((OUT/"summary.json").read_bytes())
    paired(doc)
    curves(doc)
