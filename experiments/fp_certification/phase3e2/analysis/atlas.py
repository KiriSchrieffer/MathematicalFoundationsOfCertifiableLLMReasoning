"""Build the local research dashboard from signed receipts. No external requests."""
from fractions import Fraction
from statistics import median
from collections import defaultdict
from math import prod
from pathlib import Path
import json,sys
import argparse
import psutil
import numpy as np
from ..trial.config import OUT,ROOT,read,require,write,SIZES
from ..scripts.rollup import csv_rows
from ..information import strategy
from ..trial.metrics import summarize

TEMPLATE=Path(__file__).with_suffix(".template")


def gallery():
    result={}
    for dims in ((3,5),(8,8),(7,10),(8,2),(4,7),(5,9)):
        rights={}
        for L in (2,3,4,16):
            best=[x for x,z in strategy.optimal(dims,L)]
            schedule=strategy.anytime(dims,L)
            path=[list(dims)]
            for axis in schedule:
                last=path[-1].copy()
                last[axis]=(last[axis]+L-1)//L
                path.append(last)
            require([prod(t) for t in path]==strategy.volume_curve(dims,L,schedule),"drawing")
            rights[str(L)]=dict(best=best,path=path,floor=str(strategy.floor_ratio([prod(x) for x in path],best)))
        result[" × ".join(map(str,dims))]=rights
    return result


def coverage(public,preview):
    if public:
        allrows=csv_rows(ROOT/"verification"/"scale_review"/"choice_results"/"models.csv")
    output=[]
    for shape,n in SIZES:
        if public:
            rows=[r for r in allrows if r["shape"]==shape]
        elif preview:
            paths=list((OUT/"proof"/shape).glob("*/audit.json"))
            if not paths:continue
            rows=[read(f.parent/"orders"/"seal.json")["results"] for f in paths]
        else:rows=csv_rows(OUT/"report"/(shape+".csv"))
        if not preview:require(len(rows)==(10 if public else n),"incomplete view")
        k,v=map(int,shape.split("-"))
        domain=v**k
        summary={}
        for b in ("0","1","2","full"):
            totals=[sum(int(z[label+"_"+b]) for z in rows) for label in ("natural","adaptive","upper")]
            require(totals[0]<=totals[1]<=totals[2]<=domain*len(rows),"bad aggregate")
            hits=sum((int(z["adaptive_"+b])-int(z["natural_"+b]))*1000>=domain for z in rows)
            values=[100*x/(domain*len(rows)) for x in [*totals,totals[1]-totals[0]]]
            summary[b]=[*values,hits]
        output.append([shape,len(rows),summary])
    return output


def costs(preview):
    result={}
    if not preview:
        for key in ("4-64","5-64"):
            rows=csv_rows(OUT/"report"/(key+".csv"))
            data={}
            for name,cold in [("warm",False),("cold",True)]:
                times=[median(float(r["timed_"+method])+
                         (float(r["timed_build_"+method]) if cold else 0.) for r in rows)
                         for method in ("proof","scan")]
                ratios=[float(r["timed_"+("cold_ratio" if cold else "ratio")]) for r in rows]
                s=summarize(ratios)
                data[name]=times+[s["median"],*s["median_interval"]]
            result[f"主前瞻 {key}　·　{len(rows)} 个模型"]=data
    rows=csv_rows(ROOT/"results/paired_v1/models.csv")
    for key in ("4-64","5-64"):
        group=[r for r in rows if (r["panel"]=="five")==("5-64"==key)]
        data={}
        for name,cold in [("warm",False),("cold",True)]:
            times=[median(float(r[m+"_s"])+(float(r["compile_"+m+"_s"]) if cold else 0.)
                          for r in group) for m in ("proof","scan")]
            s=summarize([float(r["cold_ratio" if cold else "ratio"]) for r in group])
            data[name]=times+[s["median"],*s["median_interval"]]
        result[f"历史配对 {key}　·　{len(group)} 个模型"]=data
    width=csv_rows(ROOT/"speed_width/results/v2/metrics.csv")
    crossover=[[v,median(float(r["ratio"]) for r in width if int(r["v"])==v and int(r["d"])==32)] for v in (16,32,48,64)]
    return result,crossover


def rounding():
    data=read(ROOT/"analysis/corner/outcomes.json")
    rows=[]
    for u in data["uncertain"]:
        first,second=u["target_add"],u["other_add"]
        mid=(Fraction(first["out"])+Fraction(second["out"]))/2
        h=Fraction(first["ulp"])
        require(h==Fraction(second["ulp"])==abs(Fraction(u["gap"])),"expected adjacent outputs")
        marks=[]
        for title,r in (("目标类 "+str(u["target"]),first),("对手 "+str(u["rival"]),second)):
            a,b=Fraction(r["pre"]),Fraction(r["out"])
            require((b-a)/h==Fraction(r["correction_ulp"]),"cell")
            marks.append([title,float((a-mid)/h),float((b-mid)/h),float((b-a)/h)])
        rows.append(dict(name=str(u["seed"])+"　("+", ".join(map(str,u["point"]))+")",two=marks,
                         gap=int(Fraction(u["gap"])/h)))
    return rows


def assemble(preview=False):
    cost,width=costs(preview)
    extra=[]
    path=ROOT/"information/new32/summary.json"
    if path.exists():
        study=read(path)
        for name in ("8x8","3x5"):
            x=study[name]["versus_boolean"]
            extra.append([name.replace("x"," × "),x["Four"]["ratio_median"],x["Symbol"]["ratio_median"],
                          x["Signal"]["ratio_median"],x["Symbol"]["nonzero"]])
    elif not preview:raise ValueError("supplement not ready")
    dataset=dict(game=gallery(),cost=cost,width=width,extra=extra,cases=rounding(),
                 rank={name:coverage(name=="public",preview) for name in ("public","confirm")})
    template=TEMPLATE.read_text("utf-8")
    payload=json.dumps(dataset,ensure_ascii=False,separators=(",",":"),allow_nan=False).replace("<",r"\u003c")
    require(template.count("__DATA__")==1,"wrong template")
    return template.replace("__DATA__",payload).encode("utf-8")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--save",action="store_true")
    parser.add_argument("--preview",action="store_true")
    options=parser.parse_args()
    psutil.Process().cpu_affinity([20])
    content=assemble(options.preview)
    path=ROOT/"atlas.html"
    if options.preview:print(len(content))
    elif options.save:write(path,content)
    else:require(path.read_bytes()==content,"summary figure changed")
