"""Post-seal catalog. Reads only completed 4-64 records, never used in search."""
from fractions import Fraction
from collections import Counter
from hashlib import sha256
from pathlib import Path
from math import prod
import csv
import os
import numpy as np
import psutil
import argparse
from ..trial.config import OUT,TRAIN,folder,learner,digest,read,gzread,wire,write,require,signature
from ..trial.freeze import verify
from ..scripts.rollup import csv_bytes
from ..scripts.restore import ROOT
from ..fast import packet
from ..numerics import prefix,terminal,numeric
from ...phase3d2.half import Bound
from ...phase3c import arithmetic as fp

I=fp.ONE
J=I*I
OUTSIDE=ROOT/"analysis"/"corner"


def input_of(num):return tuple(num>>(6*i)&63 for i in range(3,-1,-1))


def detailed(w,x,model,metadata,extra):
    y=fp.forward(w,x)
    axes=[[t] for t in x]
    m=max(x)
    j=max((z for z in range(64) if z!=m),key=y.__getitem__)
    gap=y[m]-y[j]
    data=model.envelope(axes)
    require(all(a==b for a,b in data["y"]),"singleton width")
    fpc=terminal.decide(w,(model.r,model.s,model.v),axes,[j])
    require((gap>0 and fpc==0) or (gap<0 and fpc==-1-j) or (gap==0 and fpc==1+j),"last decision")
    def column(c):
        z=prefix.column(data["y"],model.U[c])
        t,other=z.before[-1]
        require(t==other and t%I==0 and fp.rn(t,I)==y[c],"unrounded last add")
        scale=1<<max(0,abs(y[c]).bit_length()-24)
        return dict(pre=str(Fraction(t,J)),out=str(Fraction(y[c],I)),
                  radius=str(Fraction(z.radius[-1],J)),ulp=str(Fraction(scale,I)),
                  correction_ulp=str(Fraction(y[c]*I-t,I*scale)),
                  odd=int(abs(y[c])//scale%2)),t
    a,u=column(m)
    b,v=column(j)
    before=u-v
    radius_sum=Fraction(a["radius"])+Fraction(b["radius"])
    answer=dict(target=m,rival=j,point=x,gap=str(Fraction(gap,I)),target_add=a,other_add=b,
             before_final_difference=str(Fraction(before,J)),
             absolute_radius_floor=str(Fraction(before,J)-radius_sum),
             opposite_radius_floor=str(Fraction(-before,J)-radius_sum),
             registered_H=model.prove(axes,[j])[0]["weighted"],
             prefix=numeric.Numeric(w,bound=model).prove(axes,[j])[0],
             exact_cell_verdict=fpc,
             actual_denominator=str(Fraction(data["dmin"],I)),fast=metadata)
    require(data["dmin"]==data["dmax"],"denominator")
    if extra:answer["previous"]=extra
    return answer


def locate(header,path,points):
    claims,sha=packet.read_file(path/"sparse"/"gate.gz",header)
    found={}
    for num in points:
        x=input_of(num)
        q=x[-1]
        rows,labels=claims[q]
        nr=0
        for item in rows.tolist():
            if item[3]==0:continue
            axes=packet.axes(item,4,q)
            if all(v in group for v,group in zip(x,axes,strict=True)):
                require(num not in found,"repeated membership")
                verdict=int(labels[nr])
                found[num]=dict(status=("tie" if verdict>0 else "terminal_success" if not verdict else "terminal_loss"),
                   directions=list(packet.bits(item[3])),mass=prod(map(len,axes)),axes=axes)
            nr+=1
        if num not in found:
            found[num]=dict(status="implicit")
    return found,sha


def gather():
    psutil.Process().cpu_affinity([20])
    summary=Counter()
    output=[]
    records=[]
    causes=Counter()
    for row in verify()["enrollment"]["ordered"]:
        if row["shape"]!="4-64":continue
        path=folder(OUT/"proof",row)
        receipt=read(path/"status.json")
        require(receipt["status"]=="passed" and digest(path/"audit.json")==receipt["audit"],"incomplete model")
        r=read(path/"audit.json")
        src=path/"original"/"recovery.json.gz"
        require(digest(src)==r["digests"]["original/recovery.json.gz"],"catalog drift")
        record=gzread(src)
        details=record["info"]
        check=record["check"]
        missed=set(map(int,details))
        unknown=set(check["remaining_unknown"])
        old=r["methods"]
        require(old["signal_H"]+len(missed)==check["strict"] and len(unknown)==old["ceiling"]-old["frontier"],
                "census")
        summary.update(models=1,misses=len(missed),unknown=len(unknown),
                 unresolved_positive=len(check["remaining_correct"]),strict=check["strict"],low=check["low"],
                 signal=old["signal_H"],frontier=old["frontier"],sparse=r["truth"]["strict"])
        if not missed|unknown:continue
        header=read(path/"sparse/gate.json")["header"]
        status,identity=locate(header,path,missed|unknown)
        require(identity==read(path/"evidence.json")["sparse"]["identity"],"proof commitment")
        for num in sorted(missed):
            d=details[str(num)]
            root,reason,n=d["frontier"]
            causes[d["cause"],reason,"multi" if n>1 else "single"]+=1
            m=status[num]
            require(m["status"] in ("terminal_success","implicit"),"missed restoration")
            summary["sparse_"+m["status"]]+=1
            output.append(dict(seed=row["seed"],input_id=num,tokens=" ".join(map(str,input_of(num))),
                 earlier_terminal=d["terminal"],cause=d["cause"],true_margin=str(Fraction(d["margin_units149"],I)),
                 frontier_cell=root,frontier_kind=reason,frontier_group=n,
                 sparse_kind=m["status"],terminal_group=m.get("mass",""),terminal_directions=str(m.get("directions",""))))
        if unknown:
            w,arch=learner(row)()
            model=Bound(w)
            require(signature(w)==r["weights"],"weight")
            for num in sorted(unknown):
                report=detailed(w,input_of(num),model,status[num],details.get(str(num)))
                require(status[num]["status"] in ("tie","terminal_success","terminal_loss"),
                        "resolve with registered terminal")
                records.append(dict(seed=row["seed"],input_id=num,sha256=arch,**report))
    require(summary["models"]==96,"selection changed")
    return dict(totals=dict(summary),by_group={"|".join(k):v for k,v in causes.items()},uncertain=records),output


if __name__=="__main__":
    arg=argparse.ArgumentParser()
    arg.add_argument("--save",action="store_true")
    option=arg.parse_args()
    result,items=gather()
    print(result["totals"])
    for record in result["uncertain"]:
        print(record["seed"],record["point"],record["gap"],record["before_final_difference"],
              record["absolute_radius_floor"],record["opposite_radius_floor"],record["prefix"]["weighted"])
    for name,content in [("outcomes.json",wire(result)),("misses.csv",csv_bytes(items))]:
        if option.save:write(OUTSIDE/name,content)
        else:require((OUTSIDE/name).read_bytes()==content,"changed result")
