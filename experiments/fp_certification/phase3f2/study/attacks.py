"""Reseal malicious claims and challenge the real verification entry point.

Mutations of valid, already generated FC2 proofs. No producer imports.
A crash, unknown exception or an unexpectedly accepted rejection test fails the run.
"""
from .batch import HERE,PHASE,put
from ..rankcheck.api import verify
from ..rankcheck.native import runtime
from ..rankcheck.io import Rejected,Unsupported,Weights,Reader,need,payload,record,vector
from ..rankcheck.matching import check_matching
from ..rankcheck.extensions import Local
from ..rankcheck.logic import Meter
from ..rankcheck.rules import LINE_LIMIT,INFLATE_LIMIT,MAX_WORDS,MAX_POINTS
from ..rankcheck.bounds import check_base
from ..rankcheck.scans import residual
from hashlib import sha256
from collections import Counter
from itertools import combinations
import base64,copy,json,random,struct,sys,zlib


def sha(buf):return sha256(buf).hexdigest()


def encode(row):return json.dumps(row,separators=(",",":")).encode("ascii")+b"\n"


def unframe(raw):
    return [json.loads(line) for line in raw.splitlines()][:-1]


def seal(blocks):
    body=b"".join(encode(row) for row in blocks)
    return body+encode(["END",len(blocks),sha(body)])


def change(raw,action):
    rows=unframe(raw)
    action(rows)
    return seal(rows)


def block_location(raw,q,m,n):
    rows=unframe(raw)
    k,v,d=rows[0][5]
    label=rows[q+1]
    buf=bytearray(zlib.decompress(base64.b64decode(label[4])))
    off=24*(v-q)
    while off<len(buf):
        x,y,z,occ=buf[off:off+4]
        loc=dict(id=off,flag=off+3,body=off+4)
        off+=4
        if not z:off+=1
        else:
            span=(y+7)//8
            loc.update(c=off,p=off+y,rank=off+2*y,reverse=off+2*y+3*span)
            off+=2*y+(3+y)*span
            loc.update(breaks=off,steps=off+1)
            off+=1+buf[off]*(1+2*((int(y)**int(z)).bit_length()+7>>3))
        if (x,y,z)==(q,m,n):
            loc["end"]=off
            return rows,label,buf,loc
    raise RuntimeError("fixture missing")


def swap(buf,offset,val):
    buf[offset]=val


def edit(raw,key,op):
    rows,label,buf,loc=block_location(raw,*key)
    op(buf,loc)
    label[3]=len(buf)
    label[4]=base64.b64encode(zlib.compress(buf,9)).decode()
    return seal(rows)


def fixture(name,file):
    p=PHASE/"examples"/name if type(name) is str else PHASE/"corpus"/str(name)
    return (p/file).read_bytes()


def update(seq,j,item):
    seq[j]=item


class Suite:
    def __init__(self,rt):
        self.rt=rt
        self.results={}
        self.why=Counter()

    def bad(self,label,test,match=None):
        need(label not in self.results,"test names")
        try:test()
        except (Rejected,Unsupported) as exc:
            msg=str(exc)
            if match:need(match in msg,(label,match,msg))
            self.results[label]=[type(exc).__name__,msg]
            self.why[msg]+=1
        else:raise AssertionError("malformed proof accepted: "+label)

    def run(self,name,*,wt=None,base=None,mode="bounds",ext=None,pin=None,**kwargs):
        data=fixture(name,"model.f32")
        return verify(data if wt is None else wt,
                  fixture(name,"interval.bnd") if base is None else base,
                  expected=sha(data) if pin is None else pin,extension=ext,requirement=mode,backend=self.rt,**kwargs)

    def weights(self):
        original=fixture("directed","model.f32")
        for name,w in [
            ("bit flip",original[:19]+bytes([original[19]^1])+original[20:]),
            ("truncate",original[:-1]),("append",original+b"0"),
            ("matrix count",original[:14]+b"\x06\0"+original[16:]),
            ("dimension",original[:8]+b"\x20\0"+original[10:]),
            ("nan",original[:16]+struct.pack("<I",0x7fc00000)+original[20:]),
            ("infinite",original[:16]+struct.pack("<I",0xff800000)+original[20:]),
            ("range",original[:16]+struct.pack("<f",16)+original[20:])]:
            self.bad("weight/"+name,lambda:self.run("directed",wt=w,pin=sha(w)))
        self.bad("weight/untrusted pin",lambda:self.run("directed",pin="f"*64),"external weight")
        # An independent issuer could recompute BOTH fingerprints. The signed
        # proof still must fail on the altered model, even with a matching pin.
        w=fixture("tie","model.f32")
        header=unframe(fixture("tie","interval.bnd"))[0]
        forged=change(fixture("directed","interval.bnd"),lambda r:update(r,0,header))
        self.bad("weight/rebound false proof",lambda:self.run("tie",base=forged))
        raw=bytearray(w)
        raw[19]^=128
        raw=bytes(raw)
        need(Weights(w).grid==Weights(raw).grid and w!=raw,"minus zero")
        self.bad("weight/signed zero",lambda:self.run("tie",wt=raw),"external")
        self.bad("weight/signed zero unpinned",lambda:self.run("tie",wt=raw,pin=sha(raw)),"binding")
        valid=change(fixture("tie","interval.bnd"),lambda r:update(r[0],6,sha(raw)))
        need(self.run("tie",wt=raw,pin=sha(raw),base=valid)["status"]=="ACCEPT","valid minus zero")

    def surface(self):
        doc=fixture("directed","interval.bnd")
        header,end=doc.split(b"\n",1)
        from ..rankcheck.rules import FILE_LIMIT
        for name,m in [("empty",b""),("crlf",doc.replace(b"\n",b"\r\n")),("cut",doc[:-29]),
            ("extra",doc+b"\0"),("double",doc+doc),("missing LF",doc[:-1]),
            ("bare whitespace",b" "+doc),("trailer",doc[:-6]+b"000"+doc[-3:]),
            ("nonfinite",b'["B",NaN]\n'),("float",b'["B",1e0]\n'),("bool",b'["B",true]\n'),
            ("null",b'["B",null]\n'),("escaped",b'["\\u0042"]\n'),
            ("duplicate object",b'{"a":1,"a":1}\n'),("integer",b'["B",'+b"9"*40+b"]\n"),
            ("overflow",b'["B",340282366920938463463374607431768211456]\n'),
            ("negative",b'["B",-1]\n'),("bad ascii",b'["B","\xff"]\n'),
            ("deep",b"["*2000+b"]"*2000+b"\n"),("huge row",header+b"\n"+b"x"*(LINE_LIMIT+1)),
            ("too many nodes",header+b"\n"+b"[0"+b",0"*200001+b"]\n")]:
            self.bad("wire/"+name,lambda:self.run("directed",base=m))
        for tag,f in [
          ("version",lambda r:update(r[0],1,"FC2.0")),("wrong graph",lambda r:update(r[0],2,"fma")),
          ("round down",lambda r:update(r[0],2,r[0][2].replace("even","down"))),
          ("15 instead of 16",lambda r:update(r[0],3,r[0][3].replace("16","15"))),
          ("negative shift 32",lambda r:update(r[0],3,r[0][3].replace("31","32"))),
          ("language",lambda r:update(r[0],4,"threshold")),("shape",lambda r:update(r[0],5,[4,4,16])),
          ("grid",lambda r:update(r[0],7,"0"*64)),
          ("repeat query",lambda r:r.insert(2,r[1])),("omit query",lambda r:r.pop(2)),
          ("counts",lambda r:update(r[1],2,r[1][2]+1)),("query label",lambda r:update(r[1],1,3)),
          ("inaccurate bytes",lambda r:update(r[1],3,r[1][3]+1)),
          ("base64",lambda r:update(r[1],4,"..")),("zlib",lambda r:update(r[1],4,"AAAA")),
          ("truncated zlib",lambda r:update(r[1],4,r[1][4][:-4])),
          ("concatenated zlib",lambda r:update(r[1],4,base64.b64encode(
             base64.b64decode(r[1][4])+zlib.compress(b"d")).decode())),
          ("expansion",lambda r:update(r[1],4,base64.b64encode(zlib.compress(b"a"*65536)).decode())),
          ("size cap",lambda r:update(r[1],3,INFLATE_LIMIT+1)),
          ("omitted summary",lambda r:r.pop()),("summary dimension",lambda r:r[-1][-2].pop()),
          ("false total",lambda r:update(r[-1][-1],1,r[-1][-1][1]+1)),
          ("false gap",lambda r:update(r[-1],11,0)),("fake bill",lambda r:update(r[-1],7,1<<125))]:
            self.bad("surface/"+tag,lambda:self.run("directed",base=change(doc,f)))
        # Check the byte ceiling with a small synthetic stream cap, not an enormous allocation.
        self.bad("wire/stream limit",lambda:Reader(doc,17).__enter__(),"large")

    def signed_rows(self):
        for name,fixture_name,key,op in [
            ("unpaid singleton","tie",(0,0,0),lambda a,l:swap(a,l["body"],1)),
            ("false singleton obstruction","tie",(0,0,0),lambda a,l:swap(a,l["flag"],1)),
            ("impossible singleton","tie",(0,0,0),lambda a,l:swap(a,l["body"],3)),
            ("peak","directed",(3,3,2),lambda a,l:swap(a,0,a[0]^1)),
            ("reversed peak sign","directed",(3,3,2),lambda a,l:swap(a,23,a[23]^128)),
            ("root duplicate","tie",(3,3,2),lambda a,l:swap(a,l["id"]+2,1)),
            ("absent root","tie",(3,3,2),lambda a,l:a.__delitem__(slice(l["id"],l["end"]))),
            ("occupancy","directed",(3,3,2),lambda a,l:swap(a,l["flag"],3)),
            ("low overflow","tie",(3,3,2),lambda a,l:swap(a,l["id"]+2,255)),
            ("repeated symbol","directed",(3,3,2),lambda a,l:swap(a,l["c"]+1,a[l["c"]])),
            ("high in permutation","directed",(3,3,2),lambda a,l:swap(a,l["p"],3)),
            ("padding","directed",(3,3,2),lambda a,l:swap(a,l["rank"],128)),
            ("unearned rank","directed",(3,3,2),lambda a,l:swap(a,l["rank"],7)),
            ("false pure","directed",(3,3,2),lambda a,l:swap(a,l["reverse"],1)),
            ("false pair","directed",(3,3,2),lambda a,l:swap(a,l["reverse"],2)),
            ("false high bit","directed",(3,3,2),lambda a,l:swap(a,l["reverse"],128)),
            ("empty occupied","tiny",(3,3,2),lambda a,l:swap(a,l["flag"],1)),
            ("cross without root","tiny",(3,3,2),lambda a,l:swap(a,l["reverse"],2)),
            ("zero steps","directed",(3,3,2),lambda a,l:swap(a,l["breaks"],0)),
            ("saturation lie","directed",(3,3,2),lambda a,l:swap(a,l["end"]-2,7)),
            ("earlier breakpoint","directed",(3,3,2),lambda a,l:swap(a,l["steps"]+3,0)),
            ("free edge","directed",(3,3,2),lambda a,l:swap(a,l["steps"]+1,1)),
            ("erase intermediate","directed",(3,3,2),lambda a,l:swap(a,l["steps"]+4,6)),
            ("negative headroom","directed",(3,3,2),lambda a,l:swap(a,l["steps"]+5,1)),
            ("tail data","directed",(3,3,2),lambda a,l:a.extend(b"\0")),
            ("cross root relabel","directed",(3,3,2),lambda a,l:swap(a,l["id"],0))]:
            x=edit(fixture(fixture_name,"interval.bnd"),key,op)
            self.bad("signed/"+name,lambda:self.run(fixture_name,base=x))

# Supplement attacks use a fresh END frame, including edits to point evidence.
def attack_extension(suite):
    def mutate(case,model,mode,rfn,why=None):
        rows=unframe(fixture(model,mode+".x"))
        rfn(rows)
        need(seal(rows)!=fixture(model,mode+".x"),("no mutation",case))
        suite.bad("recovery/"+case,lambda:suite.run(model,ext=seal(rows),mode=mode),why)
    def local(case,model,rfn,why=None,mode="min"):
        mutate(case,model,mode,lambda r:rfn(r[-2]),why)
    def point(case,model,rfn):
        local(case,model,lambda r:rfn(r[6][0][1][0]))
    mutate("header base","tiny","min",lambda r:update(r[0],3,"a"*64))
    mutate("header weight","tiny","min",lambda r:update(r[0],2,"f"*64))
    mutate("limit changed","directed","min",lambda r:update(r[0][5],3,500))
    mutate("forgot residual","directed","min",lambda r:r.pop(1))
    mutate("duplicate root","tiny","min",lambda r:r.insert(1,r[1]))
    mutate("missing final sum","signed","min",lambda r:r.pop())
    mutate("erase extra price","tiny","min",lambda r:update(r[-1],4,0))
    mutate("inflate closure work","tiny","all",lambda r:update(r[-1],6,1<<85))
    mutate("fake resolved uniform","tiny","sym",lambda r:update(r[-1][-1],0,0))
    mutate("partial main","directed","min",lambda r:update(r[1],3,1))
    local("missing signed denominator","tiny",lambda r:update(r[4],2,0))
    local("suppressed unknown type","tiny",lambda r:update(r,5,"b"*64))
    local("repeated type","tiny",lambda r:r[6].append(r[6][0]))
    local("missing positive member","tiny",lambda r:r[6][-1][1].pop(),"incomplete positive type")
    local("duplicate member","tiny",lambda r:update(r[6][-1][1],1,r[6][-1][1][0]))
    local("missing positive type","tiny",lambda r:r[6].pop())
    local("empty point list","tiny",lambda r:r[6][0][1].clear())
    local("decided type","directed",lambda r:r[6].append([3,[]]))
    local("support 0","tie",lambda r:update(r[6][0],0,0))
    local("type beyond root","tiny",lambda r:update(r[6][0],0,8))
    local("false query order","tiny",lambda r:r[6].reverse(),mode="trace")
    local("wrong word order","tiny",lambda r:r[6][-1][1].reverse(),mode="trace")
    local("no pre-query snapshot","tiny",lambda r:r[7].pop(0),mode="trace")
    local("premature stop","tiny",lambda r:(r[6].pop(),r[7].pop()),mode="trace")
    local("after exact stop","directed",lambda r:(r[6].append([1,[]]),r[7].append(r[7][0])),
          "query after certified stop","trace")
    point("wrong query","tiny",lambda t:update(t[0],-1,0))
    point("off-domain","tie",lambda t:update(t[0],0,5))
    point("invented rival","tiny",lambda t:update(t,1,3))
    point("negate the sign","tiny",lambda t:update(t,2,2))
    point("tie accepted","tie",lambda t:update(t,2,1))
    point("tie called defeat","tie",lambda t:update(t,2,2))
    point("logit change","tiny",lambda t:update(t,3,"a"*64))
    local("illegal exchange of labels","directed",lambda r:update(r[7][0],0,[[0,1,2]]),"false vertex")
    local("duplicate exchange label","directed",lambda r:update(r[7][0],0,[[0,0],[1,2]]))
    local("exchange label omitted","directed",lambda r:update(r[7][0],1,[[0,1]]))
    local("empty exchange block","directed",lambda r:update(r[7][0],1,[[],[2,1,0]]))
    local("class in wrong direction","signed",lambda r:update(r[7][0],1,[[0,1],[2,3],[4]]))
    local("false intermediate equality","signed",lambda r:(update(r[7][0][2],1,1),
          update(r[7][0][3],1,1)),"incorrect endpoint")
    local("only saturation","signed",lambda r:update(r[7][0],2,[r[7][0][2][-1]]))
    local("backtrace missing price","directed",lambda r:update(r[8][-1],2,0))
    local("fictitious charge","directed",lambda r:update(r[8][-1],2,3))
    local("bad selected rank","directed",lambda r:update(r[8][-1],0,[2,1,0]),"unsafe")
    local("duplicate in witness","directed",lambda r:update(r[8][-1],0,[1,1,0]))
    local("pass invalid padding","directed",lambda r:update(r[8][-1],1,15))
    local("witness omission","signed",lambda r:r[8].pop(2))
    local("wrong payoff","signed",lambda r:update(r[8],2,[list(range(5)),0,0]),"payoff")
    local("empty minimality","tiny",lambda r:update(r,9,[]))
    local("missing pivot","tiny",lambda r:r[9][1].pop())
    local("shifted pivot","tiny",lambda r:update(r[9][1][0],1,99))
    local("overclaim pivot","tiny",lambda r:update(r[9][1][0],2,r[9][1][0][2]+1))
    local("wrong sensitive type","tiny",lambda r:update(r[9][1][0],0,7))
    local("unearned universal","tiny",lambda r:update(r,9,["closure"]))
    local("unsolicited claim","tiny",lambda r:update(r,9,["closure"]),mode="sufficient")
    suite.bad("recovery/downgrade",lambda:suite.run("tiny",mode="min",ext=fixture("tiny","sufficient.x")),
              "downgraded")
    suite.bad("recovery/no supplement",lambda:suite.run("tiny",mode="all"))
    suite.bad("recovery/unnamed strength",lambda:suite.run("tiny",ext=fixture("tiny","all.x")))
    suite.bad("recovery/stale proof",lambda:suite.run("signed",base=fixture("signed","weaker.bnd"),
              mode="min",ext=fixture("signed","min.x")),"supplement binding")


def attack_pair(suite):
    name="pair-9-2"
    W=fixture(name,"model.f32")
    packet=fixture(name,"pair.t3")
    for key,fn in [
        ("shared letter",lambda r:update(r[1][2],1,[2,3])),
        ("duplicate pair",lambda r:update(r[1][2],1,[0,2])),
        ("order direction",lambda r:r[1][2][0].reverse()),
        ("identity split",lambda r:update(r[1][2],0,[0,0])),
        ("odd missing",lambda r:r[2][1].pop(3)),
        ("axis lower",lambda r:update(r[2][2],2,76)),
        ("rank upper",lambda r:update(r[2][1],1,70)),
        ("wrong integer threshold",lambda r:update(r[2],3,6)),
        ("one cut reversal",lambda r:update(r[2],4,0)),
        ("wrong occupancy",lambda r:update(r[0][-1],2,1)),
        ("threshold tree",lambda r:update(r[0],4,"ordered-split"))]:
        suite.bad("matching/"+key,lambda:check_matching(W,change(packet,fn),sha(W),suite.rt))
    # A header for the whole domain is not a certificate for the single template root.
    suite.bad("matching/whole domain",lambda:suite.run("directed",base=packet))


def real_resubmit(suite):
    # Change the required property but also repair the cost accounting.
    # The last remaining hurdle must be the named-closure obligation.
    rows=unframe(fixture(62014,"min.x"))
    rows[0][4]="all"
    for row in rows[1:-1]:
        row[9]=["closure"]
    rebill(rows)
    suite.bad("real/named overclaim",lambda:suite.run(62014,mode="all",ext=seal(rows)),
              "unclosed named support")
    # Supply the ORIGINAL (sufficient but not minimal) history as a new proof.
    records=unframe(fixture(62017,"trace.x"))
    for r in records[1:-1]:r[7]=r[7][-1:]
    records[0][4]="sufficient"
    rebill(records)
    paid=suite.run(62017,mode="sufficient",ext=seal(records))["point_records"]
    need(paid==7,"nonminimal positive control")
    old=unframe(fixture(62017,"min.x"))
    records[0][4]="min"
    for row,small in zip(records[1:-1],old[1:-1],strict=True):
        if row[1:4]==[13,13,3]:
            row[9]=["exhaust"]
        else:row[9]=small[9]
    rebill(records)
    suite.bad("real/false minimum after relabelling",lambda:suite.run(62017,mode="min",ext=seal(records)),
              "cheaper compatible certificate")
    # Real forced-positive class contains BOTH orientations of its two-symbol support.
    rows=unframe(fixture(62027,"min.x"))
    cut=[e for r in rows[1:-1] for e in r[6] if len(e[1])>1]
    need(len(cut)==1,"unique double")
    cut[0][1].pop()
    rebill(rows)
    suite.bad("real/delete a true positive",lambda:suite.run(62027,mode="min",ext=seal(rows)),
              "incomplete positive")


def rebill(rows):
    from math import prod
    def charge(g):return prod(len(a)+1 for a in g)
    states=points=0
    for t in rows[1:-1]:
        states+=sum(charge(g) for s in t[7] for g in s[:2])+charge(t[7][-1][0])
        if t[9] and t[9][0]=="force":states+=sum(charge(g) for _,_,_,g in t[9][1])
        points+=sum(len(p) for _,p in t[6])
    rows[-1][4]=points
    rows[-1][6]=states

def threshold_and_costs(suite):
    from ..rankcheck.scans import classify
    from ..rankcheck.native import interval,grid_table,np
    from ..rankcheck.extensions import group_cost
    from ..rankcheck.rules import MAX_STATE_TOTAL,MAX_NODES
    from ..rankcheck.logic import Language
    native=suite.rt[1]
    x=np.array([[0,1]],np.uint8)
    trials=0
    for pos,neg in [(15,-200),(16,-200),(-30,15),(-30,16),(0,0),(16,-16),(-16,16),
                    (1,-1),(-1,1),(-(1<<42),1<<42)]:
        expected=int(pos>=16)-int(neg>=16)
        g=np.zeros((2,2,2,2),np.int64)
        g[0,:,:,0]=[pos,neg]
        need(classify(g,x,1).tolist()==[expected],"point threshold")
        scores=np.zeros((2,2),np.int64)
        p=np.zeros((2,2,2,2),np.int64)
        b=np.zeros((2,2,2,2,2),np.int64)
        b[1,0,0,:]=[pos,neg]
        mask=np.zeros((2,2,3,2),np.uint64)
        proof=np.zeros((2,2,2,7),np.int16)
        proof[1,:,0,2::2]=int(pos>=16)
        def probe():
            return native.panel(2,2,1,5,scores,grid_table(),interval(2),p,b,proof,
                                mask,np.zeros(5,np.uint64))
        need(probe()==0 and int(mask[1,1,0,0])==int(mask[1,0,2,0])==int(neg>=16),"native signed threshold")
        if pos<16:
            proof[1,1,0,2]=1
            need(probe()!=0,"wrongly accepted threshold")
        trials+=1
    # Fixed caps must be checked before accepting or executing an oversized claim.
    suite.bad("quota/quotient state",lambda:group_cost(20,[[i] for i in range(20)],set(),Counter()))
    suite.bad("quota/whole state",lambda:group_cost(1,[[0]],set(),Counter(states=MAX_STATE_TOTAL)))
    meter=Meter()
    meter.nodes=MAX_NODES
    suite.bad("quota/deletion search",lambda:Language(2,[1],meter).frontier())
    suite.bad("quota/global work",lambda:suite.run("tiny",total=1<<20))
    # m=4,n=3, equality in the last two budgets does not imply one-cut equality.
    loc=Local(None,(4,4,3),({1,4,7,8,11},{4,7,8,11},{1:[(0,0,0,4)]},
                            [57,6,1],"x"),Meter(),Counter())
    part=[[0],[1],[2],[3]]
    correct=[part,part,[0,1,19,19],[0,8,19,19]]
    left,right=loc.snapshot(correct)
    need(left[-1]==right[-1] and left!=right,"counterexample at one cut")
    fake=["R",4,4,3,[57,6,1],"x",[],[correct],[],[]]
    suite.bad("logic/full only",lambda:loc.verify(fake,"sufficient"),"not equal on all budgets")
    # Equal values under uniform weights cannot be promoted to named or symmetric claims.
    low={1,2,4,12,25,26};high=low-{12}
    loc=Local(None,(5,5,3),(low,high,{12:[(2,2,3,5)]},[0,0,0],""),Meter(),Counter())
    val=loc.values(low)[0]
    need(val==loc.values(high)[0],"control")
    suite.bad("logic/false symmetry",lambda:loc.minimum(["force",[]],val,"sym"),"rank languages")
    loc=Local(None,(2,2,2),({1,3},{3},{1:[(0,0,2)]},[1,2,1],""),Meter(),Counter())
    need(loc.values(loc.weak)[1]==loc.values(loc.strong)[1],"equal rank words control")
    suite.bad("logic/false named",lambda:loc.minimum(["closure"],[0,1],"all"),"unclosed")
    return trials


def positive_controls(suite):
    results={}
    for tag in ("directed","signed","tiny","tie","limit"):
        first=suite.run(tag)
        conservative=suite.run(tag,base=fixture(tag,"weaker.bnd"))
        need(all(a<=c and d<=b for a,b,c,d in zip(conservative["lower"],conservative["upper"],
             first["lower"],first["upper"])),"weaker bounds")
        results["weak_"+tag]=conservative["simultaneous_gap"]
    # Different representative orders within exchange classes give valid witnesses.
    raw=fixture("directed","min.x")
    rows=unframe(raw)
    for endpoints in rows[1][7]:
        for groups in endpoints[:2]:
            for block in groups:block.reverse()
    for order,z,fee in rows[1][8]:
        for i,t in enumerate(order):
            if t<2:order[i]=1-t
    alternate=seal(rows)
    need(alternate!=raw,"alternative witness must differ")
    results["alternative_witness"]=suite.run("directed",mode="min",ext=alternate)["exact"]
    # Use a different sound proof rule to establish the same minimality.
    r=unframe(fixture("tiny","min.x"))
    for row in r[1:-1]:row[9]=["exhaust"]
    rebill(r)
    results["cheaper_search"]=suite.run("tiny",mode="min",ext=seal(r))["minimum_points"]
    # No criterion demands that unused positive flags be included or that
    # the producer use its original compression level.
    r=unframe(fixture("signed","interval.bnd"))
    for line in r[1:-1]:
        line[4]=base64.b64encode(zlib.compress(zlib.decompress(base64.b64decode(line[4])),0)).decode("ascii")
    results["recompressed"]=suite.run("signed",base=seal(r))["upper"]
    return results


def run(save):
    with runtime() as rt:
        suite=Suite(rt)
        suite.weights()
        suite.surface()
        suite.signed_rows()
        attack_extension(suite)
        attack_pair(suite)
        real_resubmit(suite)
        arithmetic=threshold_and_costs(suite)
        positive=positive_controls(suite)
        result=dict(cases=suite.results,categories=dict(Counter(k.split("/")[0] for k in suite.results)),
                    outcomes=dict(Counter(v[0] for v in suite.results.values())),
                    numeric_edges=arithmetic,accepted_controls=positive)
        put(HERE/"attacks.json",result,save)
        print(result["categories"],result["outcomes"],result["accepted_controls"])


if __name__=="__main__":run("--save" in sys.argv)
