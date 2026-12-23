"""Check extremal path potentials with no solver calls and no floating point."""
from ...phase3c import arithmetic as fp
from ...phase3c.checker import require


def _precision(y):
    if not y:
        return 0
    y=abs(y)
    return (y//(y & -y)).bit_length()


def _active(n,edges,mode):
    require(type(n) is int and n>=2,"vertex count")
    out=[[] for _ in range(n)]
    inc=[[] for _ in range(n)]
    for a,b,w in edges:
        require(type(a)==type(b)==type(w)==int and 0<=a<b<n and abs(w)<=fp.MAX
                and fp.rn(w)==w,"input graph")
        out[a].append(b)
        inc[b].append(a)
    def seen(start,adj):
        stack=[start]
        marked={start}
        while stack:
            for x in adj[stack.pop()]:
                if x not in marked:
                    marked.add(x)
                    stack.append(x)
        return marked
    live=seen(0,out)&seen(n-1,inc)
    require(n-1 in live,"empty graph language")
    extra=(mode=="ordered")
    arc=[]
    for a,b,w in edges:
        if a in live and b in live:
            arc.append((a+extra,b+extra,w))
            if mode=="any":
                arc.append((a,b,0))
    end=n+extra+int(mode in ("ordered","prefix"))-1
    for x in sorted(live):
        if extra:
            arc.append((0,x+1,0))
        if mode in ("prefix","ordered"):
            arc.append((x+extra,end,0))
    return arc,{0,end}|{x+extra for x in live},end


def verify(n,edges,mode,proof):
    """Verify a claim about all paths for trusted graph and reduction policy."""
    edges=list(edges)
    require(mode in ("final","prefix","ordered","any"),"mode")
    require(type(proof) is dict and set(proof)=={"mode","max","min","max_bits","max_abs",
            "exact","bit_witness","range_witness"} and proof["mode"]==mode,"certificate")
    arcs,live,end=_active(n,edges,mode)
    absolute=required=0
    for section,orientation in (("max",1),("min",-1)):
        p=proof[section]
        require(type(p) is dict and set(p)=={"start","stop"},"potential fields")
        left,right=p["start"],p["stop"]
        for table in (left,right):
            require(type(table) is list and len(table)==end+1 and
                    all(type(v) is int if i in live else v is None for i,v in enumerate(table)),
                    "potential argument")
        require(left[0]==0 and right[end]==0,"source and sink")
        reached={0}
        co={end}
        for a,b,w in arcs:
            f=orientation*(left[b]-left[a]-w)
            r=orientation*(right[a]-right[b]-w)
            require(f>=0 and r>=0,"infeasible potential")
            if f==0:
                reached.add(b)
            if r==0:
                co.add(a)
            val=left[a]+w+right[b]
            absolute=max(absolute,abs(val))
            required=max(required,_precision(val))
        require(reached==co==live,"potentials have untight vertices")
    require(type(proof["max_abs"]) is int and proof["max_abs"]==absolute and
            type(proof["max_bits"]) is int and proof["max_bits"]==required,"wrong bound")
    for field,func,target in (("bit_witness",_precision,required),("range_witness",abs,absolute)):
        walk=proof[field]
        require(type(walk) is list and 0<len(walk)<len(live),"witness length")
        x=0
        total=0
        for e in walk:
            require(type(e) is int and 0<=e<len(arcs),"nonexistent edge")
            a,b,w=arcs[e]
            require(a==x,"disconnected witness")
            x=b
            total+=w
        require(x==end and func(total)==target,"witness not tight")
    require(proof["exact"] is (required<=24 and absolute<=fp.MAX),"decision")
    return True
