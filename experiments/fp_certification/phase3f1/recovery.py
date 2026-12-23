"""Independent attack on the exact stopping, exchange and point-cost claims.

Only the new residual sign computation and its fixed root coordinates are used to
propose the reference values. Prior solution files are compared afterwards.
"""
from collections import Counter,defaultdict
from itertools import combinations
from math import comb
import sys,json
from .base import need,receipt,OUT,records
from .language import Language,atoms


def key(r):return tuple(r[t] for t in ("seed","q","m","n"))


def key_table(name):
    a=records(name)
    m={key(r):r for r in a}
    need(len(a)==len(m)==256,name)
    return m


def check_groups(m,H,G):
    # Test transpositions with a representative on actual edges, not just edge counts.
    if sorted(i for group in G for i in group)!=list(range(m)) or not all(G):return False
    for group in G:
        a=1<<group[0]
        for t in group[1:]:
            b=1<<t
            if any((h^((a|b) if bool(h&a)!=bool(h&b) else 0)) not in H for h in H):return False
    return True


def rank_word(order,accept,neg,m,n,b,score):
    if sorted(order)!=list(range(m)) or set(accept)-{0,1} or len(accept)!=m:return False
    price=0
    for j in range(1,m):price+=int(accept[j]!=accept[j-1])
    if price>b:return False
    live=set(neg)
    res=0
    for i in reversed(range(m)):
        killed={e for e in live if e&(1<<order[i])}
        if killed and accept[i]:return False
        live-=killed
        if accept[i]:res+=(i+1)**n-i**n
    return not live and res==score


def maximum_union(m,n,H):
    # A support can be covered if at least one candidate last label has no
    # completed obstruction there. Count words of each size by finite differences.
    Z=0
    for d in range(1,min(n,m)+1):
        ways=sum((-1)**(d-j)*comb(d,j)*j**n for j in range(d+1))
        for seq in combinations(range(m),d):
            h=sum(1<<t for t in seq)
            blocked=0
            x=h
            while x:
                if x in H:blocked|=x
                x=(x-1)&h
            if blocked!=h:Z+=ways
    return Z


def apply_queries(entries,pool,weak,strong):
    J,K=set(weak),set(strong)
    for h,claims in entries:
        if not claims or h not in J-K:return None
        whole=set(pool[h])
        if len(whole)!=len(pool[h]):return None
        for seq,j,sg,digest in claims:
            tag=(tuple(seq),j,sg,digest)
            if tag not in whole:return None
            whole.remove(tag)
        if any(sg<1 for _,_,sg,_ in claims):
            K.add(h)
        elif whole:
            return None
        else:J.remove(h)
    return J,K


def run(save):
    data=json.loads((OUT/"residuals.json").read_bytes())["roots"]
    proposed={}
    checks=Counter()
    byshape=defaultdict(Counter)
    sizes=Counter()
    samples={}
    # Recompute first. Do not take values, or class partitions, as solver inputs.
    for r in data:
        seed,q,m,n=r["key"]
        metrics=byshape["4-64" if seed<=61096 else "5-64"]
        k=4 if seed<=61096 else 5
        J,H,K=(frozenset(r[t]) for t in ["inner","true_edges","outer"])
        computed={}
        for name,family in [("truth",H),("inner",J),("outer",K)]:
            if family not in computed:
                model=Language(m,family)
                computed[family]=model.values(n)
                frontier=model.frontier()
                sizes["distinct_root_families"]+=1
                if name=="truth":
                    sizes.update(model.stats)
                    sizes["peak_subsets"]=max(sizes["peak_subsets"],model.stats["subsets"])
                    sizes["largest_frontier"]=max(sizes["largest_frontier"],len(frontier))
                    sizes["several_nondominated_words"]+=int(len(frontier)>1)
                    if len(frontier)>1 and "incomparable" not in samples:
                        samples["incomparable"]=[r["key"],list(frontier)]
        V=computed[H]
        need(all(i<=g<=o for i,g,o in zip(computed[J],V,computed[K],strict=True)),"monotone")
        pool=defaultdict(list)
        for typ,x,j,t,logits in r["open"]:pool[typ].append((tuple(x),j,t,logits))
        need(J-K<=pool.keys(),"ambiguous lists")
        sensitive={}
        point_lower=0
        for h in J-K:
            alternative=Language(m,H^{h}).values(n)
            checks["type_interventions"]+=1
            if alternative!=V:
                sensitive[h]=alternative
                point_lower+=1 if h in H else len(pool[h])
        Z=maximum_union(m,n,H)
        D=comb(k-1,n)
        need(D*V[-1]<=D*Z<=m**n*D-r["count"],"independent access")
        metrics["numeric"]+=(V[-1]-computed[J][-1])*D
        metrics["joint"]+=(Z-V[-1])*D
        metrics["point_lower"]+=point_lower
        proposed[tuple(r["key"])]=(r,J,H,K,pool,computed,sensitive,point_lower,Z)
    # Only now compare with the archived proposals, values and evidence records.
    prior=key_table("optimal/roots.gz")
    signs=key_table("supports/signs.gz")
    cert=key_table("refinement/proofs.gz")
    minimal={tuple(r["key"]):r for r in records("refinement/point_minimum.gz")}
    need(set(prior)==set(signs)==set(cert)==set(minimal)==set(proposed),"same roots")
    for idx,bundle in proposed.items():
        seed,q,m,n=idx
        r,J,H,K,pool,computed,sensitive,lower,Z=bundle
        reference=prior[idx]
        g=signs[idx]
        p=cert[idx]
        mini=minimal[idx]
        metrics=byshape[reference["shape"]]
        need(g["labels"]==r["signs"] and sorted(J)==g["inner"] and sorted(H)==reference["edges"]
             and sorted(K)==g["outer"] and r["count"]==reference["nonpositive"],"new support audit")
        for tag,family in [("truth",H),("inner",J),("outer",K)]:
            need(computed[family]==tuple(reference[tag]["values"]),"independent curves")
            need(check_groups(m,family,reference[tag]["groups"]),"permutation orbit")
            checks["partitions"]+=1
        final=apply_queries(p["history"],pool,J,K)
        need(final is not None and sorted(final[0])==p["final_lower_edges"] and
             sorted(final[1])==p["final_upper_edges"],"charged queries")
        need(computed[J]==tuple(p["initial_lower"]) and computed[K]==tuple(p["initial_upper"]),"original values")
        # Replay greedy stopping, requiring all paid types in published lexicographic order.
        j0,k0=set(J),set(K)
        for tag,claims in p["history"]:
            need(Language(m,j0).values(n)!=Language(m,k0).values(n),"late stop")
            need(tag==min(j0-k0,key=lambda z:(z.bit_count(),tuple(atoms(z)))),"type selection")
            expect=[]
            for seq,rival,t,logits in sorted(pool[tag]):
                expect.append([list(seq),rival,t,logits])
                if t!=1:break
            need(claims==expect,"label selection")
            j0,k0=apply_queries([[tag,claims]],pool,j0,k0)
        need(final==(j0,k0),"point transcript")
        small=apply_queries(mini["kept"],pool,J,K)
        need(small is not None,"insufficient point history")
        V=computed[H]
        for lo,hi in [final,small]:
            need(hi<=H<=lo and Language(m,lo).values(n)==V==Language(m,hi).values(n),"T1b stopping")
        need(V==tuple(p["optimum"]) and len(V)==len(p["witnesses"]),"optimality")
        for i,(order,z) in enumerate(p["witnesses"]):
            need(rank_word(order,z,final[0],m,n,i,V[i]),"rank witness")
            checks["budget_witnesses"]+=1
            # A syntactic attack preserving the reported value and price.
            bad=order.copy()
            if m>1:
                bad[-1]=bad[0]
                need(not rank_word(bad,z,final[0],m,n,i,V[i]),"duplicate accepted")
                checks["malformed_words_rejected"]+=1
        need(set(sensitive)=={x[0] for x in mini["necessary"]}=={x[0] for x in mini["kept"]},"pivotal support")
        need(sum(len(t) for h,t in mini["kept"])==lower==mini["points"],"minimum point proof")
        for h,b,old,new in mini["necessary"]:
            need(V[b]==old!=new==sensitive[h][b],"pivotal witness")
        # Remove each paid point and verify the information no longer forces the curves.
        for i,(h,claims) in enumerate(mini["kept"]):
            for j in range(len(claims)):
                fewer=claims[:j]+claims[j+1:]
                others=mini["kept"][:i]+mini["kept"][i+1:]
                if fewer:others.append([h,fewer])
                trial=apply_queries(others,pool,J,K)
                if trial:
                    need(Language(m,trial[0]).values(n)!=Language(m,trial[1]).values(n),"still sufficient")
                else:
                    # A partially audited positive type remains unresolved.
                    trial=apply_queries(others[:-1],pool,J,K)
                    need(trial and Language(m,trial[0]).values(n)!=Language(m,trial[1]).values(n),"partial positive")
                checks["point_removals"]+=1
        paid=sum(len(t) for h,t in p["history"])
        metrics["paid_points"]+=paid
        metrics["verified_minimum"]+=lower
        metrics["residuals"]+=1
        metrics["joint_positive_roots"]+=int(Z>V[-1])
        metrics["unsettled_types_after_stop"]+=len(final[0]-final[1])
        if paid>lower:samples["redundant"]=list(idx)
    need(not check_groups(3,{1,2,5},[[0,1],[2]]),"non-equivalent grouping")
    checks.update(sizes)
    result=dict(summary=dict(checks),shapes=dict(byshape),examples=samples)
    receipt("recovery.json",result,save)
    print(result)


if __name__=="__main__":run("--save" in sys.argv)
