"""Compare the two proposed weighted-value algorithms with explicit marked subsets.
Use only the pure synthetic functions. Do not import model or experiment drivers.
"""
import ast
from itertools import combinations_with_replacement,permutations,product
from random import Random
from hashlib import sha256
from fixed_game import HERE,affinity,require,store,Counter


def api():
    signatures={}
    env={"require":require}
    for name in ("weighted.py","weighted_fast.py"):
        raw=(HERE.parent/name).read_bytes()
        signatures[name]=sha256(raw).hexdigest()
        tree=ast.parse(raw)
        selected=[]
        for node in tree.body:
            if isinstance(node,ast.ImportFrom) and node.level:
                continue
            if isinstance(node,ast.ImportFrom):
                require(node.module in ("collections","bisect","heapq"),"unexpected dependency")
            else:require(isinstance(node,(ast.FunctionDef,ast.ClassDef,ast.Expr)),"unexpected top level")
            selected.append(node)
        exec(compile(ast.Module(body=selected,type_ignores=[]),name,"exec"),env)
        if name=="weighted.py":
            env["direct"]=env.pop("curve")
            env.pop("bound")
    return env,signatures


def truth_table(roots):
    """Offer each adversarial root mask separately, retaining all legal answer orders."""
    n=sum(map(len,roots))
    h=len(roots)
    answers={}
    for positions in product(*(range(1,1<<len(row)) for row in roots)):
        amount=sum(mask.bit_count() for mask in positions)
        tail=sorted((sum(x for j,x in enumerate(root) if not mask>>j&1) for mask,root
                    in zip(positions,roots,strict=True)),reverse=True)+[0]
        for e in range(h+1):
            pair=(sum(tail[:e]),tail[e])
            for s in range(amount,n+2):
                if (s,e) not in answers or pair<answers[s,e]:
                    answers[s,e]=pair
    return answers


def policy_score(roots,priorities,policy):
    hidden=[list(items) for items in priorities]
    live=[set(range(len(r))) for r in roots]
    def score(i):
        row=[roots[i][t] for t in live[i]]
        return sum(sorted(row)[:-1]) if len(row)>1 else -1
    def choose(i,labels):
        require(set(labels)==live[i] and len(labels)>1,"invalid leaf request")
        require(score(i)==max(score(j) for j in range(len(roots))),"priority violation")
        response=hidden[i].pop(0)
        require(response in live[i],"not an obstacle")
        live[i].remove(response)
        if not hidden[i]:live[i].clear()
        return response,bool(hidden[i])
    values=list(policy(roots,choose))
    require(len(values)<=sum(map(len,roots))-len(roots)+1,"too many actions")
    return tuple(values[min(j,len(values)-1)] for j in range(sum(map(len,roots))+2))


def trajectories(roots,methods,counts):
    h=len(roots)
    n=sum(map(len,roots))
    expected=truth_table(roots)
    banks={}
    for priorities in product(*[[p for count in range(1,len(r)+1)
           for p in permutations(range(len(r)),count)] for r in roots]):
        size=sum(map(len,priorities))
        pay=policy_score(roots,priorities,methods["anytime"])
        banks.setdefault(size,set()).add(pay)
        counts["fixed_answer_orders"]+=1
    for s in range(h,n+2):
        trajectories=[row for key,choices in banks.items() for row in choices if key<=s]
        worst=tuple(map(min,zip(*trajectories,strict=True)))
        verify(roots,s,methods,counts,expected)
        for b,val in enumerate(worst):
            e=min(h,max(0,b+h-s))
            require(expected[s,e][0]==val,(roots,s,b,"policy discrepancy"))
            counts["stopping_points"]+=1
    return banks


def verify(roots,s,methods,counts,expected=None):
    direct=methods["direct"](roots,s)
    quick=methods["curve"](roots,s)
    require(quick==[(x,t) for x,t,d in direct],"sweep threshold or cost differs")
    h=len(roots)
    for e,(x,t,d) in enumerate(direct):
        if expected is not None:
            require((x,t)==expected[s,e],(roots,s,e,"brute marker mismatch"))
        remaining=[sum(sorted(row)[:len(row)-count]) for row,count in zip(roots,d,strict=True)]
        require(sum(sorted(remaining,reverse=True)[:e])==x and sum(d)<=s,"witness differs")
        require(methods["replay"](roots,s,s-h+e,x,t,d),"invalid direct certificate")
        counts["certificates"]+=1
    counts["profiles"]+=1


def uniform(h,N,s,b):
    if not h:return 0
    e=max(0,b+h-s)
    q,z=divmod(max(0,h*N-s),h)
    return min(h,e)*q+min(e,z)


def run():
    affinity()
    methods,signatures=api()
    counts=Counter()
    for n in range(1,6):
        for h in range(1,min(3,n)+1):
            for sizes in combinations_with_replacement(range(1,n+1),h):
                if sum(sizes)!=n:continue
                for w in product((0,1,2),repeat=n):
                    pos=0
                    roots=[]
                    for width in sizes:
                        roots.append(w[pos:pos+width])
                        pos+=width
                    trajectories(roots,methods,counts)
                    counts["labelled_inputs"]+=1
    for r in range(1,7):
        for N in range(1,9):
            for s in range(r*N+2):
                curves={h:methods["curve"]([[1]*N]*h,s) for h in range(min(r,s)+1)}
                for b in range(r*N+2):
                    totals=[]
                    for h,curve in curves.items():
                        val=uniform(h,N,s,b)
                        require(curve[min(h,max(0,b+h-s))][0]==val,"homogeneous formula")
                        totals.append((r-h)*N+val)
                        counts["uniform_cases"]+=1
                    if r<=s:require(min(totals)==totals[-1],"worst initial count")
    rng=Random(210831)
    for _ in range(320):
        h=rng.randint(0,8)
        rows=[[rng.choice((0,1,1,2,3,5,rng.getrandbits(280))) for _ in range(rng.randint(1,8))] for _ in range(h)]
        s=rng.randint(h,sum(map(len,rows))+3)
        verify(rows,s,methods,counts)
        counts["large_integer_profiles"]+=1
    case=trajectories([(3,3,3),(4,4)],methods,counts)
    times=[y for k,curves in case.items() if k<=3 for y in curves]
    target=tuple(map(min,zip(*times,strict=True)))
    require(target[:4]==(0,0,4,6) and target not in times,"fixed hidden adversary")
    return dict(source=signatures,tests=counts,
             counterexample=dict(all_curves=sorted(times),pointwise=target,simultaneously_realized=False))


if __name__=="__main__":
    result=run()
    store("solver_check.json",result)
    print(result)
