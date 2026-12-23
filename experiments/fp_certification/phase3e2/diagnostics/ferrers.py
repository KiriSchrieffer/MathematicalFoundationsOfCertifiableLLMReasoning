"""Split costs on binary matrices with nested positive row neighborhoods.

All labels are oracle inputs to this mathematical optimization. Computing a
truth-labelled matrix is deliberately outside the budget. In a deployable
proof system the labels must instead be obtained and certified independently.
"""
from dataclasses import dataclass
from itertools import combinations


def check(ok, why):
    if not ok:
        raise ValueError(why)


@dataclass(frozen=True)
class Plan:
    rows: int           # paid row nodes (not number of distinct original rows)
    cols: int           # paid column nodes
    value: int
    corners: tuple      # ordered, zero-based row and one-based column count

    def cost(self, row_weight=1, col_weight=1):
        return self.rows*row_weight + self.cols*col_weight


class Matrix:
    """Sort an unweighted or nonnegative-integer-weighted Ferrers predicate."""
    def __init__(self, accept, weight=None):
        n,m = len(accept),len(accept[0])
        check(n>=1 and m>=1 and all(len(row)==m for row in accept),"matrix shape")
        check(all(value in (0,1) for row in accept for value in row),"binary labels")
        if weight is None:
            weight=[[1]*m for _ in accept]
        check(len(weight)==n and all(len(row)==m for row in weight) and
              all(type(x) is int and x>=0 for row in weight for x in row),"nonnegative weights")
        self.row_order=sorted(range(n),key=lambda i:sum(accept[i]))
        self.col_order=sorted(range(m),key=lambda j:-sum(row[j] for row in accept))
        self.degree=[sum(accept[i]) for i in self.row_order]
        for r,i in enumerate(self.row_order):
            check(all(bool(accept[i][j])==(c<self.degree[r]) for c,j in enumerate(self.col_order)),
                  "non-nested positive neighborhoods")
        self.turns=tuple((i,di) for i,di in enumerate(self.degree)
                         if di and (not i or self.degree[i-1]<di))
        self.n,self.m=n,m
        # Integral weights P[i,c] of [i,n) x [0,c).
        self.P=[[0]*(m+1) for _ in range(n+1)]
        for i in reversed(range(n)):
            running=0
            for c,j in enumerate(self.col_order,1):
                running+=weight[self.row_order[i]][j]
                self.P[i][c]=running+self.P[i+1][c]

    def plans(self, max_corners=None):
        """Best candidates per pair (row cuts, column cuts), any choice of subsets.

        State (a,j) records whether row zero is touched and label j is the
        last chosen original turn. Appending a turn uses only the last column.
        """
        out={(0,0):(0,None)}
        limit=len(self.turns) if max_corners is None else min(max_corners,len(self.turns))
        states={}
        for k in range(1,limit+1):
            current={}
            for j,(r,c) in enumerate(self.turns):
                if k==1:
                    current[int(r==0),j]=(self.P[r][c],(j,None))
                else:
                    for (a,i),(value,indices) in states.items():
                        if i>=j:
                            continue
                        gain=self.P[r][c]-self.P[r][self.turns[i][1]]
                        if (a,j) not in current or current[a,j][0]<value+gain:
                            current[a,j]=(value+gain,(j,indices))
            for (a,j),(value,indices) in current.items():
                b=int(self.turns[j][1]==self.m)
                key=k-a,k-b
                if key not in out or out[key][0]<value:
                    out[key]=value,indices
            states=current
        plans=[]
        for key,(value,path) in out.items():
            turns=[]
            while path is not None:
                index,path=path
                turns.append(self.turns[index])
            plans.append(Plan(*key,value,tuple(reversed(turns))))
        return tuple(plans)

    def leaves(self, plan):
        """Return (accept, original row subset, original column subset) in peel order."""
        rectangles=[]
        row,col=0,0
        def append(yes,a,b,c,d):
            if a<b and c<d:
                rectangles.append((yes,tuple(self.row_order[a:b]),tuple(self.col_order[c:d])))
        for i,w in plan.corners:
            check(row<=i<self.n and col<w<=self.m and w<=self.degree[i],"invalid corner")
            append(False,row,i,col,self.m)
            append(True,i,self.n,col,w)
            row,col=i,w
        append(False,row,self.n,col,self.m)
        check(len(rectangles)==1+plan.cost(),"split cost")
        return rectangles


def optimum(plans, budget=None, *, row_budget=None, col_budget=None, row_weight=1, col_weight=1):
    check(row_weight>=0 and col_weight>=0,"negative price")
    def ok(plan):
        return ((budget is None or plan.cost(row_weight,col_weight)<=budget) and
                (row_budget is None or plan.rows<=row_budget) and
                (col_budget is None or plan.cols<=col_budget))
    return max((p for p in plans if ok(p)),key=lambda p:(p.value,-p.cost(row_weight,col_weight),-p.cost()))


def depth_support(positive, blockers, axes):
    """Least unrestricted axis-split depth needed to isolate positive from blockers.

    An axis cut fixes that coordinate to the target. Return the indices of one
    minimum hitting set. Labels used only to characterize the oracle optimum.
    """
    differences=[{i for i,(a,b) in enumerate(zip(positive,y,strict=True)) if a!=b} for y in blockers]
    check(all(differences),"target under a negative label")
    variables=[i for i,axis in enumerate(axes) if len(axis)>1]
    for size in range(len(variables)+1):
        for choice in combinations(variables,size):
            if all(any(i in diff for i in choice) for diff in differences):
                return choice
    raise ValueError("unreachable blocker")


def forest_curve(curves):
    """Multiple disjoint parent cells, one unit per extra binary split."""
    values=[0]
    for curve in curves:
        check(curve and all(x<=y for x,y in zip(curve,curve[1:])),"non-monotone profile")
        result=[0]*(len(values)+len(curve)-1)
        for i,x in enumerate(values):
            for j,y in enumerate(curve):
                result[i+j]=max(result[i+j],x+y)
        values=result
    return values
