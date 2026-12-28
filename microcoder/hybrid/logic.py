"""Pure bounded typed stack language and example-driven candidate search."""
from dataclasses import dataclass
from itertools import product
import random
class PlanError(ValueError):pass
LIST=("positive","negative","even","odd","above","below","atleast","atmost","nonzero","square","absolute","negate","reverse","sort","unique","changes","prefixsum","offset","dropfirst","droplast")
RED=("sum","count","minimum","maximum","first","last","product")
BIN=("plus","minus","times","minof","maxof","greater","less","equal")
L,I,B="list","int","bool"
LIMIT=10**12
def kind(v):
 if type(v) is bool:return B
 if type(v) is int:return I
 if type(v) in (tuple,list) and all(type(x) is int for x in v):return L
 raise PlanError("unsupported value")
def norm(v):
 k=kind(v)
 if k==L:
  if len(v)>64 or any(abs(x)>LIMIT for x in v):raise PlanError("bounds")
  return tuple(v)
 if k==I and abs(v)>LIMIT:raise PlanError("bounds")
 return v
def inputs(xs,k):
 if type(xs) is not list or len(xs)>32 or any(type(x) is not int or abs(x)>100 for x in xs) or type(k) is not int or abs(k)>100:raise PlanError("input outside supported bounds")
 return tuple(xs),k
def listop(op,a,k):
 if op=="positive":b=[x for x in a if x>0]
 elif op=="negative":b=[x for x in a if x<0]
 elif op=="even":b=[x for x in a if x%2==0]
 elif op=="odd":b=[x for x in a if x%2!=0]
 elif op=="above":b=[x for x in a if x>k]
 elif op=="below":b=[x for x in a if x<k]
 elif op=="atleast":b=[x for x in a if x>=k]
 elif op=="atmost":b=[x for x in a if x<=k]
 elif op=="nonzero":b=[x for x in a if x!=0]
 elif op=="square":b=[x*x for x in a]
 elif op=="absolute":b=[abs(x) for x in a]
 elif op=="negate":b=[-x for x in a]
 elif op=="reverse":b=list(reversed(a))
 elif op=="sort":b=sorted(a)
 elif op=="unique":b=list(dict.fromkeys(a))
 elif op=="changes":b=[y-x for x,y in zip(a,a[1:])]
 elif op=="prefixsum":
  b=[];s=0
  for x in a:s=norm(s+x);b.append(s)
 elif op=="offset":b=[x+k for x in a]
 elif op=="dropfirst":b=a[1:]
 elif op=="droplast":b=a[:-1]
 else:raise PlanError("unknown list op")
 return norm(b)
def reduce(op,a):
 if op=="sum":v=sum(a)
 elif op=="count":v=len(a)
 elif op=="minimum":v=min(a,default=0)
 elif op=="maximum":v=max(a,default=0)
 elif op=="first":v=a[0] if a else 0
 elif op=="last":v=a[-1] if a else 0
 elif op=="product":
  v=1
  for x in a:
   v*=x
   if abs(v)>LIMIT:raise PlanError("bounds")
 else:raise PlanError("bad reducer")
 return norm(v)
def binary(op,a,b):
 if op=="plus":v=a+b
 elif op=="minus":v=a-b
 elif op=="times":v=a*b
 elif op=="minof":v=min(a,b)
 elif op=="maxof":v=max(a,b)
 elif op=="greater":v=a>b
 elif op=="less":v=a<b
 elif op=="equal":v=a==b
 else:raise PlanError("bad binary")
 return norm(v)
def parse(plan):
 if type(plan) is not str or len(plan)>512:raise PlanError("plan length")
 ts=plan.split()
 if not 1<=len(ts)<=40:raise PlanError("plan token count")
 stack=[]
 for t in ts:
  if t in ("xs","k","zero","one"):stack.append((L if t=="xs" else I,(t,)))
  elif t in LIST+RED:
   if not stack or stack[-1][0]!=L:raise PlanError("expected list")
   _,a=stack.pop();stack.append((L if t in LIST else I,(t,a)))
  elif t in BIN:
   if len(stack)<2 or stack[-1][0]!=I or stack[-2][0]!=I:raise PlanError("expected two ints")
   _,b=stack.pop();_,a=stack.pop();stack.append((B if t in ("greater","less","equal") else I,(t,a,b)))
  elif t=="choose":
   if len(stack)<3 or [x[0] for x in stack[-3:]]!=[B,I,I]:raise PlanError("expected bool/int/int")
   _,b=stack.pop();_,a=stack.pop();_,c=stack.pop();stack.append((I,(t,c,a,b)))
  else:raise PlanError("unknown token")
  if len(stack)>16:raise PlanError("stack limit")
 if len(stack)!=1:raise PlanError("unconsumed stack")
 return stack[0]
def evaltree(tree,xs,k):
 t,*a=tree
 if t=="xs":return xs
 if t=="k":return k
 if t=="zero":return 0
 if t=="one":return 1
 if t in LIST:return listop(t,evaltree(a[0],xs,k),k)
 if t in RED:return reduce(t,evaltree(a[0],xs,k))
 if t in BIN:return binary(t,evaltree(a[0],xs,k),evaltree(a[1],xs,k))
 if t=="choose":
  # Both branches are checked to preserve eager stack semantics.
  c,v,w=[evaltree(z,xs,k) for z in a];return v if c else w
 raise PlanError("operation")
def run(plan,xs,k):
 a,k=inputs(xs,k);typ,t=parse(plan);v=evaltree(t,a,k)
 return list(v) if typ==L else v
def validated(plan,examples):
 try:return all(type(run(plan,c["xs"],c["k"])) is type(c["expected"]) and run(plan,c["xs"],c["k"])==c["expected"] for c in examples)
 except (KeyError,PlanError):return False
def probes(seed=46046,n=24):
 r=random.Random(seed)
 fixed=[([],0),([0],0),([-1,0,1],0),([2,2,-3,3],2),([1,-1,1,-1],-1),([4,3,2,1],2),([-4,-3,-1],-2),([5,2,7,-2],3)]
 return [{"xs":a,"k":k} for a,k in fixed+[( [r.randint(-9,9) for _ in range(r.randint(0,7))],r.randint(-6,6)) for _ in range(n-len(fixed))]]
@dataclass(frozen=True)
class Candidate:
 plan:str
 values:tuple
def signature(vs):return tuple((kind(v),norm(v)) for v in vs)
def search(examples,probe_inputs,proposal=None,max_candidates=90000):
 if not examples or len(examples)>24:raise PlanError("need 1–24 examples")
 if len(probe_inputs)>32:raise PlanError("probe limit")
 allinputs=[inputs(c["xs"],c["k"]) for c in examples+probe_inputs]
 expected=signature([c["expected"] for c in examples]);result=expected[0][0]
 if any(t!=result for t,_ in expected):raise PlanError("inconsistent output type")
 n=len(examples);ks=[k for _,k in allinputs]
 attempts=0;matches={};list_layers=[];ints={};seen=set()
 def record(plan,values,typ):
  nonlocal attempts
  attempts+=1
  if attempts>max_candidates:return None
  try:s=signature(values)
  except PlanError:return None
  if any(t!=typ for t,_ in s):return None
  # Match exact labelled examples; keep different behaviours on unlabeled probe pool.
  if typ==result and s[:n]==expected:
   key=s[n:];old=matches.get(key);cand=Candidate(plan,tuple(values))
   if old is None or (len(plan.split()),plan)<(len(old.plan.split()),old.plan):matches[key]=cand
  return s
 def addlist(plan,vs,layer):
  s=record(plan,vs,L)
  if s is not None and s not in seen:seen.add(s);layer.append(Candidate(plan,tuple(vs)))
 def addint(plan,vs):
  s=record(plan,vs,I)
  if s is not None and s not in ints:ints[s]=Candidate(plan,tuple(vs))
 first=[];addlist("xs",[x for x,_ in allinputs],first);list_layers.append(first)
 for _ in range(2):
  layer=[]
  for c in list_layers[-1]:
   for op in LIST:
    try:addlist(c.plan+" "+op,[listop(op,a,k) for a,k in zip(c.values,ks)],layer)
    except PlanError:pass
  list_layers.append(layer)
 for op,vs in (("k",ks),("zero",[0]*len(ks)),("one",[1]*len(ks))):addint(op,vs)
 for layer in list_layers:
  for c in layer:
   for op in RED:
    try:addint(c.plan+" "+op,[reduce(op,a) for a in c.values])
    except PlanError:pass
 # Combine integer subexpressions, shortest first. Bound breadth independently of task.
 vals=sorted(ints.values(),key=lambda c:(len(c.plan.split()),c.plan))
 shallow=[x for x in vals if len(x.plan.split())<=3]
 ops=BIN[-3:] if result==B else BIN[:5] if result==I else ()
 # At most one binary composition. Include a deeper unary branch against a shallow branch.
 for a,b in product(vals,shallow):
  if attempts>=max_candidates:break
  for op in ops:
   if attempts>=max_candidates:break
   for x,y in ((a,b),(b,a)) if op in ("minus","greater","less") and a!=b else ((a,b),):
    try:record(x.plan+" "+y.plan+" "+op,[binary(op,v,w) for v,w in zip(x.values,y.values)],result)
    except PlanError:pass
 if proposal and validated(proposal,examples):
  try:
   vs=tuple(norm(run(proposal,c["xs"],c["k"])) for c in examples+probe_inputs)
   key=signature(vs[n:]);matches[key]=Candidate(proposal,vs)
  except PlanError:pass
 return sorted(matches.values(),key=lambda c:(len(c.plan.split()),c.plan)),attempts
def choose_probe(cands,examples,probe_inputs,used=()):
 n=len(examples);best=None
 for i,c in enumerate(probe_inputs):
  if i in used:continue
  counts={}
  for p in cands:
   v=p.values[n+i];key=(kind(v),norm(v));counts[key]=counts.get(key,0)+1
  if len(counts)>1:
   k=(max(counts.values()),-len(counts),i)
   if best is None or k<best[0]:best=(k,i)
 return None if best is None else best[1]
