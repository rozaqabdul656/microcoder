"""Independent labelled acceptance gate, never used in candidate selection."""
from .logic import inputs,probes,validated,PlanError
def key(c):return inputs(c["xs"],c["k"])
def audit_requests(examples,pool,seed=46047,count=3):
 used={key(c) for c in examples+pool}
 # New probe pool, separate seed; choose diverse lengths and thresholds, not target answers.
 pool2=[c for c in probes(seed,32)[8:] if key(c) not in used]
 ordered=sorted(pool2,key=lambda c:(-len(c["xs"]),-len(set(c["xs"])),tuple(c["xs"]),c["k"]))
 picked=[]
 for c in ordered:
  if key(c) not in {key(p) for p in picked}:picked.append(c)
  if len(picked)==count:break
 if len(picked)!=count:raise PlanError("not enough independent verification inputs")
 return picked
def audit(plan,examples,pool,verification_examples):
 if len(verification_examples)<3:
  return {"status":"needs_verification","ask_verification":audit_requests(examples,pool)}
 if len(verification_examples)>24:raise PlanError("verification limit")
 used={key(c) for c in examples+pool};seen=set()
 for c in verification_examples:
  k=key(c)
  if k in used or k in seen:raise PlanError("verification inputs must be distinct from synthesis examples and search probes")
  seen.add(k)
 if not validated(plan,verification_examples):return {"status":"verification_failed","message":"Candidate failed independent examples; no Go export."}
 return {"status":"verified_examples","note":"Passed supplied examples, not a proof for all possible inputs."}
