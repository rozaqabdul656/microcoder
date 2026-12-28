"""CLI: JSON task + public I/O, optional actual 40M planner."""
import argparse,json
from pathlib import Path
from .logic import search,probes,choose_probe,validated,PlanError
from .compiler import compile_go
from .audit import audit
def solve(task,examples,model=None,seed=46046,verification_examples=None):
 if type(task) is not str or not task.strip() or len(task)>1000:raise PlanError("task must be 1–1000 characters")
 if type(examples) is not list:raise PlanError("examples must be a list")
 if not examples:return {"status":"need_examples","message":"Provide example xs, k and expected output; no arbitrary code execution."}
 pool=probes(seed);proposal=model.propose(task) if model else None
 cands,tries=search(examples,pool,proposal)
 if not cands:return {"status":"no_supported_plan","attempts":tries,"message":"No plan within this finite grammar/budget. Add a requirement or implement a reviewed primitive."}
 plans=[c.plan for c in cands]
 ranked=model.rank(task,plans) if model else plans
 i=choose_probe(cands,examples,pool)
 out={"status":"ambiguous" if i is not None else "public_consistent","plan_suggestion":ranked[0],"matching_probe_behaviors":len(cands),"attempts":tries,"model_proposal_valid":bool(proposal and validated(proposal,examples)),"note":"Finite example agreement is not proof; inspect and test further."}
 if i is not None:out["ask_expected_output"]=pool[i]
 else:
  gate=audit(ranked[0],examples,pool,verification_examples or [])
  out.update(gate)
  if gate["status"]=="verified_examples":out["go_source"]=compile_go(ranked[0])
 return out
def main():
 a=argparse.ArgumentParser(description="Bounded example-driven Go synthesis")
 a.add_argument("request",type=Path)
 a.add_argument("--symbolic-only",action="store_true",help="Use only the deterministic engine (default without assets)")
 a.add_argument("--weights",type=Path,help="Optional local EXP038 planner checkpoint")
 a.add_argument("--tokenizer",type=Path,help="Optional matching tokenizer")
 args=a.parse_args()
 if not args.symbolic_only and bool(args.weights)!=bool(args.tokenizer):a.error("--weights and --tokenizer must be supplied together")
 m=None
 try:
  r=json.loads(args.request.read_text())
  if not args.symbolic_only and args.weights:
   from .model_adapter import PlannerModel
   m=PlannerModel(args.weights,args.tokenizer)
  print(json.dumps(solve(r["task"],r["examples"],m,verification_examples=r.get("verification_examples")),indent=2))
 except (PlanError,KeyError,TypeError,ValueError,OSError) as e:print(json.dumps({"status":"invalid_request","error":str(e)}))
if __name__=="__main__":main()
