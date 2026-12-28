import unittest
from microcoder.hybrid.logic import run,PlanError,validated,search,probes,choose_probe
from microcoder.hybrid.compiler import compile_go
from microcoder.hybrid.hybrid import solve
from microcoder.hybrid.audit import audit, audit_requests
class TestLogic(unittest.TestCase):
 def test_composition(self):
  self.assertEqual(run("xs odd absolute sum",[-3,-2,1,4],0),4)
  self.assertEqual(run("xs above sum xs below count minus",[-1,1,2,4],2),2)
  self.assertEqual(run("xs sort prefixsum",[3,-1,2],0),[-1,1,4])
  self.assertTrue(run("xs positive sum k greater",[-1,2,5],6))
 def test_validation(self):
  for p in ("xs plus","xs unknown","xs xs","zero zero zero","xs square square square square"):
   with self.assertRaises(PlanError):run(p,[100],0)
  with self.assertRaises(PlanError):run("xs sum",[101],0)
  self.assertFalse(validated("xs sum",[{"xs":[1,2],"k":0,"expected":False}]))
 def test_ambiguity(self):
  ex=[{"xs":[1,-2,3],"k":0,"expected":10},{"xs":[2,4],"k":0,"expected":20}]
  ps=probes();c,_=search(ex,ps,max_candidates=20000)
  self.assertGreater(len(c),1);self.assertIsNotNone(choose_probe(c,ex,ps))
  self.assertTrue(all(validated(a.plan,ex) for a in c))
 def test_audit(self):
  ex=[{"xs":[1,-2,3],"k":0,"expected":10}];pool=probes()
  plan="xs positive square sum";req=audit_requests(ex,pool)
  self.assertEqual(audit(plan,ex,pool,[])["status"],"needs_verification")
  checked=[{**c,"expected":sum(x*x for x in c["xs"] if x>0)} for c in req]
  self.assertEqual(audit(plan,ex,pool,checked)["status"],"verified_examples")
  wrong=[dict(x) for x in checked];wrong[0]["expected"]+=1
  self.assertEqual(audit(plan,ex,pool,wrong)["status"],"verification_failed")
  with self.assertRaises(PlanError):audit(plan,ex,pool,[checked[0]]*3)
 def test_cli_flow(self):
  import json
  from pathlib import Path
  request=json.loads((Path(__file__).resolve().parents[1]/"examples/request.json").read_text())
  examples=request["examples"]
  def oracle(c):return sum(x*x for x in c["xs"] if x>0)
  for _ in range(7):
   result=solve(request["task"],examples)
   if result["status"]!="ambiguous":break
   probe=result["ask_expected_output"]
   examples.append({**probe,"expected":oracle(probe)})
  self.assertEqual(result["status"],"needs_verification")
  self.assertNotIn("go_source",result)
  audit_examples=[{**c,"expected":oracle(c)} for c in result["ask_verification"]]
  checked=solve(request["task"],examples,verification_examples=audit_examples)
  self.assertEqual(checked["status"],"verified_examples")
  self.assertIn("func Solve(",checked["go_source"])
 def test_compile(self):
  s=compile_go("xs above count xs negative count maxof")
  self.assertIn('func Solve(',s)
  self.assertIn('listOp("above"',s)
  with self.assertRaises(PlanError):compile_go("xs invalid")
if __name__=="__main__":unittest.main()
