"""Optional 40M intent model: proposals and plan likelihood, never executes its text."""
import hashlib
from pathlib import Path
import mlx.core as mx
from tokenizers import Tokenizer
from ..lab_model import Config,MicroCoderLab
def sha(p):
 h=hashlib.sha256()
 with p.open("rb") as f:
  for c in iter(lambda:f.read(1<<20),b""):h.update(c)
 return h.hexdigest()
class PlannerModel:
 def __init__(self, weights, tokenizer):
  w,t=Path(weights),Path(tokenizer)
  self.sha=sha(w)
  if self.sha != "e9fa9859b56cf326458d31f3ef6a8ef5115782d89c8470704d8dc12ca6d766d1":
   raise ValueError("checkpoint is not the evaluated EXP038 planner")
  if sha(t) != "880c34755f04a2101920c4c50dce0fe525feec91486052566f4cb3f69b37d51f":
   raise ValueError("tokenizer is not the evaluated EXP038 tokenizer")
  self.tok=Tokenizer.from_file(str(t));self.model=MicroCoderLab(Config(dim=512,layers=12,heads=8,kv_heads=2,ffn=1536));self.model.load_weights(str(w));self.model.eval();mx.eval(self.model.parameters())
 def prefix(self,task):
  if type(task) is not str or len(task)>1000:raise ValueError("task length")
  return self.tok.encode("Task: "+task+"\nInputs: xs is a list of integers, k is an integer.\nStack plan:").ids
 def propose(self,task):
  ids=self.prefix(task);z,c=self.model(mx.array([ids]),return_cache=True);got=[]
  for _ in range(72):
   i=int(mx.argmax(z[0,-1]).item())
   if i==self.tok.token_to_id("<eos>"):break
   got.append(i);z,c=self.model(mx.array([[i]]),cache=c,return_cache=True)
  return self.tok.decode(got).strip()
 def rank(self,task,plans):
  pre=self.prefix(task);out=[]
  for p in plans[:32]:
   target=self.tok.encode(" "+p).ids+[self.tok.token_to_id("<eos>")];ids=pre+target
   z=self.model(mx.array([ids[:-1]]))[0,len(pre)-1:,:]
   # Mean target-token NLL; slight length penalty to avoid overly elaborate plans.
   v=mx.mean(mx.logsumexp(z,axis=-1)-z[mx.arange(len(target)),mx.array(target)])
   mx.eval(v);out.append((float(v)+.025*len(p.split()),p))
  return [p for _,p in sorted(out)]
