"""From-scratch matched capacity pilot on mixed public natural-language and Go tokens."""
import hashlib,json,fcntl,math,time,os,argparse
from pathlib import Path
from dataclasses import asdict
from functools import partial
import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten,tree_unflatten
import numpy as np
from .lab_model import Config,MicroCoderLab
PRESETS={"40m":Config(dim=512,layers=12,heads=8,kv_heads=2,ffn=1536),"107m":Config(dim=768,layers=16,heads=12,kv_heads=4,ffn=2048)}
def sha(p):
 h=hashlib.sha256()
 with Path(p).open("rb") as f:
  for c in iter(lambda:f.read(1<<20),b""):h.update(c)
 return h.hexdigest()
def atomic(p,d):
 tmp=p.with_suffix(".tmp");tmp.write_text(json.dumps(d,indent=2));os.replace(tmp,p)
def getdata(manifest,go,wiki):
 m=json.loads(manifest.read_text())
 files={"wiki-train":(wiki/"wiki-train.npy",m["wiki"]["train"]["sha256"]),"wiki-val":(wiki/"wiki-val.npy",m["wiki"]["val"]["sha256"]),"wiki-test":(wiki/"wiki-test.npy",m["wiki"]["test"]["sha256"]),"go-train":(go/"train.npy",m["go"]["train"]["sha256"]),"go-val":(go/"diverse-val.npy",m["go"]["val"]["sha256"]),"go-test":(go/"diverse-test.npy",m["go"]["test"]["sha256"])}
 for f,h in files.values():assert sha(f)==h
 return m,{k:np.load(f,mmap_mode="r") for k,(f,h) in files.items()}
def batch(arr,rng,n,context=256):
 st=rng.integers(0,len(arr)-context,size=n);return np.stack([arr[i:i+context+1] for i in st])
def loss(model,x,y):return nn.losses.cross_entropy(model(x),y,reduction="mean")
def eval_domain(model,arr,seed=4242):
 model.eval();rng=np.random.default_rng(seed);ss=0.;hits=0;n=0
 for _ in range(16):
  ids=batch(arr,rng,4);x=mx.array(ids[:,:-1]);y=mx.array(ids[:,1:]);z=model(x);v=nn.losses.cross_entropy(z,y,reduction="sum");h=mx.sum(mx.argmax(z,axis=-1)==y);mx.eval(v,h);ss+=float(v);hits+=int(h);n+=y.size
 model.train();return {"loss":ss/n,"top1":hits/n,"tokens":n}
def main():
 p=argparse.ArgumentParser();p.add_argument("--size",choices=PRESETS,required=True);p.add_argument("--steps",type=int,default=2000);p.add_argument("--every",type=int,default=500);p.add_argument("--max-minutes",type=float,default=10);p.add_argument("--manifest",type=Path,required=True);p.add_argument("--go-dir",type=Path,required=True);p.add_argument("--wiki-dir",type=Path,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
 m,data=getdata(a.manifest,a.go_dir,a.wiki_dir);cfg=PRESETS[a.size];out=a.out;out.mkdir(parents=True,exist_ok=True);(out/"snapshots").mkdir(exist_ok=True)
 with (out/"run.lock").open("a") as l:
  fcntl.flock(l,fcntl.LOCK_EX|fcntl.LOCK_NB)
  mx.random.seed(42042);model=MicroCoderLab(cfg);opt=optim.AdamW(learning_rate=.0003,weight_decay=.01);mx.eval(model.parameters())
  count=sum(x.size for _,x in tree_flatten(model.parameters()))
  rc={"config":asdict(cfg),"params":count,"context":256,"batch":4,"lr":0.0003,"seed":42042,"manifest_sha256":sha(a.manifest),"mix":"2 Go +2 natural language rows per step, fixed identical start indices","init":"random, no prior checkpoint","peak_budget_bytes":6*1024**3}
  def val():return {k:eval_domain(model,data[k+"-val"]) for k in ("wiki","go")}
  def objective(v):return (v["wiki"]["loss"]+v["go"]["loss"])/2
  pr=out/"progress.json";start=0
  if pr.exists():
   q=json.loads(pr.read_text());assert q["run"]==rc and q.get("stop_reason")!="memory_budget";start=q["step"];best=q["best_val"];bp=q["best"];s=out/q["latest"];st=json.loads((s/"state.json").read_text());assert sha(s/"model.safetensors")==st["weights_sha256"] and sha(s/"optimizer.safetensors")==st["optimizer_sha256"]
   model.load_weights(str(s/"model.safetensors"));opt.state=tree_unflatten(list(mx.load(str(s/"optimizer.safetensors")).items()));mx.eval(model.parameters(),opt.state);assert int(opt.step.item())==start
  else:
   v=val();best=objective(v);bp="snapshots/initial";dest=out/bp;dest.mkdir(exist_ok=True);model.save_weights(str(dest/"model.safetensors"));atomic(out/"initial.json",{"val":v,"run":rc,"weights_sha256":sha(dest/"model.safetensors"),"peak_bytes":mx.get_peak_memory()});print("INITIAL",a.size,count,v,"peak",mx.get_peak_memory(),flush=True)
  if start>=a.steps:return
  if hasattr(mx,"set_cache_limit"):mx.set_cache_limit(512*1024**2)
  opt.init(model.trainable_parameters());state=[model.state,opt.state];vg=nn.value_and_grad(model,loss)
  @partial(mx.compile,inputs=state,outputs=state)
  def step(x,y):
   v,g=vg(model,x,y);g,n=optim.clip_grad_norm(g,1.0);opt.update(model,g);return v,n
  starttime=time.monotonic();since=starttime;ls=[];mx.reset_peak_memory()
  for i in range(start+1,a.steps+1):
   rng=np.random.default_rng(np.random.SeedSequence([rc["seed"],i]))
   ids=np.concatenate([batch(data["go-train"],rng,2),batch(data["wiki-train"],rng,2)])
   x=mx.array(ids[:,:-1]);y=mx.array(ids[:,1:]);v,n=step(x,y);mx.eval(state,v,n);assert math.isfinite(float(v));ls.append(float(v))
   peak=mx.get_peak_memory();elapsed=time.monotonic()-starttime;reason="memory_budget" if peak>rc["peak_budget_bytes"] else "time_slice" if elapsed>=a.max_minutes*60 else ""
   if i%a.every==0 or i==a.steps or reason:
    throughput=len(ls)*1024/max(time.monotonic()-since,.001);v=val();peak=mx.get_peak_memory();reason="memory_budget" if peak>rc["peak_budget_bytes"] else reason;k=objective(v);name=f"snapshots/step-{i:06d}-{time.time_ns()}";tmp=out/"snapshots"/f".step-{i:06d}-{os.getpid()}.tmp";tmp.mkdir()
    model.save_weights(str(tmp/"model.safetensors"));mx.save_safetensors(str(tmp/"optimizer.safetensors"),dict(tree_flatten(opt.state)));st={"step":i,"run":rc,"weights_sha256":sha(tmp/"model.safetensors"),"optimizer_sha256":sha(tmp/"optimizer.safetensors"),"val":v,"peak_bytes":peak,"tokens_per_sec":throughput};(tmp/"state.json").write_text(json.dumps(st,indent=2));os.rename(tmp,out/name)
    if k<best:best=k;bp=name
    atomic(pr,{"step":i,"latest":name,"best":bp,"best_val":best,"run":rc,"stop_reason":reason})
    brief={"size":a.size,"step":i,"tokens":i*1024,"train_loss":sum(ls)/len(ls),"val":v,"peak_bytes":peak,"tokens_per_sec":throughput,"best":bp,"stop_reason":reason}
    with (out/"metrics.jsonl").open("a") as f:f.write(json.dumps(brief)+"\n")
    print(json.dumps(brief),flush=True);ls=[];since=time.monotonic()
    if reason:break
if __name__=="__main__":main()
