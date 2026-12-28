import argparse,json
from pathlib import Path
import numpy as np
import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from tokenizers import Tokenizer
from .tokenizer import records
from .model import MicroCoder

def main():
    p=argparse.ArgumentParser(); p.add_argument('--data',default='data/train.jsonl'); p.add_argument('--tokenizer',default='artifacts/tokenizer-8192.json'); p.add_argument('--out',default='checkpoints/demo'); p.add_argument('--steps',type=int,default=100); p.add_argument('--context',type=int,default=128); p.add_argument('--batch',type=int,default=2); p.add_argument('--max-tokens',type=int,default=1000000); a=p.parse_args()
    mx.random.seed(42); rng=np.random.default_rng(42); t=Tokenizer.from_file(a.tokenizer); ids=[]
    for row in records(a.data):
        ids.extend(t.encode(row['text']).ids+[t.token_to_id('<eos>')]);
        if len(ids)>=a.max_tokens: break
    data=np.asarray(ids[:a.max_tokens],dtype=np.int32)
    if len(data)<=a.context+1: raise SystemExit('Insufficient tokens')
    cfg=dict(vocab=t.get_vocab_size(),dim=256,layers=4,heads=4); model=MicroCoder(**cfg); opt=optim.AdamW(learning_rate=3e-4)
    def loss(model,x,y): return nn.losses.cross_entropy(model(x),y,reduction='mean')
    grad=nn.value_and_grad(model,loss); mx.eval(model.parameters())
    for step in range(a.steps):
        starts=rng.integers(0,len(data)-a.context-1,size=a.batch); batch=np.stack([data[i:i+a.context+1] for i in starts]); x=mx.array(batch[:,:-1]); y=mx.array(batch[:,1:]); value,g=grad(model,x,y); opt.update(model,g); mx.eval(model.parameters(),opt.state,value)
        if step%10==0 or step==a.steps-1: print(step,float(value))
    out=Path(a.out); out.mkdir(parents=True,exist_ok=True); model.save_weights(str(out/'model.safetensors')); t.save(str(out/'tokenizer.json')); (out/'config.json').write_text(json.dumps(cfg))
if __name__=='__main__': main()
