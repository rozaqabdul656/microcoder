import argparse, json, time
from collections import defaultdict
from tokenizers import Tokenizer
from .tokenizer import records

def main():
    p=argparse.ArgumentParser(); p.add_argument('--data',default='data/eval.jsonl'); p.add_argument('--tokenizers',nargs='+',default=['artifacts/tokenizer-8192.json','artifacts/tokenizer-16384.json','artifacts/tokenizer-32768.json']); p.add_argument('--baseline',default='Qwen/Qwen2.5-Coder-0.5B'); p.add_argument('--limit',type=int,default=500); a=p.parse_args()
    import itertools
    rows=list(itertools.islice(records(a.data),a.limit))
    if not rows: raise SystemExit('Evaluation split empty')
    candidates=[]
    for path in a.tokenizers:
        t=Tokenizer.from_file(path); candidates.append((path,t.get_vocab_size(),lambda s,t=t:t.encode(s,add_special_tokens=False).ids,lambda ids,t=t:t.decode(ids,skip_special_tokens=False)))
    if a.baseline:
        from transformers import AutoTokenizer
        t=AutoTokenizer.from_pretrained(a.baseline); candidates.append((a.baseline,len(t),lambda s,t=t:t.encode(s,add_special_tokens=False),lambda ids,t=t:t.decode(ids,skip_special_tokens=False,clean_up_tokenization_spaces=False)))
    for name,vocab,encode,decode in candidates:
        stats=defaultdict(lambda:[0,0,0,0]); elapsed=0
        for r in rows:
            s=r['text']; start=time.perf_counter(); ids=encode(s); elapsed+=time.perf_counter()-start
            for key in (r['language'],'ALL'):
                x=stats[key]; x[0]+=len(s.encode()); x[1]+=len(ids); x[2]+=1; x[3]+=int(decode(ids)==s)
        print(json.dumps(dict(model=name,vocab=vocab,embedding_params_at_512=vocab*512,encode_seconds=elapsed,results={k:dict(bytes_per_token=b/max(n,1),tokens=n,files=f,exact_roundtrips=ok) for k,(b,n,f,ok) in stats.items()})))
if __name__=='__main__': main()
