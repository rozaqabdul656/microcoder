import argparse,json
from pathlib import Path
import mlx.core as mx
from tokenizers import Tokenizer
from .model import MicroCoder

def main():
    p=argparse.ArgumentParser(); p.add_argument('prompt'); p.add_argument('--checkpoint',default='checkpoints/demo'); p.add_argument('--tokens',type=int,default=64); a=p.parse_args(); root=Path(a.checkpoint); t=Tokenizer.from_file(str(root/'tokenizer.json')); model=MicroCoder(**json.loads((root/'config.json').read_text())); model.load_weights(str(root/'model.safetensors')); model.eval(); ids=t.encode(a.prompt).ids or [t.token_to_id('<bos>')]
    for _ in range(a.tokens):
        logits=model(mx.array([ids[-128:]]))[0,-1]; nxt=int(mx.argmax(logits).item()); ids.append(nxt)
        if nxt==t.token_to_id('<eos>'): break
    print(t.decode(ids))
if __name__=='__main__': main()
