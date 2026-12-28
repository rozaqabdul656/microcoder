import argparse, json
from pathlib import Path
from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders
SPECIAL = ['<pad>','<unk>','<bos>','<eos>','<fim_prefix>','<fim_middle>','<fim_suffix>']

def records(path):
    with open(path, encoding='utf-8') as f:
        for line in f: yield json.loads(line)

def main():
    p=argparse.ArgumentParser(); p.add_argument('--data',default='data/train.jsonl'); p.add_argument('--sizes',default='8192,16384,32768'); p.add_argument('--out',default='artifacts'); a=p.parse_args()
    out=Path(a.out); out.mkdir(parents=True,exist_ok=True)
    for size in map(int,a.sizes.split(',')):
        t=Tokenizer(models.BPE(unk_token='<unk>'))
        t.pre_tokenizer=pre_tokenizers.ByteLevel(add_prefix_space=False)
        t.decoder=decoders.ByteLevel()
        t.train_from_iterator((r['text'] for r in records(a.data)),trainers.BpeTrainer(vocab_size=size,min_frequency=2,initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),special_tokens=SPECIAL))
        t.save(str(out/f'tokenizer-{size}.json')); print(size,t.get_vocab_size())
if __name__=='__main__': main()
