import argparse, hashlib, json, re
from pathlib import Path

SECRET = re.compile(r'-----BEGIN [A-Z ]*PRIVATE KEY-----|(?:AKIA|ASIA)[A-Z0-9]{16}|gh[pousr]_[A-Za-z0-9]{30,}|(?:api[_-]?key|password|secret|token)\s*[:=]\s*[\"\'][^\"\'\n]{8,}', re.I)

def clean(code):
    return isinstance(code, str) and 30 <= len(code) <= 200000 and '\x00' not in code and not SECRET.search(code)

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--dataset', default='bigcode/the-stack-smol')
    p.add_argument('--languages', default='python,javascript,typescript,go,rust,php,java,c,cpp')
    p.add_argument('--mb', type=float, default=2)
    p.add_argument('--revision', default='main')
    p.add_argument('--out', default='data')
    p.add_argument('--max-records', type=int, default=10000)
    p.add_argument('--accept-reviewed-source', action='store_true', required=True, help='Confirm source terms and licenses have been reviewed; this does not certify individual files.')
    a = p.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    seen = set(); groups = {}; budget = int(a.mb * 1024**2)
    with (out/'train.jsonl').open('w') as train, (out/'eval.jsonl').open('w') as ev:
        for lang in a.languages.split(','):
            lang = lang.strip(); total = 0
            try:
                ds = stream_dataset(
                    a.dataset,
                    lang,
                    a.revision
                )
                for i, row in enumerate(ds):
                    if i >= a.max_records or total >= budget: break
                    code = row.get('content')
                    if not clean(code): continue
                    raw = code.encode('utf-8'); digest = hashlib.sha256(raw).hexdigest()
                    if digest in seen or total + len(raw) > budget: continue
                    seen.add(digest); total += len(raw)
                    repo = row.get('repository_name') or row.get('repo_name') or row.get('max_stars_repo_name')
                    group = str(repo or digest)
                    held = int(hashlib.sha256(group.encode()).hexdigest()[:8],16)%10 == 0
                    record = dict(text=code, language=lang, sha256=digest, repository=repo, path=row.get('path'), licenses=row.get('licenses',row.get('license')), source=a.dataset, revision=a.revision)
                    (ev if held else train).write(json.dumps(record, ensure_ascii=False)+'\n')
                print(lang, total, 'bytes')
            except Exception as e:
                print(f'{lang}: failed: {e}')
    if not (out/'train.jsonl').stat().st_size: raise SystemExit('No training data collected; check dataset access and paths.')

def stream_dataset(dataset, language, revision):
    import ijson
    from huggingface_hub import HfFileSystem

    fs = HfFileSystem()

    path = (
        f"datasets/{dataset}@{revision}"
        f"/data/{language}/data.json"
    )

    with fs.open(
        path,
        "rb",
        block_size=1024 * 1024
    ) as f:

        first = f.read(1)

        while first and first.isspace():
            first = f.read(1)

        f.seek(0)

        if first == b"[":
            yield from ijson.items(f, "item")

        elif first == b"{":
            yield from ijson.items(
                f,
                "",
                multiple_values=True
            )

        else:
            raise ValueError(
                "Unsupported JSON format"
            )

if __name__ == '__main__': main()
