# Training

The original `microcoder.train` module is a minimal from-scratch MHA smoke test. The later `microcoder.lab_model` implements grouped-query attention, RoPE offsets and incremental KV caching, with the same token embedding/output projection. `microcoder.train_lab` is the adapted EXP042 matched-capacity experiment runner (40M or 107M). It needs six reviewed integer-token NumPy arrays, a manifest with the same nested SHA-256 fields as [exp042-manifest.json](experiments/exp042-manifest.json), and a fixed vocabulary of 8,192 tokens. All inputs must be 1-D integer token IDs in range and longer than 256 tokens. Keep training, validation and test families separate. Paths:

- Go folder: `train.npy`, `diverse-val.npy`, `diverse-test.npy`
- Natural-language folder: `wiki-train.npy`, `wiki-val.npy`, `wiki-test.npy`

```bash
python -m microcoder.train_lab --size 40m --steps 2000 --every 500 \
  --max-minutes 10 --manifest /path/to/manifest.json \
  --go-dir /path/to/go-arrays --wiki-dir /path/to/wiki-arrays \
  --out checkpoints/40m-pretrain
```

The trainer checks hashes, takes two Go and two natural-language sequences per update, and uses context 256, AdamW, gradient clipping and validation mean cross-entropy for best-checkpoint selection. It saves weights, optimizer state and metadata atomically at checkpoints and can resume a matching run. Run again with identical inputs and the same output folder to resume until the target. The reported historical numbers were generated with original versions of the experiment scripts and data on the local research machine, not recreated by the packaging smoke tests.

Dataset provenance: earlier experiments used reviewed public code (including pinned Go modules), human-written public coding tasks and WikiText; provenance and licenses were retained locally. No third-party content, raw training arrays or closed evaluation labels are redistributed here. The EXP042 manifest records the exact data and tokenizer hashes. Dataset access or license conditions may change; review them and retain attribution before use. For any new experiment, use a fresh independent functional benchmark rather than selecting checkpoints on its test results.
