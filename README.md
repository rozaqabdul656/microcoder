# Microcoder

A small, local coding-model research project built from scratch on Apple Silicon. The goal is to understand which parts of coding intelligence can be learned by a compact model, and which parts benefit from explicit, verifiable execution. Go is the initial target language.

**Status (December 28, 2026): experimental, Basic curriculum in progress.** Microcoder is a 40M-parameter research model, not a general-purpose coding assistant. The current research prioritizes learned reasoning without a solver: parity, arithmetic, comparisons, and exact loop execution. The earlier hybrid prototype remains available as a separate, explicitly verified experiment.

[Current progress and measured limitations](docs/PROGRESS.md) · [Competency curriculum](docs/CURRICULUM.md)

## Earlier research results

| Experiment | Result | What it tells us |
|---|---:|---|
| EXP021: Go-only baseline | 3/12 broader coding tasks | Limited functional coding ability |
| EXP038: intent training | 465/480 familiar-style prompts; 1/21 independent natural-language tasks | Learning a constrained interface does not guarantee generalization |
| EXP042: mixed pretraining, 51.2M token draws | 58.27% held-out Go next-token accuracy; 14/16 compiled; 0/16 passed functional tests | Better syntax did not produce correct algorithms |
| EXP046: model-only planner | 2/17 fresh bounded logic tasks | Neural reasoning alone remains weak |
| EXP046: hybrid with independent acceptance gate | **10/17 correct**, 7 abstained; 960/960 checks on emitted Go functions | Explicit execution and verification improve reliability within a limited domain |

EXP046 compares model-only, symbolic shortest (8/17), model-ranked candidates (9/17), and a hybrid with simulated clarification and independent verification (10/17). This is not a matched comparison of the neural contribution within the final hybrid. The 960 passing cases cover the ten accepted functions only; four unsupported tasks were all withheld. Agreement on finite examples is not a proof of correctness. None of these results establish parity with larger coding models.

Detailed research notes: [intent](docs/experiments/exp038.md), [pretraining](docs/experiments/exp042.md), [hybrid logic](docs/experiments/exp046.md). The reported experiments ran on a Mac mini M4 with 16 GB unified memory; this repository contains source and aggregate results, not the full private evaluation assets or checkpoints.

## Architecture

The decoder-only Transformer uses trainable BPE embeddings and tied output weights. The current research configuration has 40,382,976 parameters:

| Component | Configuration |
|---|---|
| Vocabulary | 8,192 BPE tokens |
| Decoder blocks | 12 |
| Hidden width | 512 |
| Attention | 8 query heads, 2 key/value heads (GQA) |
| Feed-forward | 1,536, SwiGLU |
| Position and normalization | RoPE, RMSNorm |
| Runtime | Apple MLX, KV caching for decoding |

```mermaid
flowchart LR
    A[Task and input-output examples] --> B[Typed candidate search]
    A --> C[Optional 40M neural planner]
    C --> B
    B --> D[Bounded interpreter]
    D --> E{Ambiguous?}
    E -->|Yes| F[Ask for distinguishing example]
    F --> A
    E -->|No| G[Independent labelled checks]
    G -->|Pass| H[Compile to standalone Go]
    G -->|Fail| I[Abstain]
```

The interpreter supports integer lists and integer inputs with explicit bounds, typed stack plans, filters, transformations, reductions and limited arithmetic. It will not execute model-generated arbitrary code. The optional model proposes and ranks plans; search and verification are separate components.

## Quick start: deterministic demo

Python 3.11+; no neural checkpoint or dependencies are required for this demo.

```bash
python3 -m unittest discover -s tests -v
python3 -m microcoder.hybrid.hybrid examples/request.json --symbolic-only
```

The example asks for the sum of squared positive elements. If the response is `ambiguous`, append the requested input and its independently known expected output to `examples`, then rerun. If it reports `needs_verification`, add the requested inputs and independently determined outputs to `verification_examples`. Only `verified_examples` includes `go_source`; a failure or unsupported plan returns no code. See [hybrid usage](docs/hybrid.md).

## Train a small model locally

On Apple Silicon, with Python 3.11+:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m microcoder.tokenizer --data data/train.jsonl --sizes 8192
python -m microcoder.train --data data/train.jsonl --steps 100
python -m microcoder.generate 'func Add(a, b int) int {'
```

Use your own reviewed JSONL corpus with a `text` field per line. This is the original 5.5M parameter smoke-test model, not the evaluated 40M model. It trains random weights; 100 steps are not enough for useful generation. The optional collector is an earlier research tool: verify source access, source terms, license and file provenance before using it. The tokenizer benchmark measures compression, not functional correctness.

The later GQA model and matched capacity trainer are in `microcoder/lab_model.py` and `microcoder/train_lab.py`; see [training details](docs/training.md). The 40M pretrained run drew 51.2M Go and natural-language tokens, using random initialization, fixed validation splits and checkpoint selection from validation loss. The training allocation peak was 1.84 GiB (MLX allocations, not system RAM). The experimental planner weights are kept local, so historical neural scores cannot be independently rerun from this source-only checkout alone.

## Repository layout

```text
microcoder/          tokenizer, original training/generation, MLX GQA model
  hybrid/           typed logic interpreter, search, verification and Go compiler
examples/            synthetic demo request
tests/              interpreter, validation, ambiguity and compiler tests
docs/                experiment results and reproduction notes
```

## Next steps

The [competency curriculum](docs/CURRICULUM.md) defines the roadmap and promotion gates. Current focus:

- Programmatically verify arithmetic examples, remove conflicting labels and redundant examples, and keep held-out evaluation separate.
- Learn comparison, decrement, modular arithmetic, and exact termination before composing longer programs.
- Measure correct outputs on unseen inputs and distribution shifts, retaining previously learned skills.
- Report negative results and memory usage; advance only when the competency gate passes.

Modular learned weights, hybrid execution, and additional programming languages remain future research directions, not present capabilities.

Microcoder is an AI-assisted personal research project directed by Abdul Rozaq. This release preserves the limitations and negative results as part of the research record.

## License

Original project source is licensed under [Apache 2.0](LICENSE). Third-party datasets, corpora, tokenizer artifacts, and model weights are not included in this release; their respective rights and terms are separate. Do not assume this source license applies to material downloaded for experiments.
