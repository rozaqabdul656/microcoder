# Hybrid logic engine

Input is a JSON object with `task`, `examples` (a list of `xs`, `k`, `expected` records), and optionally `verification_examples`. Supported inputs: up to 32 integers, values and k between -100 and 100, intermediate integer magnitude bounded to 10^12. Output can be an integer, boolean or integer list.

The default CLI requires no weights. The optional evaluated EXP038 planner accepts only matching local assets, pinned by SHA-256:

```bash
python -m microcoder.hybrid.hybrid examples/request.json \
  --weights /path/to/model.safetensors --tokenizer /path/to/tokenizer.json
```

The checkpoint and tokenizer are intentionally excluded. The model is never used to execute untrusted output. Typed parsing, finite search (up to 90,000 candidate attempts), clarification and separately labelled audit examples must agree before emitting standalone Go. The audit uses disjoint inputs; the user must know the expected outputs independently, not infer them from the suggested solution. If the status is `verification_failed`, no code is emitted. Finite checks do not guarantee behavior everywhere.

The included six unit tests cover the interpreter, invalid plans, ambiguity, the independent gate and source generation. The historical experiments used separate oracle-labelled sets and a restricted offline Go container to compare compiled output to reference behavior. The manifests preserve hashes for the original private diagnostic sets, not their labels. Historical scores are not results of the small included demo or these unit tests.
