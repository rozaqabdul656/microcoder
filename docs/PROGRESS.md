# Research progress

**2026-12-28 — Basic curriculum in progress.** The current neural-only research uses a 40.38M-parameter Transformer on a Mac mini M4 (16 GB). This page records verified aggregate results at meaningful milestones, rather than publishing every training step. The complete experiment assets and weights are not included in this source release.

## Logic-first milestone

| Task / diagnostic | Test accuracy | Distribution-shift accuracy | Status |
|---|---:|---:|---|
| Parity (EXP056) | 40/40 | 37/37 | Passed this diagnostic |
| FizzBuzz condition selection from supplied remainders (EXP056) | 40/40 | Not tested | Passed this diagnostic only |
| Decrement trace (EXP057) | 51/60 | 0/60 (four-digit numbers) | In progress |
| Scalar FizzBuzz (EXP057 on EXP056 diagnostic) | 17/40 | 28/40 | In progress |
| Variable-bound loop trace (EXP057) | 9/57 | 0/60 | In progress |
| One-step loop transition (EXP058) | 28/40 | 37/80 | In progress |
| Full autonomous loop rollout (EXP058) | 1/17 | 0/24 | In progress |

All listed tasks use model-generated answers, with no arithmetic solver supplying them. EXP058 feeds the generated next state back to the model without repair; it fails a rollout if the emitted symbols, intermediate states, or stop condition are wrong. The experiments use held-out inputs within each experiment, with some possible overlap with older training campaigns. Previously used diagnostic sets are not independent fresh tests. The shift columns test different regimes and must not be compared as a single leaderboard.

## What changed

- EXP055–056 separated elementary arithmetic and conditional decisions from whole-program generation.
- EXP057 added explicit decimal borrowing and counter traces. FizzBuzz on the previous shift diagnostic improved from 7/40 to 28/40; four-digit subtraction traces still failed.
- EXP058 curated a smaller targeted dataset, replacing older counter examples and deferring direct repetition, without deleting the originals. Correct one-step transitions rarely composed into a correct full loop. Previous large-number decrement performance decreased, so this checkpoint was not promoted.

**Current decision:** keep the more stable EXP057 checkpoint and strengthen numerical comparisons and counter transitions before repeating the loop benchmark. Basic has not passed the promotion gate. Successful isolated tasks do not establish general algorithmic reasoning or coding performance.

Next milestones will be documented with the experiment identifier, model size, data/evaluation split, measured correctness and regressions. See the [curriculum](CURRICULUM.md) and [earlier hybrid experiment](experiments/exp046.md) for separate evaluation of model-plus-tools.
