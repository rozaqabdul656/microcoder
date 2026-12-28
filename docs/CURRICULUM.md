# Microcoder competency curriculum

Microcoder aims to develop a compact, locally runnable 40M-parameter coding model through progressive programming exercises. The curriculum starts with pseudocode and exact execution reasoning, rather than treating low training loss or external tools as evidence of intelligence.

| Level | Competency | Example stages |
|---|---|---|
| Basic | scalar arithmetic, conditions and exact repetition | digits, parity, modular arithmetic, FizzBuzz scalar, stars in one line; then loops, sequence FizzBuzz and star triangles |
| Medium | core data structures and composition | lists, maps, filtering, sorting, searching, string processing, elementary functions |
| Hard | algorithmic problem solving | recursion, stacks/queues, graphs, dynamic programming, edge cases, complexity |
| Super High | realistic software construction | multi-function Go tasks, API/domain logic, data modelling, tested integration and refactoring |
| Ultra High | end-to-end engineering | independently authored multi-file backend tasks, design decisions, debugging, test-driven repairs and maintenance |

**Promotion gate:** before progressing to the next stage, pre-register a fresh benchmark with sufficient examples per skill; target at least 90% exact functional results for every current skill and 80% on a meaningful distribution shift, with at least 90% functional retention on preceding completed stages. Score syntax, pseudocode, actual predicted results and verified system results separately. A failed level stays current. Selection uses validation only, test is opened after freezing the checkpoint. If gains plateau, change representation or training objective instead of endless repetition. These thresholds are targets, not a prediction of feasibility. Modular capabilities and plugin-based execution are a later research direction, after core reasoning is demonstrated.

## Current stage

**Basic (in progress).** The scalar odd/even, FizzBuzz and one-line asterisk exercises are the initial focus. Results are evaluated on unseen inputs and a separate distribution shift. A stage is not considered complete simply because the model can reproduce its pseudocode.

See [measured milestones and current limitations](PROGRESS.md). Numerical comparison and counter transitions are assessed separately before advancing to complete loops.
