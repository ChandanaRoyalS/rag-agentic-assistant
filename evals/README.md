# Evaluation assets

Kept apart from application code (`src/`) and configuration (`config/`).

| Path | Contents |
|------|----------|
| `evals/datasets/` | Evaluation inputs, versioned with the code: the 80 Promptfoo queries (Step 10), the 150 RAGAS question–answer pairs (Step 11), red-team fixtures (Step 13). Synthetic data only. |
| `evals/results/` | Outputs of real evaluation runs, committed so that every number quoted in the README can be traced to a file. |

## Results policy

1. A number is reported only if a run of this project produced it.
2. Every result file records: date, git commit, mode (`mock` or `live`), the models used, and
   the settings in effect.
3. `mock` runs prove the harness works end to end. They are never quoted as quality results.
4. Improvement targets are hypotheses to test. The README reports whatever is measured,
   including when a target is not met.
