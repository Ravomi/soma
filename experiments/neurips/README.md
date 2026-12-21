# NeurIPS experiments

Index of the experiments in the paper plan (`docs/paper_outline.md`). Every script runs from the repository root, writes one JSON object per line to stdout, and is launched in bulk by [run.sh](run.sh), which stores results under `out/neurips/<exp>/<tag>/` (git-ignored) together with `MANIFEST` (git revision, host, interpreter, settings), `JOBS` (exact commands) and `logs/`.

```bash
experiments/neurips/run.sh smoke          # seconds; checks every entry point, proves nothing
experiments/neurips/run.sh e1 grid-v1     # E1/E2 grid
SEEDS="51 52" UPDATES=256 experiments/neurips/run.sh e3 try   # override any list
```

| ID | Question | Issue | Code | Default grid | Status |
| --- | --- | --- | --- | --- | --- |
| E1/E2 | Is the frozen accessibility gap larger for binary Soma than for LSTM/GRU at 768 B state? Robust to budget and lr? | #38 | `benchmark_silent.py` | 5 modes × seeds 51–60 × updates 256/1024/4096 × lr 0.001/0.003/0.01 | **done (kill criteria triggered)** |
| E3 | Does a readout fitted only at distances 4/16/32 on the frozen backbone recover distance 64? | #39 | `experiments/neurips/e3_readout.py` | binary, seeds 51–60, 256 updates | closed (`not planned` after #38) |
| E4 | Which factor hides the memory: transmission or reset? How do readout directions drift with distance? | #41 | `benchmark_silent.py` (`*-noreset` modes), `experiments/neurips/e4_geometry.py` | 4 factorial modes + geometry, seeds 51–60 | closed (`not planned` after #38) |
| E5 | Does the gap survive scale and natural data (MQAR, SpikeGPT-216M, byte-level text)? | #40 | not written | — | closed (`not planned` after #38) |
| E6 | Can a minimal fix make silent memory accessible at near-binary communication cost? | #42 | not written | — | closed (`not planned` after #38) |
| E7 | How does the gap scale with state bytes, including a diagonal linear SSM? | #43 | `benchmark_silent.py --width`, mode `ssm` | widths 12–192 (192 B–3 KiB) × 5 modes | closed (`not planned` after #38) |

Rules shared by all experiments: confirmatory seeds 51–60 (42/44/45 were exploratory); results are reported per seed and aggregated with a paired, seed-level bootstrap (10,000 resamples, 95% interval); every record carries parameters, state bytes and wall time. A row is only marked as having results after its JSONL and summary are linked from the issue.
