# Paper outline (NeurIPS 2027 target, draft)

Working title: **Silent Memory: Spiking Recurrent Language Models Retain Facts They Cannot Transmit**

Status: plan. Only the results marked *observed* below exist in this repository; everything else is a planned experiment with a pre-registered decision rule. Chinese protocol details: [neurips_protocol.md](neurips_protocol.md).

## One-sentence claim (to be tested)

In a spiking recurrent LM with binary communication, task information persists in the sub-threshold membrane potential long after the model's own output has fallen to chance, and this gap between *decodable* and *used* information is larger than in gated RNNs with the same per-sequence state bytes.

If the gap is not larger than in matched LSTM/GRU baselines, the claim is dropped and the paper is not submitted as an SNN paper (see kill criteria).

## Observed so far (3 exploratory seeds 42/44/45, width 48, 2 layers, 768 B state)

| Evidence | Source |
| --- | --- |
| Distance 64: backbone single-query accuracy ~50%, first-layer pre-query membrane-potential probe 70.5%, spike probe ~51%, label-shuffled probe 49.9% | README §Ⅻ, [calibration26.md](calibration26.md) |
| Swapping the pre-query layer-1 membrane potential changes the answer logit margin by −3.35 at distance 4 but only −0.009 at distance 64 | README §Ⅻ |
| A readout fitted at distance 4 does not transfer to distance 64 (50.1%); per-key threshold recalibration does not help (50.8%) | [calibration26.md](calibration26.md) |
| Continuous or four-level transmission beats binary at matched reset rule (near-distance 94.0% / 91.6% vs 86.5%) | README §Ⅹ |
| `benchmark_silent.py` reproduces calibration26 seed 42 exactly on CPU (distance 4: 88.67 / 77.54; distance 64: 49.80 / 3.32) | `out/silent/regress42.jsonl` (local) |

## Hypotheses

- **H1 (existence, robust):** At distance ≥ 64 the best frozen linear probe on pre-query state beats the backbone, with seed-bootstrap 95% CI lower bound > 0, under every tested training budget and learning rate.
- **H2 (spike specificity):** The H1 gap for binary Soma exceeds that of LSTM and GRU at 768 B state (paired-by-seed bootstrap CI of the difference excludes 0). Four-level and continuous transmission sit in between.
- **H3 (bottleneck location):** In Soma the gap lives in the internal component (membrane potential) and not the transmitted one (spikes); in LSTM the analogue is cell vs hidden state.
- **H4 (recoverability):** A distance-agnostic readout trained only at distances 4/16/32 on the frozen backbone improves single-query accuracy at 64 over (a) the original model and (b) a key-only bias, while label-shuffle and cross-prefix permutation controls do not (EXP-3 in the protocol).

## Experiments

| ID | Question | Script | Decision |
| --- | --- | --- | --- |
| E1 (#38) | H1–H3 at the original budget: 5 transmission/architecture modes (binary, four-level, continuous Soma; LSTM; GRU), confirmatory seeds 51–60, distances 4–128 | `benchmark_silent.py` | H2 CI excludes 0 at distance 64 |
| E2 (#38) | Is the gap an under-training artefact? Same grid at 256 / 1024 / 4096 updates × lr 0.001 / 0.003 / 0.01; report each mode at its best validation lr | `benchmark_silent.py --updates --lr` | H1/H2 hold at the largest budget |
| E3 (#39) | H4: frozen distance-agnostic readout | to be written (protocol EXP-3) | protocol decision rule |
| E4 | Mechanism: factorial of transmission (binary/continuous) × reset (subtractive/none), matched data and budget | to be written | effect changes only with the manipulated factor |
| E5 (#40) | Scale and natural data: width 256–1024, 4–8 layers, distance-bucketed byte NLL on PG-19 or enwik8; optionally SHD/psMNIST for the SNN community | to be written; needs a faster recurrence than the Python time loop | H1/H2 direction preserved |
| E6 | Minimal fix (sub-threshold readout tap, graded spikes at readout only, or learned refresh spikes) with transmitted-bits accounting | to be written | beats an equal-parameter wider Soma at extrapolated distances, else no method claim |
| E7 | State-budget sweep (192 B to 3 KiB) and a diagonal linear SSM baseline | to be written | gap-vs-bytes curves separate the families |

E5 also covers MQAR and probing the public SpikeGPT-216M checkpoint. The full Chinese plan, venue strategy and reviewer-risk table live in the Obsidian note `Soma/04 NeurIPS 论文方案.md`.

All runs record parameters, state bytes, training loss and wall time per job; raw JSONL is kept per job.

## Figures

1. Accuracy vs distance: backbone vs best pre-query probe, one panel per mode (the "silent memory" gap).
2. Paired gap difference (binary − mode) at each distance with 95% bootstrap CI.
3. Gap vs training budget (E2), showing whether it closes with more updates.
4. Intervention: logit-margin change after swapping each state component, by distance.
5. E3 readout recovery with negative controls.

## Kill criteria (decide by 2027-02-28)

- H2 fails at the best E2 budget for both LSTM and GRU → no SNN-specific claim; retarget to an analysis venue (TMLR or a workshop) as "decodable ≠ used in finite-state RNNs".
- H1 closes with more training → report as an optimisation artefact; do not submit.
- H4 fails → submit only as an analysis paper; no method claim.

## Positioning (related work to cover)

Probing validity (control tasks, amnesic probing, causal interventions); spiking LMs (SpikeGPT, SpikeLM, SpikingBrain and similar); recurrent SNN memory (LSNN / adaptive thresholds, e-prop, surrogate-gradient SRNNs); state-space and linear-recurrent models with fixed state; memory-capacity studies of RNNs. Each citation must be checked before use.

## Timeline

| Month | Work |
| --- | --- |
| 2027-01 | E1 + E2 on CPU (each job seconds to minutes); E3 implementation |
| 2027-02 | E3, E4; kill/continue decision |
| 2027-03 | E5 on GPUs |
| 2027-04 | Writing, figures, related work |
| 2027-05 | Submission (check the official NeurIPS 2027 deadlines) |
