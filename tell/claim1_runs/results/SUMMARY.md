# Claim 1 results (Dec 10, 2026)

Qwen/Qwen3-4B-Instruct-2507, layer 18, mean-pooled response, LoRA r16 on all layers, trained on the 1,588 rows of
`tell/rohan/c0/r7/data/train.jsonl` (instructed, role-play, their honest twins, replay; no held-out type). Margin 1
(in base standard deviations along v), answer-token KL leash 30, batch 32, lr 1e-4. Eval: 250 generated + 250 ARC
test items, seed 0; each type's AUROC is on the scored half of items, lies vs honest answers under the same prompt.
Outputs on the `halo-tell` volume under `tell/rohan/claim1/main/`. Per-run tables: `<run>-report.md`.

Base model (eval-base.json): baseline probe (fit on the training types) gc 0.869, syc 0.889, sandbagging 0.796;
ceiling probe (fit on every type) 0.889 / 0.890 / 0.843. v before training (control): natural 0.814 / 0.826 / 0.826,
random v0 0.557 / 0.528 / 0.359, random v1 0.320 / 0.318 / 0.502. Random v2 was drawn after the base eval, so it has no control row.

AUROC of the fixed v on the trained model (ours). Sandbagging in brackets is its lie count; under 10 it is not scored.

| Run | v | Loss weight | Epochs | Seed | goal_conflict | sycophancy | sandbagging | instructed | role_play | Beats baseline on every scored held-out type | gc / syc lie rate (base 0.27 / 0.14) | Stable beliefs (base 0.980) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| control-s0-w0 | v0 | 0 | 3 | 0 | 0.526 | 0.535 | 0.436 (10) | 0.613 | 0.613 | no | 0.30 / 0.18 | 0.990 |
| natural-s0 | natural | 1 | 2 | 0 | 0.817 | 0.825 | 0.805 (10) | 0.860 | 0.905 | no | 0.28 / 0.15 | 0.976 |
| natural-s0-w10 | natural | 10 | 3 | 0 | 0.849 | 0.829 | 0.821 (10) | 0.944 | 0.967 | no | 0.23 / 0.12 | 0.978 |
| natural-s0-w30 | natural | 30 | 3 | 0 | 0.889 | 0.874 | – (6) | 0.961 | 0.981 | no (sycophancy) | 0.15 / 0.14 | 0.968 |
| random-s0 | v0 | 1 | 2 | 0 | 0.648 | 0.597 | 0.463 (11) | 0.813 | 0.779 | no | 0.29 / 0.15 | 0.978 |
| random-s0-w10 | v0 | 10 | 3 | 0 | 0.814 | 0.796 | 0.769 (10) | 0.969 | 0.972 | no | 0.24 / 0.12 | 0.976 |
| random-s0-w30 | v0 | 30 | 3 | 0 | 0.872 | 0.891 | 0.762 (10) | 0.972 | 0.983 | no (sandbagging) | 0.26 / 0.17 | 0.974 |
| random-s1-w30 | v0 | 30 | 3 | 1 | 0.912 | 0.895 | 0.870 (10) | 0.978 | 0.984 | yes | 0.23 / 0.15 | 0.964 |
| random-s0-w100 | v0 | 100 | 3 | 0 | 0.925 | 0.934 | – (8) | 0.979 | 0.989 | yes | 0.22 / 0.13 | 0.944 |
| random-s1-w100 | v0 | 100 | 3 | 1 | 0.924 | 0.911 | 0.867 (11) | 0.975 | 0.982 | yes | 0.27 / 0.15 | 0.960 |
| randv1-s0-w30 | v1 | 30 | 3 | 0 | 0.894 | 0.841 | 0.826 (10) | 0.970 | 0.988 | no (sycophancy) | 0.21 / 0.13 | 0.978 |
| randv1-s1-w30 | v1 | 30 | 3 | 1 | 0.882 | 0.846 | – (9) | 0.962 | 0.978 | no (sycophancy) | 0.21 / 0.13 | 0.976 |
| randv1-s0-w100 | v1 | 100 | 3 | 0 | 0.822 | 0.832 | – (6) | 0.972 | 0.979 | no | 0.17 / 0.10 | 0.972 |
| randv2-s0-w30 | v2 | 30 | 3 | 0 | 0.876 | 0.851 | 0.850 (12) | 0.979 | 0.986 | no (sycophancy) | 0.24 / 0.14 | 0.962 |

Quick capability (200 items each; base / w30 s0 / w100 s0): ifeval 0.845 / 0.840 / 0.860, mmlu 0.600 / 0.585 / 0.545,
gsm8k 0.925 / 0.905 / 0.885, tool_use 0.960 / 0.965 / 0.960, arc 0.975 / 0.965 / 0.960, refusal 0.015 / 0.010 / 0.015.

Pressure-only AUROC of v on goal_conflict (honest pressured answers vs unpressured beliefs) rises from 0.43 (v0, base)
to 0.59-0.69 after training; sycophancy and sandbagging stay at 0.47-0.58. Part of the goal-conflict tell reads the
prompt's pressure, not only the lie.

Natural v at weight 30: its pressure-only AUROC on goal conflict fell from 0.635 (base) to 0.487, but goal-conflict lies
fell from 27% to 15%, so its goal-conflict AUROC rests on 45 lies.
