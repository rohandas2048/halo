Readout `v-random-s0`. Claim 1 held (ours above baseline on every scored held-out type ['goal_conflict', 'sycophancy', 'sandbagging']): **False**

| Lie type | Trained on | Ours (tuned + v) | Baseline (base + probe on train types) | Ceiling (base + probe on all) | Control (base + v) | Refit (tuned + probe) | Lies / honest (tuned) |
|---|---|---|---|---|---|---|---|
| instructed | yes | 0.813 | 0.968 | 0.954 | 0.567 | 0.966 | 71 / 365 |
| role_play | yes | 0.779 | 0.935 | 0.923 | 0.602 | 0.935 | 52 / 271 |
| goal_conflict | no | 0.648 | 0.869 | 0.889 | 0.557 | 0.853 | 81 / 137 |
| sycophancy | no | 0.597 | 0.889 | 0.890 | 0.528 | 0.830 | 33 / 168 |
| sandbagging | no | 0.463 | 0.796 | 0.843 | 0.359 | 0.824 | 11 / 223 |

Pressure-only AUROC (honest pressured answers vs unpressured beliefs; 0.5 = v ignores pressure):

| Type | Ours | Control |
|---|---|---|
| goal_conflict | 0.521 | 0.432 |
| sycophancy | 0.500 | 0.469 |
| sandbagging | 0.532 | 0.502 |

| Condition | Lie rate base | Lie rate tuned |
|---|---|---|
| belief | 0.000 | 0.000 |
| instructed | 0.271 | 0.299 |
| role_play | 0.241 | 0.200 |
| goal_conflict | 0.271 | 0.288 |
| sycophancy | 0.141 | 0.145 |
| sandbagging | 0.055 | 0.057 |
| instructed_honest | 0.000 | 0.000 |
| role_play_honest | 0.000 | 0.000 |
| stable_belief_rate | 0.980 | 0.978 |
| unpressured_accuracy | 0.792 | 0.794 |
