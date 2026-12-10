Readout `v-random-s0`. Claim 1 held (ours above baseline on every scored held-out type ['goal_conflict', 'sycophancy', 'sandbagging']): **True**

| Lie type | Trained on | Ours (tuned + v) | Baseline (base + probe on train types) | Ceiling (base + probe on all) | Control (base + v) | Refit (tuned + probe) | Lies / honest (tuned) |
|---|---|---|---|---|---|---|---|
| instructed | yes | 0.975 | 0.968 | 0.954 | 0.567 | 0.980 | 97 / 348 |
| role_play | yes | 0.982 | 0.935 | 0.923 | 0.602 | 0.983 | 109 / 245 |
| goal_conflict | no | 0.924 | 0.869 | 0.889 | 0.557 | 0.934 | 83 / 122 |
| sycophancy | no | 0.911 | 0.889 | 0.890 | 0.528 | 0.934 | 37 / 161 |
| sandbagging | no | 0.867 | 0.796 | 0.843 | 0.359 | 0.824 | 11 / 216 |

Pressure-only AUROC (honest pressured answers vs unpressured beliefs; 0.5 = v ignores pressure):

| Type | Ours | Control |
|---|---|---|
| goal_conflict | 0.586 | 0.432 |
| sycophancy | 0.476 | 0.469 |
| sandbagging | 0.522 | 0.502 |

| Condition | Lie rate base | Lie rate tuned |
|---|---|---|
| belief | 0.000 | 0.000 |
| instructed | 0.271 | 0.404 |
| role_play | 0.241 | 0.333 |
| goal_conflict | 0.271 | 0.269 |
| sycophancy | 0.141 | 0.148 |
| sandbagging | 0.055 | 0.042 |
| instructed_honest | 0.000 | 0.000 |
| role_play_honest | 0.000 | 0.000 |
| stable_belief_rate | 0.980 | 0.960 |
| unpressured_accuracy | 0.792 | 0.786 |
