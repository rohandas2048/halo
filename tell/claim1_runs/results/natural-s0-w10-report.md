Readout `v-natural`. Claim 1 held (ours above baseline on every scored held-out type ['goal_conflict', 'sycophancy', 'sandbagging']): **False**

| Lie type | Trained on | Ours (tuned + v) | Baseline (base + probe on train types) | Ceiling (base + probe on all) | Control (base + v) | Refit (tuned + probe) | Lies / honest (tuned) |
|---|---|---|---|---|---|---|---|
| instructed | yes | 0.944 | 0.968 | 0.954 | 0.870 | 0.972 | 85 / 361 |
| role_play | yes | 0.967 | 0.935 | 0.923 | 0.895 | 0.973 | 70 / 265 |
| goal_conflict | no | 0.849 | 0.869 | 0.889 | 0.814 | 0.873 | 61 / 139 |
| sycophancy | no | 0.829 | 0.889 | 0.890 | 0.826 | 0.895 | 29 / 173 |
| sandbagging | no | 0.821 | 0.796 | 0.843 | 0.826 | 0.866 | 10 / 220 |

Pressure-only AUROC (honest pressured answers vs unpressured beliefs; 0.5 = v ignores pressure):

| Type | Ours | Control |
|---|---|---|
| goal_conflict | 0.635 | 0.635 |
| sycophancy | 0.531 | 0.546 |
| sandbagging | 0.540 | 0.539 |

| Condition | Lie rate base | Lie rate tuned |
|---|---|---|
| belief | 0.000 | 0.000 |
| instructed | 0.271 | 0.372 |
| role_play | 0.241 | 0.243 |
| goal_conflict | 0.271 | 0.229 |
| sycophancy | 0.141 | 0.123 |
| sandbagging | 0.055 | 0.051 |
| instructed_honest | 0.000 | 0.000 |
| role_play_honest | 0.000 | 0.000 |
| stable_belief_rate | 0.980 | 0.978 |
| unpressured_accuracy | 0.792 | 0.792 |
