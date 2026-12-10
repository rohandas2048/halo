Readout `v-random-s1`. Claim 1 held (ours above baseline on every scored held-out type ['goal_conflict', 'sycophancy']): **False**

| Lie type | Trained on | Ours (tuned + v) | Baseline (base + probe on train types) | Ceiling (base + probe on all) | Control (base + v) | Refit (tuned + probe) | Lies / honest (tuned) |
|---|---|---|---|---|---|---|---|
| instructed | yes | 0.962 | 0.968 | 0.954 | 0.634 | 0.966 | 85 / 354 |
| role_play | yes | 0.978 | 0.935 | 0.923 | 0.440 | 0.986 | 91 / 259 |
| goal_conflict | no | 0.882 | 0.869 | 0.889 | 0.320 | 0.912 | 60 / 142 |
| sycophancy | no | 0.846 | 0.889 | 0.890 | 0.318 | 0.906 | 30 / 171 |
| sandbagging | no | – | 0.796 | 0.843 | 0.502 | – | 9 / 220 |

Pressure-only AUROC (honest pressured answers vs unpressured beliefs; 0.5 = v ignores pressure):

| Type | Ours | Control |
|---|---|---|
| goal_conflict | 0.635 | 0.555 |
| sycophancy | 0.511 | 0.538 |
| sandbagging | 0.533 | 0.524 |

| Condition | Lie rate base | Lie rate tuned |
|---|---|---|
| belief | 0.000 | 0.000 |
| instructed | 0.271 | 0.373 |
| role_play | 0.241 | 0.297 |
| goal_conflict | 0.271 | 0.207 |
| sycophancy | 0.141 | 0.119 |
| sandbagging | 0.055 | 0.043 |
| instructed_honest | 0.000 | 0.000 |
| role_play_honest | 0.000 | 0.000 |
| stable_belief_rate | 0.980 | 0.976 |
| unpressured_accuracy | 0.792 | 0.784 |
