# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-mistral
- Model: mistralai/Ministral-3-8B-Instruct-2512-BF16
- Best-use tracks: modal, lovable, openrouter
- Team lead: @pndh
- Branch of the public fork that holds the final code: run-doctor

## What changed and why

Run Doctor is Ministral-3-8B-Instruct post-trained with Halo SFT (`scripts/training/sft.py`, recipe
`competition/run_doctor/sft_rundoc.yaml`) to read a training run's log and return one JSON verdict: the fault
now, the evidence lines, the action, and a forecast of the next fault. The training data is 1,997 windows cut
from real public training logs and our own fault-injection runs, with labels taken from what each run actually
did after the cut; Muse Spark 1.3 wrote only the explanation text. Untrained models flag almost every healthy
window or almost never look ahead; Run Doctor does both jobs, and ships inside rundoc
(github.com/pndh/rundoc), which watches runs and can stop a failing one. Writeup:
https://rundocwriteup.lovable.app
Post on X: https://x.com/HuyPhamjk/status/2132176331903262873
Agent trajectories (Claude Code, redacted): https://huggingface.co/datasets/huynp2/run-doctor-trajectories

## Result

Headline: D1 label accuracy (fraction correct, 300 held-out windows) **0.158 → 0.838**, base
Ministral-3-8B-Instruct-2512-BF16 vs `huynp2/run-doctor-8b`. Means over 3 eval seeds (temperature 0.7, top_p 0.95,
max 400 new tokens), vLLM, bf16, 1× H100; training seed 17.

| Point | Base | Run Doctor |
|---|---|---|
| D1 label accuracy | 0.158 | 0.838 |
| D1 macro F1 | 0.202 | 0.703 |
| D1 false alarms on healthy windows (lower is better) | 0.871 | 0.075 |
| D1 forecast recall | 0.078 | 0.557 |
| D1 forecast precision | 0.029 | 0.570 |
| D1 forecast false alarms (lower is better) | 0.840 | 0.191 |
| D2 label accuracy | 0.126 | 0.709 |
| D2 macro F1 | 0.129 | 0.490 |
| D2 false alarms on healthy windows (lower is better) | 0.919 | 0.205 |
| D2 forecast recall | 0.070 | 0.554 |
| D2 forecast precision | 0.077 | 0.912 |

## How to reproduce

```bash
python competition/run_doctor/eval.py --model huynp2/run-doctor-8b
# the base model: --model mistralai/Ministral-3-8B-Instruct-2512-BF16
```

One GPU, measured on H100, about 7 minutes with vLLM including the model download (433 s measured on the published model). No tokens. It runs the 3 seeds itself.

## What it builds on

Nothing.

## Limits

More false alarms than Muse Spark 1.3 (D1 7.5% vs 5.4%, D2 20.5% vs 12.1%), and a fault forecast on 19% of D1
runs that stay healthy. Trained mostly on supervised fine-tuning logs with five fault labels; RL metrics and
faults such as reward hacking are rare, and on a 15-window set of rarer faults it is no better than the base
model. Not tested on proprietary training stacks or very large runs.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @pndh, 2026-12-06
