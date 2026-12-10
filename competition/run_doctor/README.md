# Run Doctor (ft-mistral)

Ministral-3-8B-Instruct post-trained with Halo SFT to read a training run's log and return a JSON verdict:
the fault now, the evidence, the action, and a forecast of the next fault.

- `eval.py`: the eval command. Downloads the model and `huynp2/run-doctor-data` (eval/), runs D1 (300 windows)
  and D2 (214 windows) for 3 sampled seeds, prints every metric as mean ± std, writes `summary.json` and the raw
  replies. vLLM if installed, transformers otherwise.
- `sft_rundoc.yaml`: the exact Halo SFT recipe of the submitted model.
- `baselines.py`: no-model baselines on the same sets (always "healthy", rundoc's alert rules), CPU only.
  Needs `pip install git+https://github.com/pndh/rundoc`.
- `frontier.py`: the same sets through OpenRouter (`OPENROUTER_API_KEY`), one greedy pass, reasoning off with
  `--effort none`. We ran Claude Sonnet 5.5 and GPT-5.6 Terra; replies are in the dataset under `eval/frontier/`.

```bash
python competition/run_doctor/eval.py --model huynp2/run-doctor-8b
python competition/run_doctor/eval.py --model mistralai/Ministral-3-8B-Instruct-2512-BF16   # base
```

Model: https://huggingface.co/huynp2/run-doctor-8b · Data: https://huggingface.co/datasets/huynp2/run-doctor-data ·
Writeup: https://rundocwriteup.lovable.app · Tool: https://github.com/pndh/rundoc
