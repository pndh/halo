"""Run Doctor eval: score a model on held-out windows from real public training logs.

One command, on one GPU:

    python competition/run_doctor/eval.py --model huynp2/run-doctor-8b
    python competition/run_doctor/eval.py --model mistralai/Ministral-3-8B-Instruct-2512-BF16

It uses vLLM when it is installed (Halo's vLLM image, halo:vllm-0.32.0) and plain transformers otherwise
(Halo's training image). Our numbers were measured with vLLM.

Each window is a training log cut at some step, rendered by rundoc (github.com/pndh/rundoc). The model must
answer with one JSON verdict: the fault now, and a forecast of the next fault. Labels come from what the run
actually did after the cut. Sets (dataset huynp2/run-doctor-data, folder eval/):

    D1  d1_forecast.jsonl  300 windows, 177 runs, cut at a random point
    D2  d2_event.jsonl     214 windows,  71 runs, cut near a fault

Both sets share no run and no author with the training data. Seeds 1..N sample at temperature 0.7, top_p 0.95.
Headline metric (result.value): D1 label accuracy. All metrics and both sets are printed, as mean ± std over
seeds, and written to --out/summary.json. Needs one GPU, no tokens; about 7 minutes on an H100 with vLLM, model download included.
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import os
import statistics
import time
from pathlib import Path

DATA_REPO = "huynp2/run-doctor-data"
SETS = {"D1": "eval/d1_forecast.jsonl", "D2": "eval/d2_event.jsonl"}
# the fault labels a verdict may use (rundoc/prompt.py, as listed in every prompt)
FAULTS = {"healthy", "divergence_nan", "loss_spike", "grad_explosion", "loss_divergence", "overfitting", "collapse",
          "reward_hacking", "noisy_eval_win", "oom", "stalled", "plateau", "job_terminated",
          "silent_save_failure", "eval_truncation"}


def parse(text: str) -> dict | None:
    """The JSON verdict in a reply, or None if there is none or its fault label is unknown."""
    s, e = text.find("{"), text.rfind("}")
    if s < 0 or e <= s:
        return None
    try:
        d = json.loads(text[s:e + 1])
    except json.JSONDecodeError:
        return None
    return d if isinstance(d, dict) and d.get("fault") in FAULTS else None


def forecast_fault(v: dict | None) -> str:
    """The forecast's fault, or healthy when the forecast is missing or malformed."""
    f = (v or {}).get("forecast")
    if not isinstance(f, dict) or f.get("fault") not in FAULTS:
        return "healthy"
    try:
        float(f.get("probability", 0))
        if int(f.get("horizon_steps") or 0) <= 0:
            return "healthy"
    except (TypeError, ValueError):
        return "healthy"
    return f["fault"]


def score(rows: list[dict], preds: list[dict | None]) -> dict:
    f1 = lambda t, fp, fn: 2 * t / (2 * t + fp + fn) if t else 0.0  # noqa: E731
    ok = healthy = alarms = 0
    per = collections.defaultdict(lambda: [0, 0, 0])  # tp, fp, fn per label
    for r, p in zip(rows, preds):
        gold = r["meta"]["fault"]
        pred = p["fault"] if p else "healthy"
        if pred in r["meta"].get("accept", []):
            pred = gold
        if gold == "healthy":
            healthy += 1
            alarms += pred != "healthy"
        ok += pred == gold
        if pred == gold:
            per[gold][0] += 1
        else:
            per[pred][1] += 1
            per[gold][2] += 1
    labels = sorted({r["meta"]["fault"] for r in rows})
    fut = [(r["meta"]["forecast_target"]["fault"], forecast_fault(p)) for r, p in zip(rows, preds)
           if r["meta"].get("forecast_target")]
    bad = [(g, q) for g, q in fut if g != "healthy"]
    made = [(g, q) for g, q in fut if q != "healthy"]
    stay = [(g, q) for g, q in fut if g == "healthy"]
    nan = float("nan")
    return {
        "label_acc": ok / len(rows),
        "macro_f1": statistics.mean(f1(*per[k]) for k in labels),
        "false_alarm": alarms / healthy if healthy else nan,
        "forecast_recall": sum(g == q for g, q in bad) / len(bad) if bad else nan,
        "forecast_precision": sum(g == q for g, q in made) / len(made) if made else nan,
        "forecast_false_alarm": sum(q != "healthy" for _, q in stay) / len(stay) if stay else nan,
        "valid_json": sum(p is not None for p in preds) / len(rows),
    }


def fetch(model: str, data: str | None) -> tuple[str, dict[str, Path]]:
    from huggingface_hub import snapshot_download
    # the Ministral release ships both HF shards and a consolidated file; take only the HF shards
    path = model if os.path.isdir(model) else snapshot_download(model, ignore_patterns=["consolidated*", "*.pth"])
    droot = Path(data) if data else Path(snapshot_download(DATA_REPO, repo_type="dataset", allow_patterns=["eval/*"]))
    return path, {k: droot / v for k, v in SETS.items()}


def load_generator(path: str, max_tokens: int):
    """generate(messages_list, seed) -> replies, with vLLM if installed, else transformers. temperature 0.7, top_p 0.95."""
    try:
        from vllm import LLM, SamplingParams
    except ImportError:
        LLM = None
    if LLM is not None:
        llm = LLM(model=path, max_model_len=6144, gpu_memory_utilization=0.9, seed=0)

        def gen(msgs, seed):
            sp = SamplingParams(temperature=0.7, top_p=0.95, max_tokens=max_tokens, seed=seed)
            return [o.outputs[0].text for o in llm.chat(msgs, sp, use_tqdm=False)]
        return gen

    import torch
    from transformers import AutoModelForImageTextToText, AutoTokenizer
    print("[load] vLLM not installed: using transformers (slower; numbers within seed noise of vLLM's)", flush=True)
    tok = AutoTokenizer.from_pretrained(path)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForImageTextToText.from_pretrained(path, dtype=torch.bfloat16, device_map="cuda").eval()

    def gen(msgs, seed, bs=24):
        torch.manual_seed(seed)
        texts = [tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in msgs]
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))  # similar lengths per batch: less padding
        out = [""] * len(texts)
        for b in range(0, len(order), bs):
            idx = order[b:b + bs]
            enc = tok([texts[i] for i in idx], return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
            with torch.no_grad():
                g = model.generate(**enc, do_sample=True, temperature=0.7, top_p=0.95, max_new_tokens=max_tokens,
                                   pad_token_id=tok.pad_token_id)
            for i, row in zip(idx, g[:, enc["input_ids"].shape[1]:]):
                out[i] = tok.decode(row, skip_special_tokens=True)
        return out
    return gen


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="HF id or local dir of a full model")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--data", default=None, help="local copy of the dataset (folder holding eval/)")
    ap.add_argument("--out", default="run_doctor_eval")
    ap.add_argument("--max-tokens", type=int, default=400)
    ap.add_argument("--limit", type=int, default=0, help="first N windows per set only (smoke test)")
    a = ap.parse_args()

    t0 = time.time()
    path, files = fetch(a.model, a.data)
    generate = load_generator(path, a.max_tokens)
    print(f"[load] {a.model} ready in {time.time() - t0:.0f} s", flush=True)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    summary = {"model": a.model, "seeds": a.seeds, "sets": {}}
    for name, f in files.items():
        rows = [json.loads(line) for line in open(f)][: a.limit or None]
        msgs = [[{"role": "user", "content": r["prompt"]}] for r in rows]
        runs = []
        for seed in range(1, a.seeds + 1):
            t1 = time.time()
            texts = generate(msgs, seed)
            preds = [parse(t) for t in texts]
            s = score(rows, preds)
            runs.append(s)
            with open(out / f"{name}_seed{seed}.jsonl", "w") as g:
                for r, t in zip(rows, texts):
                    g.write(json.dumps({"meta": r["meta"], "reply": t}) + "\n")
            print(f"[{name} seed {seed}] " + " ".join(f"{k} {v:.3f}" for k, v in s.items())
                  + f" ({time.time() - t1:.0f} s)", flush=True)
        agg = {}
        for k in runs[0]:
            vals = [r[k] for r in runs if not math.isnan(r[k])]
            if vals:
                agg[k] = [round(statistics.mean(vals), 4), round(statistics.pstdev(vals), 4)]
        summary["sets"][name] = {"n": len(rows), "mean_std": agg, "runs": runs}
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    keys = ["label_acc", "macro_f1", "false_alarm", "forecast_recall", "forecast_precision", "forecast_false_alarm"]
    print(f"\nRun Doctor eval · {a.model} · {a.seeds} seeds (mean ± std)")
    print(f"{'set':<4}" + "".join(f"{k:>22}" for k in keys))
    for name, s in summary["sets"].items():
        cells = [f"{s['mean_std'][k][0]:.3f} ± {s['mean_std'][k][1]:.3f}" if k in s["mean_std"] else "n/a" for k in keys]
        print(f"{name:<4}" + "".join(f"{c:>22}" for c in cells))
    print(f"\nheadline (D1 label accuracy): {summary['sets']['D1']['mean_std']['label_acc'][0]:.3f}"
          f"   total {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
