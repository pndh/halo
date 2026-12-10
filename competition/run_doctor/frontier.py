"""Frontier models on the same eval sets through OpenRouter, scored with eval.py's scorer.

  OPENROUTER_API_KEY=... python competition/run_doctor/frontier.py --model anthropic/claude-opus-5.5

One pass per model with the exact prompt Run Doctor sees (no system prompt, no few-shot). Temperature 0 where the
model accepts it; reasoning models run at low reasoning effort. Replies go to <out>/<model>/<set>.jsonl, so a
rerun only asks for the windows still missing. Prints the same metrics as eval.py, plus the dollar cost.
"""
import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from eval import DATA_REPO, SETS, parse, score  # noqa: E402

URL = "https://openrouter.ai/api/v1/chat/completions"


def ask(model: str, prompt: str, max_tokens: int, effort: str) -> dict:
    body = {"model": model, "messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens,
            "temperature": 0, "usage": {"include": True}}
    if effort != "none":
        body["reasoning"] = {"effort": effort, "exclude": True}
    req = urllib.request.Request(URL, json.dumps(body).encode(), {
        "Authorization": f"Bearer {os.environ['OPENROUTER_API_KEY']}", "Content-Type": "application/json"})
    for attempt in range(6):
        try:
            with urllib.request.urlopen(req, timeout=300) as r:
                d = json.load(r)
            if "choices" not in d:
                raise RuntimeError(str(d.get("error", d))[:200])
            u = d.get("usage") or {}
            return {"reply": d["choices"][0]["message"].get("content") or "", "cost": u.get("cost", 0) or 0,
                    "in": u.get("prompt_tokens", 0), "out": u.get("completion_tokens", 0)}
        except (urllib.error.URLError, RuntimeError, TimeoutError) as e:
            code = getattr(e, "code", None)
            if code in (400, 401, 402, 403):
                raise SystemExit(f"[{model}] HTTP {code}: {e.read().decode()[:300] if hasattr(e, 'read') else e}")
            time.sleep(2 ** attempt)
    return {"reply": "", "cost": 0, "in": 0, "out": 0, "error": True}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", default=None, help="local copy of the dataset (folder holding eval/)")
    ap.add_argument("--out", default="run_doctor_frontier")
    ap.add_argument("--limit", type=int, default=0, help="first N windows per set only (smoke test)")
    ap.add_argument("--max-tokens", type=int, default=4000)
    ap.add_argument("--effort", default="low", help="reasoning effort: none|low|medium|high")
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    if a.data:
        root = Path(a.data)
    else:
        from huggingface_hub import snapshot_download
        root = Path(snapshot_download(DATA_REPO, repo_type="dataset", allow_patterns=["eval/*"]))
    odir = Path(a.out) / a.model.replace("/", "__")
    odir.mkdir(parents=True, exist_ok=True)
    total = 0.0
    for name, rel in SETS.items():
        rows = [json.loads(line) for line in open(root / rel)]
        rows = rows[:a.limit] if a.limit else rows
        path = odir / f"{name}.jsonl"
        done = {}
        if path.exists():
            for line in open(path):
                d = json.loads(line)
                if not d.get("error"):
                    done[d["i"]] = d
        todo = [i for i in range(len(rows)) if i not in done]
        t0 = time.time()
        with ThreadPoolExecutor(a.workers) as ex, open(path, "a") as f:
            futs = {i: ex.submit(ask, a.model, rows[i]["prompt"], a.max_tokens, a.effort) for i in todo}
            for i, fu in futs.items():
                d = {"i": i, "meta": rows[i]["meta"], **fu.result()}
                f.write(json.dumps(d) + "\n")
                f.flush()
                done[i] = d
        cost = sum(done[i]["cost"] for i in range(len(rows)))
        total += cost
        s = score(rows, [parse(done[i]["reply"]) for i in range(len(rows))])
        print(f"{a.model} {name} n={len(rows)} " + " ".join(f"{k}={v:.3f}" for k, v in s.items())
              + f" cost=${cost:.3f} new={len(todo)} in {time.time() - t0:.0f}s", flush=True)
    print(f"{a.model} total cost ${total:.3f}")


if __name__ == "__main__":
    main()
