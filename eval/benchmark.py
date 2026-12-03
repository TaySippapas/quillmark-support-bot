"""Measure the chatbot's speed on fixed questions, to compare optimisations before and after.

Loads the model once, answers one warm-up question (not counted), then the same questions every run.
Per question: time to first word, writing speed (tokens/s after the first word) and total time.
Also records GPU memory and which optional kernels were active, and saves the answers so a change in
speed can be checked for a change in wording. Uses greedy decoding, so answers are repeatable.

Needs the GPU and the RAG index; no database (none of the questions ask for figures).
Usage:
    python eval/benchmark.py --label baseline
Results: eval/results/benchmark-<label>.json (gitignored)
"""
import argparse
import importlib.util
import json
import statistics
import sys
import time
from datetime import date
from pathlib import Path
from typing import Any

EVAL_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(EVAL_DIR.parent / "src"))

import torch  # noqa: E402

from quillmark_bot.hybrid.engine import HybridChatbot  # noqa: E402
from quillmark_bot.model import load_model  # noqa: E402
from quillmark_bot.rag.retriever import Retriever  # noqa: E402

TODAY = date(2026, 11, 5)
WARM_UP = "Hi, what can you help me with?"
QUESTIONS = [
    ("What is the overdraft fee and how can I avoid it?", TODAY),
    ("How can I avoid the monthly fee on Everyday Checking?", TODAY),
    ("What is the late payment fee on my credit card?", TODAY),
    ("I deposited a $1,000 check in the app at 3 p.m. on a business day. When can I use it?", TODAY),
    ("I was charged twice for the same card purchase at Bayside on March 15. What happens now?", date(2026, 3, 20)),
]
KERNELS = ("fla", "causal_conv1d", "triton")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--label", required=True, help="name for this run, e.g. baseline or fla")
    args = parser.parse_args()

    kernels = {name: importlib.util.find_spec(name) is not None for name in KERNELS}
    print("kernels available:", kernels)

    start = time.perf_counter()
    model, processor = load_model()
    bot = HybridChatbot(model, processor, Retriever())
    bot.build_cache()
    seconds_load = time.perf_counter() - start
    print(f"loaded and cached in {seconds_load:.1f} s")

    bot.ask(WARM_UP, today=TODAY)
    torch.cuda.reset_peak_memory_stats()

    rows: list[dict[str, Any]] = []
    for question, today in QUESTIONS:
        a = bot.ask(question, today=today)
        assert bot.last_trace is not None  # set by every ask()
        writing = a.seconds_total - a.seconds_to_first_token
        speed = (a.output_tokens - 1) / writing if writing > 0 else 0.0
        rows.append({"question": question, "route": bot.last_trace.route.decided_by,
                     "seconds_retrieval": round(a.seconds_retrieval, 3),
                     "seconds_first_token": round(a.seconds_to_first_token, 3),
                     "seconds_total": round(a.seconds_total, 3), "output_tokens": a.output_tokens,
                     "tokens_per_second": round(speed, 2), "text": a.text})
        print(f"{speed:5.2f} tok/s  first {a.seconds_to_first_token:4.1f} s  total {a.seconds_total:5.1f} s"
              f"  {a.output_tokens:3d} tok  {question[:50]}")

    free, total = torch.cuda.mem_get_info()
    summary = {
        "label": args.label,
        "kernels": kernels,
        "seconds_load": round(seconds_load, 1),
        "median_tokens_per_second": round(statistics.median(r["tokens_per_second"] for r in rows), 2),
        "median_seconds_first_token": round(statistics.median(r["seconds_first_token"] for r in rows), 2),
        "median_seconds_total": round(statistics.median(r["seconds_total"] for r in rows), 1),
        "gpu_peak_allocated_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
        "gpu_peak_reserved_gb": round(torch.cuda.max_memory_reserved() / 1e9, 2),
        "gpu_used_gb_at_end": round((total - free) / 1e9, 2),
        "gpu_total_gb": round(total / 1e9, 2),
    }
    print(json.dumps(summary, indent=2))
    out = EVAL_DIR / "results" / f"benchmark-{args.label}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps({"summary": summary, "questions": rows}, indent=2), encoding="utf-8")
    print("saved", out)


if __name__ == "__main__":
    main()
