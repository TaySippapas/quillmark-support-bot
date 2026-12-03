"""Where does the time for one generated token go? GPU work vs CPU overhead, and GPU time per model part.

torch.profiler can't trace this GPU on Windows (CUPTI_ERROR_INVALID_DEVICE), so this measures with CUDA
graphs instead: one decode step is recorded as a graph and replayed. A replay has no Python and no
job-by-job launching, so its time is the GPU's own work; timing events recorded inside the graph split
that time by model part.

Loads the model, builds the real cached prompt (~6,400 tokens of knowledge + one question) and reports:
  - speed with plain generate() and with the CUDA-graph decoder the chatbot uses (fast_decode.py);
  - one decode step run normally (model forward only) vs replayed as a graph -> CPU overhead per token;
  - GPU time per part: linear-attention layers, full-attention layers (and within them the attention
    calculation, the cache update and the weight projections), MLPs and the output layer;
  - the GPU's memory speed, to compare each part with how long just reading its data would take.

Needs the GPU; no database, no RAG index (the prompt is the cached knowledge + a question).
Usage:
    python eval/profile_tokens.py --label baseline
Results: eval/results/profile-<label>.json (gitignored)
"""
import argparse
import copy
import importlib.util
import json
import os
import statistics
import sys
import time
from collections import defaultdict
from collections.abc import Callable
from datetime import date
from pathlib import Path
from typing import Any

EVAL_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(EVAL_DIR.parent / "src"))
# The breakdown below steps through the model with the plain growing cache; the graph decoder is built
# separately (graph_speed) to measure the speed the chatbot really writes at
os.environ["QUILLMARK_FAST_DECODE"] = "0"

import torch  # noqa: E402
import transformers.models.qwen3_5.modeling_qwen3_5 as qwen  # noqa: E402
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS  # noqa: E402

from quillmark_bot.cag.engine import CAGChatbot  # noqa: E402
from quillmark_bot.cag.knowledge import build_knowledge  # noqa: E402
from quillmark_bot.fast_decode import GraphDecoder  # noqa: E402
from quillmark_bot.generation import generate_answer, prefill  # noqa: E402
from quillmark_bot.hybrid.engine import RULES  # noqa: E402
from quillmark_bot.model import load_model  # noqa: E402

QUESTION = "What is the overdraft fee and how can I avoid it?"
TODAY = date(2026, 11, 5)
KERNELS = ("fla", "causal_conv1d", "triton")
# Model part -> class name in transformers' Qwen3.5 code (the vision parts have other names and never run)
PARTS = {
    "linear-attention layers": "Qwen3_5GatedDeltaNet",
    "full-attention layers": "Qwen3_5Attention",
    "MLPs": "Qwen3_5MLP",
}
OUTPUT_LAYER = "output layer (lm_head)"
# Pieces inside the full-attention layers
ATTENTION_CALC = "  attention calculation"
CACHE_UPDATE = "  cache update"
PROJECTIONS = "  weight projections"


class Marks:
    """Timing events recorded into a CUDA graph (external=True makes each event a node of the graph)."""

    def __init__(self) -> None:
        self.on = False
        self.events: list[tuple[str, str, torch.cuda.Event]] = []

    def mark(self, name: str, kind: str) -> None:
        if self.on:
            event = torch.cuda.Event(enable_timing=True, external=True)
            event.record()
            self.events.append((name, kind, event))

    def wrap(self, name: str, fn: Callable) -> Callable:
        def wrapper(*args, **kwargs):
            self.mark(name, "start")
            result = fn(*args, **kwargs)
            self.mark(name, "end")
            return result
        return wrapper

    def hook(self, module, name: str) -> None:
        module.register_forward_pre_hook(lambda _m, _a: self.mark(name, "start"))
        module.register_forward_hook(lambda _m, _a, _o: self.mark(name, "end"))

    def totals_ms(self) -> tuple[dict[str, float], dict[str, int]]:
        """Summed time and call count per name, from the last replay."""
        totals: dict[str, float] = defaultdict(float)
        counts: dict[str, int] = defaultdict(int)
        started: dict[str, list] = defaultdict(list)
        for name, kind, event in self.events:
            if kind == "start":
                started[name].append(event)
            else:
                totals[name] += started[name].pop().elapsed_time(event)
                counts[name] += 1
        return totals, counts


def prepare(bot: CAGChatbot, question: str) -> tuple[torch.Tensor, Any]:
    """The same steps as CAGChatbot.ask before generation: render, tokenize, copy the cache, read the rest."""
    assert bot.prefix_ids is not None
    user_turn = f"Today's date: {TODAY.isoformat()}\n\n{question}"
    messages = [{"role": "system", "content": bot.knowledge}, {"role": "user", "content": user_turn}]
    input_ids = bot._tokenize(bot._render(messages))
    cached = bot.prefix_ids.shape[1]
    cache = prefill(bot.model, input_ids[:, cached:-1], copy.deepcopy(bot.prefix_cache))
    torch.cuda.synchronize()
    return input_ids, cache


def gpu_ms(fn: Callable, repeat: int = 20) -> float:
    """GPU time per call, measured with CUDA events after one warm-up call."""
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    fn()
    torch.cuda.synchronize()
    start.record()
    for _ in range(repeat):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / repeat


def memory_gb_per_s() -> float:
    """Copy 1 GiB on the GPU (1 GiB read + 1 GiB written)."""
    a = torch.empty(512 * 1024 * 1024, dtype=torch.bfloat16, device="cuda")
    b = torch.empty_like(a)
    ms = gpu_ms(lambda: b.copy_(a))
    return 2 * 2**30 / 1e9 / (ms / 1000)


def normal_speed(bot: CAGChatbot) -> float:
    """Tokens per second while writing, through the chatbot's own generation loop (first run is warm-up)."""
    assert bot.prefix_ids is not None
    speeds = []
    for n in range(3):
        input_ids, cache = prepare(bot, QUESTION)
        answer = generate_answer(bot.model, bot.tokenizer, input_ids, cache, bot.prefix_ids.shape[1], 60)
        speed = (answer.output_tokens - 1) / (answer.seconds_total - answer.seconds_to_first_token)
        print(f"{'warm-up' if n == 0 else 'timed  '}  {speed:5.2f} tok/s  {answer.output_tokens} tokens")
        if n:
            speeds.append(speed)
    return statistics.median(speeds)


def graph_speed(bot: CAGChatbot) -> float:
    """Tokens per second with the CUDA-graph decoder (fast_decode.py), as the chatbot runs by default."""
    assert bot.prefix_ids is not None
    eos = bot.model.generation_config.eos_token_id
    decoder = GraphDecoder(bot.model, bot.prefix_ids, max_cache_len=bot.prefix_ids.shape[1] + 3072 + 512,
                           end_token_ids=set(eos if isinstance(eos, list) else [eos]))
    user_turn = f"Today's date: {TODAY.isoformat()}\n\n{QUESTION}"
    input_ids = bot._tokenize(bot._render([{"role": "system", "content": bot.knowledge},
                                           {"role": "user", "content": user_turn}]))
    speeds = []
    for n in range(3):
        answer = decoder.generate(bot.tokenizer, input_ids, 60)
        speed = (answer.output_tokens - 1) / (answer.seconds_total - answer.seconds_to_first_token)
        print(f"graph {'warm-up' if n == 0 else 'timed  '}  {speed:5.2f} tok/s  {answer.output_tokens} tokens")
        if n:
            speeds.append(speed)
    del decoder
    torch.cuda.empty_cache()
    return statistics.median(speeds)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--label", required=True, help="name for this run, e.g. baseline")
    args = parser.parse_args()

    kernels_available = {name: importlib.util.find_spec(name) is not None for name in KERNELS}
    print("kernels available:", kernels_available)
    bandwidth = memory_gb_per_s()
    torch.cuda.empty_cache()  # give the 2 GiB test buffers back before the model loads
    print(f"GPU memory speed: {bandwidth:.0f} GB/s")

    model, processor = load_model()
    bot = CAGChatbot(model, processor, build_knowledge(RULES))
    bot.build_cache()
    assert bot.prefix_ids is not None
    attention = model.config.get_text_config()._attn_implementation
    print(f"cached prompt: {bot.prefix_ids.shape[1]:,} tokens; attention implementation: {attention}")

    tokens_per_second = normal_speed(bot)
    graph_tokens_per_second = graph_speed(bot)

    # One decode step: the last prompt token, with the cache holding everything before it.
    # generate() leaves rope_deltas (image positions) set; then each step builds positions on the CPU and
    # copies them over, which a CUDA graph can't record. Text-only positions don't need it.
    for module in model.modules():
        if getattr(module, "rope_deltas", None) is not None:
            module.rope_deltas = None
    input_ids, cache = prepare(bot, QUESTION)
    token = input_ids[:, -1:].clone()
    position = torch.tensor([input_ids.shape[1] - 1], device=token.device)

    def step():
        with torch.inference_mode():
            return model(input_ids=token, past_key_values=cache, use_cache=True, logits_to_keep=1,
                         cache_position=position)

    for _ in range(3):
        step()
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(20):
        step()
    torch.cuda.synchronize()
    eager_ms = (time.perf_counter() - start) * 1000 / 20

    # Label the parts, then record one step as a CUDA graph with timing events inside
    marks = Marks()
    for module in model.modules():
        for name, class_name in PARTS.items():
            if type(module).__name__ == class_name:
                marks.hook(module, name)
                if class_name == "Qwen3_5Attention":
                    for proj in ("q_proj", "k_proj", "v_proj", "o_proj"):
                        marks.hook(getattr(module, proj), PROJECTIONS)
    marks.hook(model.lm_head, OUTPUT_LAYER)
    qwen.eager_attention_forward = marks.wrap(ATTENTION_CALC, qwen.eager_attention_forward)
    if attention in ALL_ATTENTION_FUNCTIONS:
        ALL_ATTENTION_FUNCTIONS[attention] = marks.wrap(ATTENTION_CALC, ALL_ATTENTION_FUNCTIONS[attention])
    cache.update = marks.wrap(CACHE_UPDATE, cache.update)

    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for _ in range(3):
            step()
    torch.cuda.current_stream().wait_stream(side)
    graph = torch.cuda.CUDAGraph()
    marks.on = True
    with torch.cuda.graph(graph):
        step()
    marks.on = False
    graph_ms = gpu_ms(graph.replay, repeat=30)
    graph.replay()
    torch.cuda.synchronize()
    totals, counts = marks.totals_ms()

    normal_ms = 1000 / tokens_per_second
    order = ["linear-attention layers", "full-attention layers", ATTENTION_CALC, CACHE_UPDATE, PROJECTIONS,
             "MLPs", OUTPUT_LAYER]
    parts = {name: {"ms": round(totals[name], 2), "calls": counts[name]} for name in order if name in totals}
    top_level = sum(totals[name] for name in [*PARTS, OUTPUT_LAYER] if name in totals)
    summary = {
        "label": args.label,
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "kernels_available": kernels_available,
        "attention_implementation": attention,
        "memory_gb_per_s": round(bandwidth),
        "cached_prompt_tokens": bot.prefix_ids.shape[1],
        "normal_tokens_per_second": round(tokens_per_second, 2),
        "normal_ms_per_token": round(normal_ms, 1),
        "graph_decoder_tokens_per_second": round(graph_tokens_per_second, 2),
        "forward_only_ms_per_step": round(eager_ms, 1),
        "gpu_work_ms_per_step": round(graph_ms, 1),
        "cpu_overhead_ms_per_token": round(normal_ms - graph_ms, 1),
        "gpu_ms_by_part": {name.strip(): v for name, v in parts.items()},
        "gpu_ms_other": round(graph_ms - top_level, 2),
    }
    results_dir = EVAL_DIR / "results"
    results_dir.mkdir(exist_ok=True)
    out = results_dir / f"profile-{args.label}.json"
    out.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"\nPlain generate():        {normal_ms:5.1f} ms per token ({tokens_per_second:.1f} tok/s)")
    print(f"Graph decoder:           {1000 / graph_tokens_per_second:5.1f} ms per token "
          f"({graph_tokens_per_second:.1f} tok/s)  <- what the chatbot uses")
    print(f"Model forward only:      {eager_ms:5.1f} ms per step")
    print(f"GPU work (graph replay): {graph_ms:5.1f} ms per step  -> CPU overhead ~{normal_ms - graph_ms:.1f} ms\n")
    print("GPU time per token, by part:")
    for name, v in parts.items():
        each = f"x{v['calls']} = {v['ms'] / v['calls']:.3f} ms each" if v["calls"] else ""
        print(f"  {name:<26} {v['ms']:6.2f} ms  ({v['ms'] / graph_ms:4.0%})  {each}")
    print(f"  {'everything else':<26} {graph_ms - top_level:6.2f} ms")
    print(f"\nsaved {out}")


if __name__ == "__main__":
    main()
