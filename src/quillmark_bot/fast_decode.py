"""Write answers with each token's model step replayed as a CUDA graph.

Generating one token used to cost ~50 ms of CPU time: Python walking 32 layers and starting thousands
of small GPU jobs one by one, while the GPU itself needed ~25 ms (eval/profile_tokens.py). A CUDA graph
records one step's GPU jobs once; replaying it starts them all with a single call, so the CPU cost per
token nearly disappears.

A graph replays fixed memory addresses, so everything a step reads or writes must stay in place:
  - a StaticCache (fixed-size, updated in place) instead of the growing DynamicCache;
  - the input token and its position in small buffers that the graph itself advances:
    step = model(token at position) -> most likely next token -> written back into `token`, position + 1.
The fixed prefix (the cached knowledge) is read once into the cache and saved as a snapshot; each
question restores the snapshot (in place), reads its own new tokens normally, then replays the graph
once per token. Greedy, like generate() with this model's settings (only the end token is configured).
"""
import time
from typing import Any

import torch
from transformers import StaticCache

from quillmark_bot.answer import Answer
from quillmark_bot.generation import TimedStreamer, prefill


def clear_rope_deltas(model) -> None:
    """generate() leaves rope_deltas (image positions) set; then each step builds positions on the CPU,
    which a graph can't record. Text-only generation doesn't need it."""
    for module in model.modules():
        if getattr(module, "rope_deltas", None) is not None:
            module.rope_deltas = None


class GraphDecoder:
    """Greedy decoding from a fixed prefix, one CUDA graph replay per token."""

    @torch.inference_mode()
    def __init__(self, model, prefix_ids: torch.Tensor, max_cache_len: int, end_token_ids: set[int]):
        self.model = model
        self.prefix_len = prefix_ids.shape[1]
        self.max_cache_len = max_cache_len
        self.end_token_ids = end_token_ids
        clear_rope_deltas(model)
        self.cache = StaticCache(config=model.config, max_cache_len=max_cache_len)
        prefill(model, prefix_ids, self.cache)
        self.snapshot = self._save()

        device = prefix_ids.device
        self.token = torch.zeros((1, 1), dtype=torch.long, device=device)
        self.position = torch.zeros(1, dtype=torch.long, device=device)
        self.graph = self._capture(prefix_ids[:, -1:])
        self._restore()  # the warm-up and capture steps moved the cache on

    def _step(self) -> None:
        """One token: the graph records exactly this."""
        out = self.model(input_ids=self.token, past_key_values=self.cache, use_cache=True, logits_to_keep=1,
                         cache_position=self.position)
        self.token.copy_(out.logits[:, -1:].argmax(dim=-1))
        self.position.add_(1)

    def _capture(self, some_token: torch.Tensor) -> torch.cuda.CUDAGraph:
        self.token.copy_(some_token)
        self.position.fill_(self.prefix_len)
        side = torch.cuda.Stream()  # warm-up off the main stream, as CUDA graph capture requires
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(3):
                self._step()
        torch.cuda.current_stream().wait_stream(side)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            self._step()
        torch.cuda.synchronize()
        return graph

    def _layers(self) -> list[Any]:
        """The cache's layers; a layer holds keys/values, conv/recurrent states or both (checked per layer)."""
        return list(self.cache.layers)

    def _save(self) -> list[dict]:
        """Copies of everything the prefix left in the cache: keys/values of the full-attention layers (only
        the prefix positions) and the conv/recurrent states of the linear-attention layers."""
        snapshot = []
        for layer in self._layers():
            saved: dict = {}
            if getattr(layer, "is_initialized", False) and hasattr(layer, "keys"):
                saved["keys"] = layer.keys[:, :, :self.prefix_len].clone()
                saved["values"] = layer.values[:, :, :self.prefix_len].clone()
            for kind in ("conv_states", "recurrent_states"):
                states = getattr(layer, kind, {})
                saved[kind] = {i: s.clone() for i, s in states.items() if s is not None}
            snapshot.append(saved)
        return snapshot

    def _restore(self) -> None:
        """Put the cache back to just after the prefix, in place (the graph holds these addresses)."""
        for layer, saved in zip(self._layers(), self.snapshot):
            if "keys" in saved:
                layer.keys[:, :, :self.prefix_len].copy_(saved["keys"])
                layer.values[:, :, :self.prefix_len].copy_(saved["values"])
                layer.cumulative_length.fill_(self.prefix_len)
                # Positions after the prefix keep stale values; the causal mask hides everything past the
                # current position, and each new token overwrites its slot before it is read
            for kind in ("conv_states", "recurrent_states"):
                states = getattr(layer, kind, {})
                for i, state in saved[kind].items():
                    states[i].copy_(state)

    def fits(self, prompt_tokens: int) -> bool:
        """Room for the prompt plus at least a short answer."""
        return prompt_tokens + 64 <= self.max_cache_len

    @torch.inference_mode()
    def generate(self, tokenizer, input_ids: torch.Tensor, max_new_tokens: int, on_text=None,
                 start: float | None = None, should_stop=None) -> Answer:
        """Like generation.generate_answer, for a prompt that starts with this decoder's prefix."""
        start = start or time.perf_counter()
        prompt_tokens = input_ids.shape[1]
        max_new_tokens = min(max_new_tokens, self.max_cache_len - prompt_tokens)
        streamer = TimedStreamer(tokenizer, on_text)
        streamer.put(input_ids.cpu())  # the prompt: skipped, as in generate()

        self._restore()
        clear_rope_deltas(self.model)  # the router's or another path's generate() may have set it again
        prefill(self.model, input_ids[:, self.prefix_len:-1], self.cache)
        self.token.copy_(input_ids[:, -1:])
        self.position.fill_(prompt_tokens - 1)

        new_tokens: list[int] = []
        for _ in range(max_new_tokens):
            self.graph.replay()
            token = int(self.token.item())  # waits for the step; needed to stream the word and spot the end
            new_tokens.append(token)
            streamer.put(torch.tensor([token]))
            if token in self.end_token_ids:
                break
            if should_stop and should_stop():
                break
        streamer.end()
        total = time.perf_counter() - start

        text = tokenizer.decode(new_tokens, skip_special_tokens=True)
        text = text.split("</think>")[-1].strip()  # drop reasoning if thinking is enabled
        return Answer(
            text=text,
            prompt_tokens=prompt_tokens,
            cached_tokens=self.prefix_len,
            output_tokens=len(new_tokens),
            seconds_to_first_token=(streamer.first_token_at or time.perf_counter()) - start,
            seconds_total=total,
            stopped=bool(should_stop and should_stop()),  # as generation.generate_answer reports it
        )
