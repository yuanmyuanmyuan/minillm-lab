from __future__ import annotations

import time
from typing import Any

import torch
import torch.nn.functional as F

from minillm.model.attention import KVCache
from minillm.model.transformer import MiniLLM
from minillm.tokenizer import ByteTokenizer


def _sample_next_token(
    logits: torch.Tensor,
    temperature: float = 0.8,
    top_k: int = 40,
    top_p: float = 0.9,
) -> torch.Tensor:
    if temperature <= 0.0:
        return torch.argmax(logits, dim=-1, keepdim=True)

    logits = logits / temperature
    if top_k > 0 and top_k < logits.size(-1):
        v, _ = torch.topk(logits, top_k)
        logits = logits.masked_fill(logits < v[:, [-1]], float("-inf"))

    if 0.0 < top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(logits, descending=True)
        probs = F.softmax(sorted_logits, dim=-1)
        cum_probs = torch.cumsum(probs, dim=-1)
        remove_mask = cum_probs > top_p
        remove_mask[:, 1:] = remove_mask[:, :-1].clone()
        remove_mask[:, 0] = False
        sorted_logits = sorted_logits.masked_fill(remove_mask, float("-inf"))
        logits = torch.zeros_like(logits).scatter(1, sorted_indices, sorted_logits)

    probs = F.softmax(logits, dim=-1)
    return torch.multinomial(probs, num_samples=1)


@torch.no_grad()
def generate(
    model: MiniLLM,
    tokenizer: ByteTokenizer,
    prompt: str,
    max_new_tokens: int = 64,
    temperature: float = 0.8,
    top_k: int = 40,
    top_p: float = 0.9,
    use_kv_cache: bool = True,
) -> tuple[str, dict[str, Any]]:
    model.eval()
    device = next(model.parameters()).device
    prompt_ids = tokenizer.encode(prompt, add_bos=True)
    input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)

    t_start = time.perf_counter()
    generated: list[int] = []

    if use_kv_cache:
        cache = KVCache(model.cfg.n_layers)
        logits, _ = model(input_ids, kv_cache=cache, start_pos=0)
        ttft_ms = (time.perf_counter() - t_start) * 1000.0
        next_tok = _sample_next_token(logits[:, -1, :], temperature, top_k, top_p)
        generated.append(int(next_tok.item()))

        t_dec_start = time.perf_counter()
        cur_pos = input_ids.shape[1]
        for _ in range(max_new_tokens - 1):
            if cur_pos >= model.cfg.max_seq_len:
                break
            logits, _ = model(next_tok, kv_cache=cache, start_pos=cur_pos)
            next_tok = _sample_next_token(logits[:, -1, :], temperature, top_k, top_p)
            tok_id = int(next_tok.item())
            generated.append(tok_id)
            cur_pos += 1
            if tok_id == tokenizer.EOS_ID:
                break
        dec_elapsed = max(1e-6, time.perf_counter() - t_dec_start)
    else:
        seq = input_ids
        logits, _ = model(seq)
        ttft_ms = (time.perf_counter() - t_start) * 1000.0
        next_tok = _sample_next_token(logits[:, -1, :], temperature, top_k, top_p)
        generated.append(int(next_tok.item()))
        seq = torch.cat([seq, next_tok], dim=1)

        t_dec_start = time.perf_counter()
        for _ in range(max_new_tokens - 1):
            if seq.shape[1] >= model.cfg.max_seq_len:
                break
            logits, _ = model(seq)
            next_tok = _sample_next_token(logits[:, -1, :], temperature, top_k, top_p)
            tok_id = int(next_tok.item())
            generated.append(tok_id)
            seq = torch.cat([seq, next_tok], dim=1)
            if tok_id == tokenizer.EOS_ID:
                break
        dec_elapsed = max(1e-6, time.perf_counter() - t_dec_start)

    decode_tokens = max(1, len(generated) - 1)
    stats = {
        "use_kv_cache": use_kv_cache,
        "prompt_tokens": len(prompt_ids),
        "generated_tokens": len(generated),
        "ttft_ms": round(ttft_ms, 2),
        "decode_tok_per_s": round(decode_tokens / dec_elapsed, 1),
    }
    return tokenizer.decode(generated, skip_special=True), stats
