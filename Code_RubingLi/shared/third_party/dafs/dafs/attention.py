"""Attention extraction and fixed option aggregation.

The Qwen path reconstructs only selected query rows with causal normalization.
It never materializes the full sequence-by-sequence attention matrix.
"""
from __future__ import annotations

import importlib
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import torch

@dataclass
class CapturedAttentionInput:
    module: torch.nn.Module
    layer_idx: int
    hidden_states: torch.Tensor
    position_embeddings: Tuple[torch.Tensor, torch.Tensor]

def select_frames_weighted_sum(
    option_attention: Dict[str, torch.Tensor],
    k: int,
    weights: Optional[Dict[str, float]] = None,
) -> torch.Tensor:
    n_frames = list(option_attention.values())[0].numel()
    device = list(option_attention.values())[0].device
    if weights is None:
        weights = {opt: 1.0 / len(option_attention) for opt in option_attention}
    combined_scores = torch.zeros(n_frames, device=device)
    for opt, attn in option_attention.items():
        combined_scores += weights.get(opt, 1.0) * attn
    return torch.topk(combined_scores, min(k, n_frames)).indices


def token_char_ranges(tokenizer, input_ids: torch.Tensor) -> Tuple[str, List[Tuple[int, int]]]:
    token_texts = [tokenizer.decode([int(tid)], skip_special_tokens=False) for tid in input_ids]
    full_text = ""
    ranges = []
    for token_text in token_texts:
        start = len(full_text)
        full_text += token_text
        ranges.append((start, len(full_text)))
    return full_text, ranges


def find_option_token_indices(tokenizer, input_ids: torch.Tensor, options: Sequence[str]) -> Dict[str, List[int]]:
    full_text, ranges = token_char_ranges(tokenizer, input_ids)
    option_anchor = max(full_text.rfind("Options:"), full_text.rfind("Options："))
    search_from = option_anchor if option_anchor >= 0 else 0
    option_token_indices: Dict[str, List[int]] = {}
    for idx, option in enumerate(options):
        letter = option[0]
        start_char = full_text.find(option, search_from)
        if start_char < 0:
            start_char = full_text.find(f"{letter}.", search_from)
        if start_char < 0:
            start_char = full_text.find(f"{letter})", search_from)
        if start_char < 0:
            raise ValueError(f"failed to locate option {letter!r} in prompt text")

        if idx + 1 < len(options):
            end_char = full_text.find(options[idx + 1], start_char + 1)
            if end_char < 0:
                next_letter = options[idx + 1][0]
                end_char = full_text.find(f"{next_letter}.", start_char + 1)
            if end_char < 0:
                next_letter = options[idx + 1][0]
                end_char = full_text.find(f"{next_letter})", start_char + 1)
            if end_char < 0:
                end_char = len(full_text)
        else:
            end_char = len(full_text)

        content_start = start_char
        for prefix in (f"{letter}. ", f"{letter}.", f"{letter}) ", f"{letter})"):
            if full_text.startswith(prefix, start_char):
                content_start = start_char + len(prefix)
                break
        option_token_indices[letter] = [
            pos for pos, (lo, hi) in enumerate(ranges) if hi > content_start and lo < end_char
        ]
        if not option_token_indices[letter]:
            raise ValueError(f"option {letter!r} resolved to no token indices")
    return option_token_indices


class CaptureComplete(Exception):
    """Internal sentinel raised to stop forward once all requested layers are captured."""


def register_attention_captures(
    model,
    layer_indices: Sequence[int],
    stop_after_capture: bool = False,
):
    layers = model.model.language_model.layers
    capture: Dict[int, CapturedAttentionInput] = {}
    target_layers = {int(idx) for idx in layer_indices}
    handles = []

    def make_hook(layer_idx: int):
        def pre_hook(module, args, kwargs):
            hidden_states = kwargs.get("hidden_states", args[0] if args else None)
            position_embeddings = kwargs.get("position_embeddings")
            if position_embeddings is None and len(args) > 1:
                position_embeddings = args[1]
            if hidden_states is None or position_embeddings is None:
                raise RuntimeError(f"failed to capture attention inputs for layer {layer_idx}")
            capture[layer_idx] = CapturedAttentionInput(
                module=module,
                layer_idx=layer_idx,
                hidden_states=hidden_states.detach(),
                position_embeddings=(
                    position_embeddings[0].detach(),
                    position_embeddings[1].detach(),
                ),
            )
            if stop_after_capture and len(capture) >= len(target_layers):
                raise CaptureComplete()

        return pre_hook

    for layer_idx in layer_indices:
        handles.append(
            layers[layer_idx].self_attn.register_forward_pre_hook(make_hook(int(layer_idx)), with_kwargs=True)
        )
    return capture, handles


def remove_hooks(handles: Iterable[Any]) -> None:
    for handle in handles:
        handle.remove()


def _rotary_func(module: torch.nn.Module):
    module_name = module.__class__.__module__
    candidates = [
        module_name,
        "transformers.models.qwen3_vl.modeling_qwen3_vl",
        "transformers.models.qwen3_5.modeling_qwen3_5",
        "transformers.models.qwen2.modeling_qwen2",
    ]
    for name in candidates:
        try:
            mod = importlib.import_module(name)
        except Exception:
            continue
        if hasattr(mod, "apply_rotary_pos_emb"):
            return getattr(mod, "apply_rotary_pos_emb")
    raise RuntimeError(f"cannot find apply_rotary_pos_emb for {module_name}")


def _repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    if n_rep == 1:
        return hidden_states
    batch, num_key_value_heads, slen, head_dim = hidden_states.shape
    hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_key_value_heads, n_rep, slen, head_dim)
    return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)


def build_qk(
    captured: CapturedAttentionInput,
    query_indices: Optional[Sequence[int]] = None,
    repeat_kv: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, float]:
    module = captured.module
    hidden = captured.hidden_states
    module_name = module.__class__.__module__
    q_idx = None
    if query_indices is not None:
        q_idx = torch.as_tensor(list(query_indices), dtype=torch.long, device=hidden.device)
        q_hidden = hidden.index_select(1, q_idx)
    else:
        q_hidden = hidden
    q_input_shape = q_hidden.shape[:-1]
    k_input_shape = hidden.shape[:-1]
    q_projected = module.q_proj(q_hidden)
    q_out_heads = q_projected.shape[-1] // module.head_dim
    has_qwen35_gate = "qwen3_5" in module_name and q_out_heads % 2 == 0
    num_query_heads = q_out_heads // 2 if has_qwen35_gate else q_out_heads
    query_hidden_shape = (*q_input_shape, num_query_heads, module.head_dim)

    if has_qwen35_gate:
        query_states, _gate = torch.chunk(
            q_projected.view(*q_input_shape, -1, module.head_dim * 2), 2, dim=-1
        )
        query_states = query_states.reshape(query_hidden_shape)
    else:
        query_states = q_projected.view(query_hidden_shape)

    k_projected = module.k_proj(hidden)
    num_key_value_heads = k_projected.shape[-1] // module.head_dim
    key_hidden_shape = (*k_input_shape, num_key_value_heads, module.head_dim)
    key_states = k_projected.view(key_hidden_shape)
    if hasattr(module, "q_norm"):
        query_states = module.q_norm(query_states)
    if hasattr(module, "k_norm"):
        key_states = module.k_norm(key_states)

    query_states = query_states.transpose(1, 2)
    key_states = key_states.transpose(1, 2)
    cos, sin = captured.position_embeddings
    source_module = importlib.import_module(module.__class__.__module__)
    rope_parameters = getattr(getattr(module, "config", None), "rope_parameters", {}) or {}
    use_mrope = hasattr(source_module, "apply_multimodal_rotary_pos_emb") and "mrope_section" in rope_parameters
    if q_idx is None:
        if use_mrope:
            query_states, key_states = source_module.apply_multimodal_rotary_pos_emb(
                query_states,
                key_states,
                cos,
                sin,
                rope_parameters["mrope_section"],
            )
        else:
            apply_rotary_pos_emb = _rotary_func(module)
            query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)
    else:
        q_cos = cos.index_select(-2, q_idx)
        q_sin = sin.index_select(-2, q_idx)
        if use_mrope:
            rope_fn = source_module.apply_multimodal_rotary_pos_emb
            mrope_section = rope_parameters["mrope_section"]
            if q_idx.numel() > 0:
                query_states, _ = rope_fn(query_states, query_states[:, :0], q_cos, q_sin, mrope_section)
            _, key_states = rope_fn(key_states[:, :0], key_states, cos, sin, mrope_section)
        else:
            apply_rotary_pos_emb = _rotary_func(module)
            if q_idx.numel() > 0:
                query_states, _ = apply_rotary_pos_emb(query_states, query_states[:, :0], q_cos, q_sin)
            _, key_states = apply_rotary_pos_emb(key_states[:, :0], key_states, cos, sin)

    if repeat_kv:
        num_groups = int(getattr(module, "num_key_value_groups", 1))
        key_states = _repeat_kv(key_states, num_groups)
    return query_states.float(), key_states.float(), float(module.scaling)


def visual_token_blocks(input_ids: torch.Tensor, visual_token_id: int, num_units: int) -> List[torch.Tensor]:
    positions = torch.nonzero(input_ids == visual_token_id, as_tuple=False).flatten()
    if positions.numel() == 0:
        raise RuntimeError(f"no visual tokens found for token id {visual_token_id}")
    if num_units <= 0:
        return [positions]

    per_unit = positions.numel() // num_units
    if per_unit <= 0:
        raise RuntimeError(f"not enough visual tokens ({positions.numel()}) for units ({num_units})")
    blocks = []
    for unit_idx in range(num_units):
        start = unit_idx * per_unit
        end = (unit_idx + 1) * per_unit if unit_idx + 1 < num_units else positions.numel()
        blocks.append(positions[start:end])
    return blocks


def compute_layer_option_attention(
    captured: CapturedAttentionInput,
    input_ids: torch.Tensor,
    option_token_indices: Dict[str, List[int]],
    visual_blocks: Sequence[torch.Tensor],
    attention_mask: Optional[torch.Tensor] = None,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, Any]]:
    unique_queries = sorted({int(idx) for indices in option_token_indices.values() for idx in indices})
    query_pos_to_row = {pos: row for row, pos in enumerate(unique_queries)}
    q, k, scaling = build_qk(captured, query_indices=unique_queries, repeat_kv=False)
    if q.shape[0] != 1:
        raise ValueError(f"only batch_size=1 is supported, got {q.shape[0]}")

    device = q.device
    num_q_heads = q.shape[1]
    num_kv_heads = k.shape[1]
    num_groups = num_q_heads // num_kv_heads
    head_dim = q.shape[-1]
    input_ids = input_ids.to(device)
    visual_positions = torch.cat([block.to(device) for block in visual_blocks])
    frame_lookup = torch.full((input_ids.numel(),), -1, dtype=torch.long, device=device)
    frame_lookup[visual_positions] = torch.cat(
        [torch.full((len(block),), idx, dtype=torch.long, device=device) for idx, block in enumerate(visual_blocks)]
    )
    visual_lookup = torch.zeros((input_ids.numel(),), dtype=torch.bool, device=device)
    visual_lookup[visual_positions] = True
    all_positions = torch.arange(input_ids.numel(), device=device)
    valid_mask = torch.ones_like(all_positions, dtype=torch.bool)
    all_valid = True
    if attention_mask is not None:
        valid_mask = attention_mask.to(device).bool()
        all_valid = bool(valid_mask.all().item())

    option_attention: Dict[str, torch.Tensor] = {}
    for letter, query_indices in option_token_indices.items():
        rows = []
        for query_idx in query_indices:
            query_idx = int(query_idx)
            row_idx = query_pos_to_row[query_idx]
            prefix_end = query_idx + 1
            if all_valid or bool(valid_mask[:prefix_end].all().item()):
                allowed_positions = all_positions[:prefix_end]
                key_states = k[0, :, :prefix_end, :]
            else:
                allowed = (all_positions <= query_idx) & valid_mask
                allowed_positions = all_positions[allowed]
                key_states = k[0, :, allowed, :]
            q_row = q[0, :, row_idx, :].view(num_kv_heads, num_groups, head_dim)
            scores = torch.matmul(q_row, key_states.transpose(-2, -1)).reshape(num_q_heads, -1) * scaling
            probs = torch.softmax(scores, dim=-1)
            visual_mask = visual_lookup[allowed_positions]
            if not visual_mask.any():
                continue
            visual_probs = probs[:, visual_mask].max(dim=0).values
            frame_ids = frame_lookup[allowed_positions[visual_mask]]
            frame_scores = torch.zeros(len(visual_blocks), device=device)
            frame_scores.scatter_add_(0, frame_ids, visual_probs)
            rows.append(frame_scores)
        if rows:
            stacked = torch.stack(rows, dim=0)
            option_attention[letter] = stacked.max(dim=0).values
        else:
            option_attention[letter] = torch.zeros(len(visual_blocks), device=device)

    diagnostic = {
        "layer_idx": captured.layer_idx,
        "q_shape": list(q.shape),
        "k_shape": list(k.shape),
        "num_visual_tokens": int(visual_positions.numel()),
        "num_frame_units": len(visual_blocks),
        "visual_tokens_per_unit": [int(len(block)) for block in visual_blocks],
        "option_token_counts": {key: len(value) for key, value in option_token_indices.items()},
        "query_token_aggregation": "max",
        "method": "captured_qk_causal_softmax_option_to_visual_tokens",
    }
    return option_attention, diagnostic


def combine_option_attention(option_attention: Dict[str, torch.Tensor]) -> torch.Tensor:
    return sum(option_attention.values()) / max(1, len(option_attention))
