"""Qwen temporal-pair pooling and processor size helpers."""
from __future__ import annotations

import math
import inspect
from typing import Any, Dict, List, Sequence, Tuple

import torch
import torch.nn.functional as F

def build_prompt(question: str, options: Sequence[str]) -> str:
    return question.strip() + "\nOptions:\n" + "\n".join(options)


def build_qwen_prompt(processor, question: str, options: Sequence[str]) -> str:
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "video"},
                {"type": "text", "text": build_prompt(question, options)},
            ],
        }
    ]
    return processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)


def contiguous_blocks(mask: torch.Tensor) -> List[torch.Tensor]:
    positions = mask.nonzero(as_tuple=False).flatten()
    if positions.numel() == 0:
        return []
    splits = (positions[1:] != positions[:-1] + 1).nonzero(as_tuple=False).flatten() + 1
    return list(torch.tensor_split(positions, splits.cpu().tolist()))


def choose_output_grid(num_tokens: int, source_h: int, source_w: int) -> Tuple[int, int]:
    if num_tokens <= 0:
        raise ValueError(f"num_tokens must be positive, got {num_tokens}")
    target_ratio = float(source_h) / float(source_w)
    best = None
    for h in range(1, int(math.sqrt(num_tokens)) + 1):
        if num_tokens % h != 0:
            continue
        w = num_tokens // h
        score = abs((float(h) / float(w)) - target_ratio)
        candidate = (score, abs(h - source_h) + abs(w - source_w), h, w)
        if best is None or candidate < best:
            best = candidate
    if best is None:
        return 1, num_tokens
    return int(best[2]), int(best[3])


def pool_temporal_units(
    video_embeds: torch.Tensor,
    video_grid_thw: torch.Tensor,
    spatial_merge_size: int,
    tokens_per_pair: int,
) -> Tuple[torch.Tensor, Tuple[int, int]]:
    grid_t, grid_h, grid_w = [int(x) for x in video_grid_thw[0].tolist()]
    llm_h = grid_h // spatial_merge_size
    llm_w = grid_w // spatial_merge_size
    expected = grid_t * llm_h * llm_w
    if video_embeds.shape[0] != expected:
        raise ValueError(f"video embeds length mismatch: got {video_embeds.shape[0]}, expected {expected}")

    out_h, out_w = choose_output_grid(tokens_per_pair, llm_h, llm_w)
    hidden = video_embeds.shape[-1]
    units = video_embeds.view(grid_t, llm_h, llm_w, hidden).permute(0, 3, 1, 2).contiguous()
    pooled = F.adaptive_avg_pool2d(units.float(), (out_h, out_w)).to(dtype=video_embeds.dtype)
    pooled = pooled.permute(0, 2, 3, 1).reshape(grid_t * tokens_per_pair, hidden)
    return pooled, (out_h, out_w)


DEFAULT_VISION_CHUNK_UNITS = 32


def encode_and_pool_video_chunked(
    model,
    pixel_values_videos: torch.Tensor,
    video_grid_thw: torch.Tensor,
    tokens_per_pair: int,
    device: torch.device,
    chunk_units: int = DEFAULT_VISION_CHUNK_UNITS,
) -> Tuple[torch.Tensor, Tuple[int, int]]:
    """Encode and spatially pool video temporal units in chunks to bound ViT peak VRAM.

    Qwen vision encoders process each temporal unit independently, so chunking along
    ``grid_t`` preserves embeddings exactly while avoiding full-video ViT activations.
    """
    grid_t, grid_h, grid_w = [int(x) for x in video_grid_thw[0].tolist()]
    spatial_merge_size = model.model.visual.spatial_merge_size
    patches_per_unit = grid_h * grid_w
    if (
        chunk_units <= 0
        or grid_t <= chunk_units
        or pixel_values_videos.shape[0] != grid_t * patches_per_unit
    ):
        video_outputs = model.model.get_video_features(
            pixel_values_videos.to(device=device, non_blocking=True),
            video_grid_thw.to(device=device),
            return_dict=True,
        )
        video_embeds = extract_video_embeds(video_outputs, device, model.dtype)
        return pool_temporal_units(video_embeds, video_grid_thw, spatial_merge_size, tokens_per_pair)

    pooled_chunks: List[torch.Tensor] = []
    pooled_hw: Tuple[int, int] | None = None
    grid_dtype = video_grid_thw.dtype
    for start in range(0, grid_t, chunk_units):
        end = min(start + chunk_units, grid_t)
        chunk_grid = torch.tensor([[end - start, grid_h, grid_w]], device=device, dtype=grid_dtype)
        chunk_pixels = pixel_values_videos[
            start * patches_per_unit : end * patches_per_unit
        ].to(device=device, non_blocking=True)
        chunk_outputs = model.model.get_video_features(
            chunk_pixels,
            chunk_grid,
            return_dict=True,
        )
        chunk_embeds = extract_video_embeds(chunk_outputs, device, model.dtype)
        chunk_pooled, pooled_hw = pool_temporal_units(
            chunk_embeds,
            chunk_grid,
            spatial_merge_size,
            tokens_per_pair,
        )
        pooled_chunks.append(chunk_pooled)
        del chunk_pixels, chunk_outputs, chunk_embeds

    assert pooled_hw is not None
    return torch.cat(pooled_chunks, dim=0), pooled_hw


def expand_pairs_to_frames(
    selected_pair_indices: Sequence[int],
    sampled_frame_indices: Sequence[int],
    temporal_patch_size: int,
    max_frames: int,
) -> List[int]:
    frames: List[int] = []
    for pair_idx in selected_pair_indices:
        start = int(pair_idx) * temporal_patch_size
        end = min(start + temporal_patch_size, len(sampled_frame_indices))
        frames.extend(int(x) for x in sampled_frame_indices[start:end])
    return sorted(frames)[:max_frames]


def processor_size_for_pair_budget(
    processor,
    num_frames: int,
    tokens_per_pair: int,
    margin: float,
) -> Dict[str, int]:
    video_processor = processor.video_processor
    patch_size = int(getattr(video_processor, "patch_size", 16))
    merge_size = int(getattr(video_processor, "merge_size", 2))
    out_h, out_w = choose_output_grid(tokens_per_pair, 22, 40)
    resized_h = out_h * patch_size * merge_size
    resized_w = out_w * patch_size * merge_size
    return {
        "shortest_edge": 128 * 128,
        "longest_edge": int(math.ceil(int(num_frames) * resized_h * resized_w * float(margin))),
    }


def compute_pooled_position_ids(
    model,
    input_ids: torch.Tensor,
    inputs_embeds: torch.Tensor,
    video_grid_thw: torch.Tensor,
    attention_mask: torch.Tensor,
    mm_token_type_ids: torch.Tensor,
    second_per_grid_ts: torch.Tensor | None = None,
) -> torch.Tensor | None:
    fn = model.model.compute_3d_position_ids
    params = inspect.signature(fn).parameters
    kwargs: Dict[str, Any] = {
        "input_ids": input_ids,
        "inputs_embeds": inputs_embeds,
        "image_grid_thw": None,
        "video_grid_thw": video_grid_thw,
        "attention_mask": attention_mask,
        "past_key_values": None,
        "mm_token_type_ids": mm_token_type_ids,
    }
    if "second_per_grid_ts" in params:
        kwargs["second_per_grid_ts"] = second_per_grid_ts
    return fn(**{key: value for key, value in kwargs.items() if key in params})


def extract_video_embeds(video_outputs: Any, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    pooler = getattr(video_outputs, "pooler_output", None)
    if pooler is not None:
        if isinstance(pooler, (list, tuple)):
            return torch.cat([x for x in pooler], dim=0).to(device=device, dtype=dtype)
        return pooler.to(device=device, dtype=dtype)
    last_hidden = getattr(video_outputs, "last_hidden_state", None)
    if last_hidden is not None:
        return last_hidden.to(device=device, dtype=dtype)
    if isinstance(video_outputs, (list, tuple)) and video_outputs:
        first = video_outputs[0]
        if isinstance(first, (list, tuple)):
            return torch.cat([x for x in first], dim=0).to(device=device, dtype=dtype)
        return first.to(device=device, dtype=dtype)
    raise RuntimeError(f"cannot extract video embeddings from {type(video_outputs)}")


def qwen25vl_processor_size_for_pair_budget(
    processor,
    tokens_per_pair: int,
    margin: float,
) -> Dict[str, int]:
    """Qwen2.5-VL video processor interprets longest_edge as a per-frame limit."""

    video_processor = processor.video_processor
    patch_size = int(getattr(video_processor, "patch_size", 14))
    merge_size = int(getattr(video_processor, "merge_size", 2))
    default_size = getattr(video_processor, "size", None)
    shortest_edge = int(getattr(default_size, "shortest_edge", 3136) or 3136)
    longest_edge = int(math.ceil(int(tokens_per_pair) * (patch_size * merge_size) ** 2 * float(margin)))
    return {
        "shortest_edge": min(shortest_edge, longest_edge),
        "longest_edge": max(longest_edge, shortest_edge),
    }


def compress_or_pad_inputs_for_pooled_video(
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    mm_token_type_ids: torch.Tensor,
    video_token_id: int,
    tokens_per_pair: int,
    num_temporal_units: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, List[torch.Tensor]]:
    blocks = contiguous_blocks(input_ids == video_token_id)
    if not blocks:
        raise RuntimeError("processor produced no video token blocks")
    if len(blocks) == num_temporal_units:
        unit_blocks = blocks
    else:
        positions = torch.cat(blocks, dim=0)
        if positions.numel() < num_temporal_units:
            raise RuntimeError(
                f"not enough video placeholders ({positions.numel()}) for temporal units ({num_temporal_units})"
            )
        per_unit = positions.numel() // num_temporal_units
        if per_unit <= 0:
            raise RuntimeError(
                f"cannot split {positions.numel()} video placeholders into {num_temporal_units} temporal units"
            )
        unit_blocks = [
            positions[idx * per_unit : (idx + 1) * per_unit if idx + 1 < num_temporal_units else positions.numel()]
            for idx in range(num_temporal_units)
        ]

    out_ids: List[torch.Tensor] = []
    out_mask: List[torch.Tensor] = []
    out_mmids: List[torch.Tensor] = []
    cursor = 0
    for block in unit_blocks:
        start = int(block[0].item())
        end = int(block[-1].item()) + 1
        if start > cursor:
            out_ids.append(input_ids[cursor:start])
            out_mask.append(attention_mask[cursor:start])
            out_mmids.append(mm_token_type_ids[cursor:start])

        keep_count = min(tokens_per_pair, int(block.numel()))
        kept = block[:keep_count]
        out_ids.append(input_ids[kept])
        out_mask.append(attention_mask[kept])
        out_mmids.append(mm_token_type_ids[kept])
        pad_count = tokens_per_pair - keep_count
        if pad_count > 0:
            out_ids.append(torch.full((pad_count,), video_token_id, dtype=input_ids.dtype, device=input_ids.device))
            out_mask.append(torch.ones((pad_count,), dtype=attention_mask.dtype, device=attention_mask.device))
            out_mmids.append(
                torch.full(
                    (pad_count,),
                    int(mm_token_type_ids[block[0]].item()),
                    dtype=mm_token_type_ids.dtype,
                    device=mm_token_type_ids.device,
                )
            )
        cursor = end

    if cursor < input_ids.numel():
        out_ids.append(input_ids[cursor:])
        out_mask.append(attention_mask[cursor:])
        out_mmids.append(mm_token_type_ids[cursor:])

    return (
        torch.cat(out_ids, dim=0).unsqueeze(0),
        torch.cat(out_mask, dim=0).unsqueeze(0),
        torch.cat(out_mmids, dim=0).unsqueeze(0),
        unit_blocks,
    )
