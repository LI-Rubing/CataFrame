"""Qwen3.5, Qwen3-VL and Qwen2.5-VL selector backend."""
from __future__ import annotations

import math
from typing import Any, Dict
import torch

from ..attention import (
    CaptureComplete, register_attention_captures, remove_hooks,
    find_option_token_indices, visual_token_blocks,
    compute_layer_option_attention, select_frames_weighted_sum,
    combine_option_attention,
)
from ..budget import budget_for_duration
from ..result import SelectionResult
from ..video import midpoint_sampler, video_cache_key
from .qwen_pooling import (
    build_qwen_prompt, contiguous_blocks, encode_and_pool_video_chunked,
    expand_pairs_to_frames, processor_size_for_pair_budget,
    qwen25vl_processor_size_for_pair_budget,
    compress_or_pad_inputs_for_pooled_video, compute_pooled_position_ids,
)


def read_video_opencv_fast(video_path: str, sample_indices_fn):
    """Read sampled RGB frames via OpenCV using grab()+retrieve() and early stop.

    Produces pixels bit-identical to ``transformers.video_utils.read_video_opencv``
    while avoiding color conversion and allocation on non-sampled frames and
    stopping immediately after the last sampled frame.
    """
    import cv2
    import numpy as np
    from transformers.video_utils import VideoMetadata

    cap = cv2.VideoCapture(str(video_path))
    try:
        if not cap.isOpened():
            raise ValueError(f"Failed to open video: {video_path}")
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if total_frames < 1 or not math.isfinite(fps) or fps <= 0:
            raise ValueError(f"Invalid source video metadata: {video_path}")
        duration = float(total_frames) / fps
        metadata = VideoMetadata(
            total_num_frames=total_frames,
            fps=fps,
            duration=duration,
            video_backend="opencv",
            height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        )
        indices = [int(i) for i in sample_indices_fn(metadata=metadata)]
        if not indices:
            raise ValueError("Video sampler returned no frame indices")
        target_set = set(indices)
        last_target = max(target_set)
        frames = []
        retrieved_indices = []
        index = 0
        while cap.isOpened() and index <= last_target and index < total_frames:
            if not cap.grab():
                break
            if index in target_set:
                ok, frame = cap.retrieve()
                if not ok:
                    break
                frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                retrieved_indices.append(index)
            index += 1
    finally:
        cap.release()
    if not frames:
        raise ValueError("Video decoder returned no frames")
    metadata.frames_indices = retrieved_indices
    return np.stack(frames), metadata


def _build_video_prefix_cache(
    processor,
    prompt: str,
    prepared: Dict[str, Any],
    device: torch.device,
) -> Dict[str, Any] | None:
    """Extract and self-verify the question-independent visual prefix for reuse."""
    ids = prepared["compressed_ids"][0]
    mmids = prepared["compressed_mmids"][0]
    vid_positions = torch.nonzero(ids == prepared["video_token_id"], as_tuple=False).flatten()
    if vid_positions.numel() == 0:
        return None
    last_vid_pos = int(vid_positions[-1].item())
    prefix_end = last_vid_pos + 2
    if prefix_end > ids.numel():
        return None
    vision_end_token = processor.tokenizer.decode(
        [int(ids[last_vid_pos + 1].item())], skip_special_tokens=False,
    )
    if not vision_end_token:
        return None
    ve_idx = prompt.rfind(vision_end_token)
    if ve_idx < 0:
        return None
    text_after = prompt[ve_idx + len(vision_end_token):]
    test_suffix = processor.tokenizer(
        text_after, add_special_tokens=False, return_tensors="pt",
    )["input_ids"][0].to(device)
    if not torch.equal(test_suffix, ids[prefix_end:]):
        return None
    if bool((mmids[prefix_end:] != 0).any().item()):
        return None
    spgt = prepared.get("second_per_grid_ts")
    return {
        "vision_end_token": vision_end_token,
        "prefix_ids": prepared["compressed_ids"][:, :prefix_end].detach(),
        "prefix_mask": prepared["compressed_attention_mask"][:, :prefix_end].detach(),
        "prefix_mmids": prepared["compressed_mmids"][:, :prefix_end].detach(),
        "prefix_embeds": prepared["compressed_embeds"][:, :prefix_end, :].detach(),
        "fake_grid_thw": prepared["fake_grid_thw"].detach(),
        "second_per_grid_ts": spgt.detach() if isinstance(spgt, torch.Tensor) else spgt,
        "sampled_frame_indices": list(prepared["sampled_frame_indices"]),
        "duration_seconds": prepared["duration_seconds"],
        "fps": prepared["fps"],
        "video_backend": prepared["video_backend"],
        "processor_tps": prepared["processor_tps"],
        "tokens_per_pair": prepared["tokens_per_pair"],
        "per_frame_tokens": prepared["per_frame_tokens"],
        "num_temporal_units": prepared["num_temporal_units"],
        "video_token_id": prepared["video_token_id"],
    }


def _prepare_from_video_cache(
    model,
    processor,
    cache_entry: Dict[str, Any],
    question: str,
    options,
    device: torch.device,
) -> Dict[str, Any] | None:
    """Rebuild model inputs from a cached visual prefix for a new question on the same video."""
    prompt = build_qwen_prompt(processor, question, options)
    ve_token = cache_entry["vision_end_token"]
    ve_idx = prompt.rfind(ve_token)
    if ve_idx < 0:
        return None
    text_after = prompt[ve_idx + len(ve_token):]
    suffix_ids = processor.tokenizer(
        text_after, add_special_tokens=False, return_tensors="pt",
    )["input_ids"].to(device)
    prefix_ids = cache_entry["prefix_ids"]
    prefix_mask = cache_entry["prefix_mask"]
    prefix_mmids = cache_entry["prefix_mmids"]
    prefix_embeds = cache_entry["prefix_embeds"]

    compressed_ids = torch.cat([prefix_ids, suffix_ids], dim=1)
    compressed_attention_mask = torch.cat(
        [prefix_mask, torch.ones_like(suffix_ids, dtype=prefix_mask.dtype)], dim=1,
    )
    compressed_mmids = torch.cat(
        [prefix_mmids, torch.zeros_like(suffix_ids, dtype=prefix_mmids.dtype)], dim=1,
    )
    with torch.no_grad():
        suffix_embeds = model.get_input_embeddings()(suffix_ids)
        compressed_embeds = torch.cat([prefix_embeds, suffix_embeds], dim=1)
        position_ids = compute_pooled_position_ids(
            model,
            input_ids=compressed_ids,
            inputs_embeds=compressed_embeds,
            video_grid_thw=cache_entry["fake_grid_thw"],
            attention_mask=compressed_attention_mask,
            mm_token_type_ids=compressed_mmids,
            second_per_grid_ts=cache_entry["second_per_grid_ts"],
        )

    return {
        "options": options,
        "question": question,
        "sampled_frame_indices": list(cache_entry["sampled_frame_indices"]),
        "duration_seconds": cache_entry["duration_seconds"],
        "fps": cache_entry["fps"],
        "video_backend": cache_entry["video_backend"],
        "processor_tps": cache_entry["processor_tps"],
        "tokens_per_pair": cache_entry["tokens_per_pair"],
        "per_frame_tokens": cache_entry["per_frame_tokens"],
        "num_temporal_units": cache_entry["num_temporal_units"],
        "video_token_id": cache_entry["video_token_id"],
        "compressed_ids": compressed_ids,
        "compressed_attention_mask": compressed_attention_mask,
        "compressed_mmids": compressed_mmids,
        "compressed_embeds": compressed_embeds,
        "position_ids": position_ids,
        "fake_grid_thw": cache_entry["fake_grid_thw"],
        "second_per_grid_ts": cache_entry["second_per_grid_ts"],
    }


def prepare_pooled_inputs(
    model,
    processor,
    item: Dict[str, Any],
    family: str,
    device: torch.device,
) -> Dict[str, Any]:
    options = item["options"]
    processor_tps = int(getattr(getattr(processor, "video_processor", None), "temporal_patch_size", 2))
    model_tps = int(getattr(getattr(model.config, "vision_config", None), "temporal_patch_size", processor_tps))
    if processor_tps != model_tps:
        raise RuntimeError(f"processor/model temporal_patch_size mismatch: {processor_tps} vs {model_tps}")

    budget_box: Dict[str, Any] = {}

    def sample_budgeted(metadata, **_kwargs):
        duration_seconds = float(metadata.total_num_frames) / float(metadata.fps)
        budget = budget_for_duration(duration_seconds)
        budget_box["duration_seconds"] = duration_seconds
        budget_box["budget"] = budget
        return midpoint_sampler(budget.max_frames)(metadata=metadata)

    video, metadata = read_video_opencv_fast(item["path"], sample_indices_fn=sample_budgeted)
    duration_seconds = budget_box["duration_seconds"]
    budget = budget_box["budget"]
    per_frame_tokens = budget.tokens_per_frame
    tokens_per_pair = int(per_frame_tokens) * processor_tps

    sampled_frame_indices = list(map(int, metadata.frames_indices))
    if len(video) != len(sampled_frame_indices):
        sampled_frame_indices = sampled_frame_indices[:len(video)]
        metadata.frames_indices = sampled_frame_indices
    if not sampled_frame_indices:
        raise ValueError("Video decoder returned no frames")
    prompt = build_qwen_prompt(processor, item["question"], options)
    video_token_id = int(getattr(processor, "video_token_id", processor.tokenizer.convert_tokens_to_ids("<|video_pad|>")))
    processor_kwargs: Dict[str, Any] = {}
    processor_video_size = None
    last_min_tokens = None
    for attempt in range(4):
        margin = 1.35 * (1.5 ** attempt)
        if family == "qwen25vl":
            processor_video_size = qwen25vl_processor_size_for_pair_budget(processor, tokens_per_pair, margin)
            processor_kwargs["videos_kwargs"] = {"size": processor_video_size}
        else:
            processor_video_size = processor_size_for_pair_budget(
                processor,
                len(sampled_frame_indices),
                tokens_per_pair,
                margin,
            )
            processor_kwargs["size"] = processor_video_size
        inputs = processor(
            text=prompt,
            videos=[video],
            video_metadata=[metadata],
            do_sample_frames=False,
            return_tensors="pt",
            return_mm_token_type_ids=True,
            **processor_kwargs,
        )
        input_ids = inputs["input_ids"][0]
        blocks = contiguous_blocks(input_ids == video_token_id)
        last_min_tokens = min((int(block.numel()) for block in blocks), default=0)
        if last_min_tokens > 0:
            break
    else:
        input_ids = inputs["input_ids"][0]

    del video
    if last_min_tokens is None or last_min_tokens <= 0:
        raise ValueError(
            f"processor produced no video tokens. processor_size={processor_video_size}"
        )

    input_ids = input_ids.to(device)
    attention_mask = inputs["attention_mask"][0].to(device)
    mm_token_type_ids = inputs["mm_token_type_ids"][0].to(device)
    video_grid_thw = inputs["video_grid_thw"].to(device)
    second_per_grid_ts = inputs.get("second_per_grid_ts")
    if isinstance(second_per_grid_ts, torch.Tensor):
        second_per_grid_ts = second_per_grid_ts.to(device)
    pixel_values_videos = inputs["pixel_values_videos"]
    del inputs
    num_temporal_units = int(video_grid_thw[0, 0].item())
    expected_units = math.ceil(len(sampled_frame_indices) / processor_tps)
    if num_temporal_units != expected_units:
        raise RuntimeError(
            f"unexpected temporal units: grid_t={num_temporal_units}, sampled={len(sampled_frame_indices)}, tps={processor_tps}"
        )

    with torch.no_grad():
        pooled_video_embeds, pooled_hw = encode_and_pool_video_chunked(
            model,
            pixel_values_videos,
            video_grid_thw,
            tokens_per_pair,
            device,
        )
        del pixel_values_videos
        compressed_ids, compressed_attention_mask, compressed_mmids, original_blocks = compress_or_pad_inputs_for_pooled_video(
            input_ids,
            attention_mask,
            mm_token_type_ids,
            video_token_id,
            tokens_per_pair,
            num_temporal_units,
        )
        compressed_embeds = model.get_input_embeddings()(compressed_ids)
        compressed_video_mask = (compressed_ids[0] == video_token_id).unsqueeze(-1).expand_as(compressed_embeds)
        if int((compressed_ids[0] == video_token_id).sum()) != pooled_video_embeds.shape[0]:
            raise RuntimeError("compressed placeholder count does not match pooled video embeds")
        compressed_embeds = compressed_embeds.masked_scatter(
            compressed_video_mask,
            pooled_video_embeds.to(device=compressed_embeds.device, dtype=compressed_embeds.dtype),
        )
        del compressed_video_mask, pooled_video_embeds
        fake_grid_thw = torch.tensor(
            [[num_temporal_units, pooled_hw[0] * model.model.visual.spatial_merge_size, pooled_hw[1] * model.model.visual.spatial_merge_size]],
            device=device,
            dtype=video_grid_thw.dtype,
        )
        position_ids = compute_pooled_position_ids(
            model,
            input_ids=compressed_ids,
            inputs_embeds=compressed_embeds,
            video_grid_thw=fake_grid_thw,
            attention_mask=compressed_attention_mask,
            mm_token_type_ids=compressed_mmids,
            second_per_grid_ts=second_per_grid_ts,
        )

    return {
        "options": options,
        "question": item["question"],
        "prompt": prompt,
        "sampled_frame_indices": sampled_frame_indices,
        "duration_seconds": duration_seconds,
        "fps": float(getattr(metadata, "fps", 0.0) or 0.0),
        "video_backend": str(getattr(metadata, "video_backend", "unknown") or "unknown"),
        "processor_tps": processor_tps,
        "tokens_per_pair": tokens_per_pair,
        "per_frame_tokens": int(per_frame_tokens),
        "num_temporal_units": num_temporal_units,
        "video_token_id": video_token_id,
        "compressed_ids": compressed_ids,
        "compressed_attention_mask": compressed_attention_mask,
        "compressed_mmids": compressed_mmids,
        "compressed_embeds": compressed_embeds,
        "position_ids": position_ids,
        "fake_grid_thw": fake_grid_thw,
        "second_per_grid_ts": second_per_grid_ts,
        "original_grid_thw": video_grid_thw,
        "pooled_hw": pooled_hw,
        "original_blocks": original_blocks,
        "processor_video_size": processor_video_size,
    }


class QwenSelector:
    def __init__(self, spec, model_path, device, cache_dir=None):
        from transformers import AutoModelForImageTextToText, AutoProcessor

        self.spec = spec
        self.device = torch.device(device)
        self._video_cache: tuple[tuple[str, int, int], Dict[str, Any]] | None = None
        self.processor = AutoProcessor.from_pretrained(
            model_path, cache_dir=cache_dir, trust_remote_code=True,
        )
        model = AutoModelForImageTextToText.from_pretrained(
            model_path, cache_dir=cache_dir, dtype=torch.bfloat16,
            attn_implementation="flash_attention_2", trust_remote_code=True,
        )
        layers = model.model.language_model.layers
        if spec.layer_index < 0 or spec.layer_index >= len(layers):
            raise RuntimeError(
                f"Configured layer {spec.layer_index} out of range for {len(layers)} layers"
            )
        layer = layers[spec.layer_index]
        if not hasattr(layer, "self_attn"):
            raise RuntimeError(f"Configured layer {spec.layer_index} is not self-attention")
        # Retain only decoder layers up to the configured attention layer.
        del layers[spec.layer_index + 1:]
        self.model = model.to(self.device).eval()

    @torch.no_grad()
    def select(self, video_path, question, options, num_frames):
        cache_key = video_cache_key(video_path)
        prepared = None
        if self._video_cache is not None and self._video_cache[0] == cache_key:
            prepared = _prepare_from_video_cache(
                self.model, self.processor, self._video_cache[1],
                question, options, self.device,
            )
        if prepared is None:
            # Release previous video tensors before decoding/encoding a new video.
            self._video_cache = None
            prepared = prepare_pooled_inputs(
                self.model, self.processor,
                {"path": str(video_path), "question": question, "options": options},
                self.spec.family, self.device,
            )
            cached = _build_video_prefix_cache(
                self.processor, prepared["prompt"], prepared, self.device,
            )
            if cached is not None:
                self._video_cache = (cache_key, cached)

        ids = prepared["compressed_ids"][0]
        queries = find_option_token_indices(
            self.processor.tokenizer, ids.detach().cpu(), options,
        )
        captures, handles = register_attention_captures(
            self.model, [self.spec.layer_index], stop_after_capture=True,
        )
        try:
            self.model(
                input_ids=None, inputs_embeds=prepared["compressed_embeds"],
                position_ids=prepared["position_ids"],
                attention_mask=prepared["compressed_attention_mask"],
                use_cache=False, return_dict=True, logits_to_keep=1,
            )
        except CaptureComplete:
            pass
        finally:
            remove_hooks(handles)
        if self.spec.layer_index not in captures:
            raise RuntimeError("The selected self-attention layer was not captured")
        captured = captures.pop(self.spec.layer_index)
        units = visual_token_blocks(
            ids, prepared["video_token_id"], prepared["num_temporal_units"],
        )
        option_attention, _ = compute_layer_option_attention(
            captured, ids, queries, units,
            attention_mask=prepared["compressed_attention_mask"][0],
        )
        del captured
        sampled = prepared["sampled_frame_indices"]
        tps = prepared["processor_tps"]
        k = min(math.ceil(num_frames / tps), len(units))
        ranked = select_frames_weighted_sum(option_attention, k).cpu().tolist()
        selected = expand_pairs_to_frames(sorted(ranked), sampled, tps, num_frames)
        return SelectionResult(
            frame_indices=selected,
            candidate_frame_indices=sampled,
            unit_frame_indices=[sampled[i*tps:(i+1)*tps] for i in range(len(units))],
            scores=combine_option_attention(option_attention).cpu().tolist(),
            option_scores={key: value.cpu().tolist() for key, value in option_attention.items()},
            selected_unit_indices=ranked,
            fps=prepared["fps"], duration=prepared["duration_seconds"],
            tokens_per_frame=prepared["per_frame_tokens"],
            layer_index=self.spec.layer_index,
        )
