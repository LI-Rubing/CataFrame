"""DAFS adapted to fixed cached candidates; upstream scoring/pooling is reused.

Upstream: fengxin-zhxx/DAFS @ 4725cd8875cd8ab63aefc911d0f91eb99bea2c54.
Differences: fixed 5fps cached RGB inputs, CUDA BF16, small ViT chunks.
No selector weights or extraction layer are fitted on CataFrame.
"""
from functools import partial
import hashlib
import math
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

UPSTREAM = Path(__file__).resolve().parents[1] / 'third_party' / 'dafs'
COMMIT = '4725cd8875cd8ab63aefc911d0f91eb99bea2c54'


class DafsCachedSelector:
    name = 'dafs_cached'

    def __init__(self):
        self.model_name = 'Qwen/Qwen3-VL-2B-Instruct'
        self.revision = '89644892e4d85e24eaac8bacfd4f463576704203'
        self.layer = 14
        self.fps = 5.0
        self.question = ('Which surgical phase is shown in this short clip of a '
                         'cataract surgery video?')
        self._processor = self._model = None
        self.last_details = None

    def cache_parameters(self):
        if not (UPSTREAM / 'dafs/attention.py').is_file():
            raise RuntimeError(f'DAFS upstream checkout required at {UPSTREAM}')
        digest = hashlib.sha256()
        for path in sorted((UPSTREAM / 'dafs').rglob('*.py')):
            digest.update(str(path.relative_to(UPSTREAM)).encode())
            digest.update(path.read_bytes())
        return dict(model=self.model_name, revision=self.revision, layer=self.layer,
                    fps=self.fps, question=self.question, upstream_commit=COMMIT,
                    upstream_sha256=digest.hexdigest(), candidate_policy='all_cached',
                    tokens_per_frame=144, vision_chunk_units=1,
                    attention='sdpa_cuda', dtype='bfloat16')

    def bind_model(self, processor, model, *, revision):
        """Optionally share the pinned frozen 2B model on the remote host."""
        if str(model.config._name_or_path) != self.model_name and self.revision not in str(model.config._name_or_path):
            raise ValueError('The shared model must be the pinned Qwen3-VL-2B')
        if revision != self.revision:
            raise ValueError(f'Unexpected model revision: {revision}')
        self._processor, self._model = processor, model

    def _load(self):
        from .focus_adapter import require_remote_cuda
        require_remote_cuda()
        if self._model is None:
            import torch
            from transformers import AutoModelForImageTextToText, AutoProcessor
            device, dtype = 'cuda', torch.bfloat16
            self._processor = AutoProcessor.from_pretrained(self.model_name, revision=self.revision)
            self._model = AutoModelForImageTextToText.from_pretrained(
                self.model_name, revision=self.revision, dtype=dtype,
                attn_implementation='sdpa').to(device).eval()

    def select(self, frames, k, query=None):
        if k < 1:
            raise ValueError('k must be positive')
        if len(frames) <= k:
            return list(range(len(frames)))
        if not query:
            raise ValueError('DAFS needs descriptions of ALL candidate classes')
        if len(frames) > 64:
            raise ValueError('This short-clip adapter supports at most 64 candidates')
        from .focus_adapter import require_remote_cuda
        require_remote_cuda()
        import torch
        from transformers.video_utils import VideoMetadata
        if str(UPSTREAM) not in sys.path:
            sys.path.insert(0, str(UPSTREAM))
        from dafs.models import qwen
        from dafs.models import qwen_pooling
        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
        from dafs.models.qwen_pooling import encode_and_pool_video_chunked, expand_pairs_to_frames
        from dafs.attention import (CaptureComplete, register_attention_captures,
                                   remove_hooks, find_option_token_indices,
                                   visual_token_blocks, compute_layer_option_attention,
                                   combine_option_attention)
        self._load()
        options = [f'{chr(65+i)}. {text}' for i, text in enumerate(query)]
        def cached_reader(_path, sample_indices_fn):
            h, w = frames[0].shape[:2]
            metadata = VideoMetadata(total_num_frames=len(frames), fps=self.fps,
                                    duration=len(frames)/self.fps, video_backend='cached_rgb',
                                    height=h, width=w)
            indices = list(map(int, sample_indices_fn(metadata=metadata)))
            if indices != list(range(len(frames))):
                raise RuntimeError('DAFS tried to change the fixed candidate pool')
            metadata.frames_indices = indices
            return np.stack(frames), metadata

        with torch.inference_mode():
            with patch.object(qwen, 'read_video_opencv_fast', cached_reader), patch.object(
                qwen, 'encode_and_pool_video_chunked',
                partial(encode_and_pool_video_chunked, chunk_units=1)):
                prepared = qwen.prepare_pooled_inputs(
                    self._model, self._processor,
                    dict(path='fixed-cache', question=self.question, options=options),
                    'qwen3vl', self._model.device)
            ids = prepared['compressed_ids'][0]
            queries = find_option_token_indices(self._processor.tokenizer, ids.cpu(), options)
            captures, handles = register_attention_captures(self._model, [self.layer], stop_after_capture=True)
            try:
                self._model(input_ids=None, inputs_embeds=prepared['compressed_embeds'],
                            position_ids=prepared['position_ids'],
                            attention_mask=prepared['compressed_attention_mask'],
                            use_cache=False, return_dict=True, logits_to_keep=1)
            except CaptureComplete:
                pass
            finally:
                remove_hooks(handles)
            captured = captures.pop(self.layer)
            units = visual_token_blocks(ids, prepared['video_token_id'], prepared['num_temporal_units'])
            scores, diagnostic = compute_layer_option_attention(
                captured, ids, queries, units, attention_mask=prepared['compressed_attention_mask'][0])
            combined = combine_option_attention(scores).cpu().numpy()
            # Stable tie break; upstream otherwise uses torch.topk with the same score.
            ranked = np.argsort(-combined, kind='stable')[:min(math.ceil(k/prepared['processor_tps']),len(units))]
            selected = expand_pairs_to_frames(sorted(ranked.tolist()), prepared['sampled_frame_indices'],
                                              prepared['processor_tps'], k)
            self.last_details = dict(scores=combined.tolist(),
                                     option_scores={a:s.cpu().tolist() for a,s in scores.items()},
                                     selected_units=ranked.tolist(), diagnostic=diagnostic,
                                     tokens_per_frame=prepared['per_frame_tokens'],
                                     temporal_patch_size=prepared['processor_tps'])
        torch.cuda.synchronize()
        return selected
