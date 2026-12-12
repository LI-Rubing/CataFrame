"""Download the models of experiment 1 into the Hugging Face cache, on the login node.

    python scripts/exp1/download_models.py
GPU nodes may have no internet; after this they load everything from the cache. Safe to run
again (already downloaded files are skipped). No GPU needed.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from huggingface_hub import snapshot_download

from frame_selectors.bolt_clip import CLIP_NAME, CLIP_REVISION
from frame_selectors.dinov2 import Dinov2CoverageSelector

dino = Dinov2CoverageSelector()
MODELS = [("Qwen/Qwen3-VL-8B-Instruct", None), (dino.model_name, dino.revision),
          (CLIP_NAME, CLIP_REVISION)]
for name, revision in MODELS:
    path = snapshot_download(name, revision=revision,
                             allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model",
                                             "*.py", "merges.txt", "vocab*"])
    print(f"ok  {name}  {revision or 'latest'}  -> {path}")
