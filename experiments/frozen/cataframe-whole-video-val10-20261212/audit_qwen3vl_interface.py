import json, re, sys
from pathlib import Path
import numpy as np
from transformers import AutoProcessor

sys.path.insert(0, "@@CATAFRAME_RUNS_ROOT@@/cataframe-whole-video-val10-20261212")
import run_whole_video as rwv

manifest = json.loads(Path("@@CATAFRAME_RUNS_ROOT@@/cataframe-whole-video-val10-20261212/val10_manifest.json").read_text())
proc = AutoProcessor.from_pretrained(rwv.MODEL_NAME, revision=rwv.MODEL_REVISION)

print("processor.video_processor attributes:", {
    "size": proc.video_processor.size,
    "patch_size": proc.video_processor.patch_size,
    "temporal_patch_size": proc.video_processor.temporal_patch_size,
    "merge_size": proc.video_processor.merge_size,
})

anomalies = []
for v in manifest["videos"]:
    vid = v["video_id"]
    frames_rgb, info = rwv.sample_video_frames(
        v["video_path"], target_fps=1.0, max_frames=1024, max_pixels_per_frame=50176
    )
    prompt = rwv.build_prompt(info["duration_sec"])
    messages = [{
        "role": "user",
        "content": [
            {"type": "video", "video": frames_rgb},
            {"type": "text", "text": prompt},
        ],
    }]
    video_metadata = {
        "fps": info["native_fps"],
        "total_num_frames": info["native_total_frames"],
        "frames_indices": info["frame_indices"],
        "duration": info["duration_sec"],
    }
    text = proc.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = proc(
        text=[text],
        videos=[frames_rgb],
        video_metadata=[video_metadata],
        do_sample_frames=False,
        min_pixels=4096,
        max_pixels=50176,
        return_tensors="pt",
    )
    grid = inputs["video_grid_thw"][0].tolist()
    t_grid, h_grid, w_grid = grid
    in_tok = int(inputs["input_ids"].shape[1])

    decoded_full = proc.tokenizer.decode(inputs["input_ids"][0])
    ts_matches = [float(x) for x in re.findall(r"<([0-9]+(?:\.[0-9]+)?)\s+seconds>", decoded_full)]

    true_ts = [i / info["native_fps"] for i in info["frame_indices"]]
    exp_pair_mid = [(true_ts[2*i] + true_ts[2*i + 1]) / 2.0 for i in range(len(true_ts) // 2)]

    tgt_w, tgt_h = info["resized_resolution"]
    exp_t_grid = info["actual_num_frames"] // 2
    exp_h_grid = tgt_h // 16
    exp_w_grid = tgt_w // 16

    ts_len_ok = (len(ts_matches) == t_grid == exp_t_grid)
    grid_ok = (grid == [exp_t_grid, exp_h_grid, exp_w_grid])
    mid_idx = len(exp_pair_mid) // 2
    max_diff = max(abs(a - b) for a, b in zip(ts_matches, exp_pair_mid)) if ts_len_ok else -1.0

    dur = info["duration_sec"]
    nf = info["actual_num_frames"]
    res = info["resized_resolution"]
    print(
        f"VID={vid:3d} dur={dur:6.1f}s | in_frames={nf:3d} res={res} | "
        f"grid={grid} exp=[{exp_t_grid},{exp_h_grid},{exp_w_grid}] grid_ok={grid_ok} | "
        f"in_tok={in_tok:5d} | n_ts={len(ts_matches)} | "
        f"first={ts_matches[0]:.2f}s(exp {exp_pair_mid[0]:.2f}s) "
        f"mid={ts_matches[mid_idx]:.2f}s(exp {exp_pair_mid[mid_idx]:.2f}s) "
        f"last={ts_matches[-1]:.2f}s(exp {exp_pair_mid[-1]:.2f}s) max_err={max_diff:.3f}s"
    )
    if not grid_ok or not ts_len_ok or max_diff > 0.15:
        anomalies.append((vid, grid, [exp_t_grid, exp_h_grid, exp_w_grid], len(ts_matches), max_diff))

print("\nANOMALIES:", len(anomalies))
for a in anomalies:
    print(" ", a)
