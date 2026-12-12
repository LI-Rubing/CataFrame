#!/bin/bash
#SBATCH --job-name=exp1
#SBATCH --gres=gpu:1
#SBATCH -p A40
#SBATCH --time=24:00:00
#SBATCH --output=logs/exp1_%j.log
# Experiment 1, every block, on one split (docs/EXPERIMENT1.md).
#
#   sbatch scripts/exp1/run_exp1.sh smoke   # val, 2 clips per setting, into results_smoke/
#   sbatch scripts/exp1/run_exp1.sh val     # val, all clips (finished clips are skipped)
#   sbatch scripts/exp1/run_exp1.sh test    # test, ONCE, after val has been checked
#
# Re-submitting the same command continues where it stopped. Change CONDA_ENV / -p if needed.
set -u
MODE=${1:?usage: run_exp1.sh smoke|val|test}
CONDA_ENV=${CONDA_ENV:-cataframe}
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/../..}"
mkdir -p logs
eval "$(conda shell.bash hook)"
conda activate "$CONDA_ENV"
export CATAFRAME_REMOTE_RUN=HAPI
nvidia-smi --query-gpu=name,memory.total --format=csv

SPLIT=$MODE; EXTRA=(); RES=results_exp1   # its own folder: no clash with older runs in results/
if [ "$MODE" = smoke ]; then SPLIT=val; EXTRA=(--limit 2); RES=results_smoke; fi
MODEL=(--model Qwen/Qwen3-VL-8B-Instruct)
LIST10=""; [ "$SPLIT" = test ] && LIST10=n100      # the 10-second lists: val 64, test 400
COMMON=(--split "$SPLIT" --label_set rel4 "${MODEL[@]}" --results_dir "$RES" "${EXTRA[@]}")
PHASE=(--clip_len 0)
FAILED=0
step() { echo; echo "=== $* ==="; "$@" || FAILED=1; }

# candidate frames (CPU; skips clips already extracted)
step python extract_frames.py --split "$SPLIT" --label_set rel4 --clip_len 0 --list_tag ctx25
step python extract_frames.py --split "$SPLIT" --label_set rel4 --clip_len 0 --list_tag ctx0
step python extract_frames.py --split "$SPLIT" --label_set rel4 --clip_len 10 --list_tag "$LIST10"

# E1 main: every method x K on whole phase + 25% context (H1-H4, oracle)
step python sweep.py "${COMMON[@]}" "${PHASE[@]}" --list_tag ctx25 --ks 2 4 6 --text_only \
  --selectors uniform uniform_ends random_s0 random_s1 random_s2 random_s3 random_s4 \
              sharpness_uniform hist_coverage hist_diff motion_max motion_min \
              dinov2_coverage bolt_clip oracle

# E2 sample design: the same question without the neighbouring phases (ctx0), and the old
# 10-second clips, with the training-free methods and the oracle
E2=(uniform sharpness_uniform hist_coverage hist_diff motion_max motion_min oracle)
step python sweep.py "${COMMON[@]}" "${PHASE[@]}" --list_tag ctx0 --ks 2 4 --text_only --selectors "${E2[@]}"
step python sweep.py "${COMMON[@]}" --clip_len 10 --list_tag "$LIST10" --ks 2 4 --text_only --selectors "${E2[@]}"

# E3 temporal context (H5): the prompt says where the segment lies in the surgery
step python sweep.py "${COMMON[@]}" "${PHASE[@]}" --list_tag ctx25 --ks 2 4 6 --text_only \
  --position_hint --selectors uniform motion_min

# E4 video input (reference): the same uniform frames as one video with timestamps,
# and 16 frames as images and as video ("just show more frames")
step python sweep.py "${COMMON[@]}" "${PHASE[@]}" --list_tag ctx25 --ks 2 4 6 16 --as_video --selectors uniform
step python sweep.py "${COMMON[@]}" "${PHASE[@]}" --list_tag ctx25 --ks 16 --selectors uniform

# analysis (one folder per sample design)
for TAG in ctx25 ctx0; do
  step python analyze.py --split "$SPLIT" --label_set rel4 --clip_len 0 --list_tag "$TAG" --results_dir "$RES"
done
step python analyze.py --split "$SPLIT" --label_set rel4 --clip_len 10 --list_tag "$LIST10" --results_dir "$RES"
step python scripts/exp1/summary.py --split "$SPLIT" --results_dir "$RES"

echo; [ $FAILED = 0 ] && echo "EXP1 $MODE: ALL STEPS DONE" || echo "EXP1 $MODE: SOME STEPS FAILED (see above)"
exit $FAILED
