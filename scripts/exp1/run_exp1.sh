#!/bin/bash
#SBATCH --job-name=exp1
#SBATCH --time=24:00:00
#SBATCH --cpus-per-task=8
#SBATCH --output=logs/exp1_%j.log
# Experiment 1 (docs/EXPERIMENT1.md). Usually started through submit_exp1.sh, which runs the
# parts below as separate jobs on separate GPUs at the same time:
#
#   bash scripts/exp1/submit_exp1.sh smoke   # one GPU job, 2 val clips per setting
#   bash scripts/exp1/submit_exp1.sh val     # prep (CPU) -> parts 1-5 (5 GPUs) -> analysis (CPU)
#   bash scripts/exp1/submit_exp1.sh test    # the same on test, ONCE, after val was checked
#
# By hand: sbatch [-p A40 --gres=gpu:1] scripts/exp1/run_exp1.sh MODE PART
#   MODE  smoke | val | test
#   PART  prep (extract candidate frames, CPU) | 1-5 (GPU) | analyze (CPU) | all (everything)
# Every part writes its own result files, so the parts can run at the same time. Re-running a
# part continues where it stopped (finished clips are skipped).
set -u
MODE=${1:?usage: run_exp1.sh smoke|val|test PART}
PART=${2:-all}
CONDA_ENV=${CONDA_ENV:-cataframe}
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/../..}"
mkdir -p logs
eval "$(conda shell.bash hook)"
conda activate "$CONDA_ENV"
export CATAFRAME_REMOTE_RUN=HAPI
echo "exp1 mode=$MODE part=$PART host=$(hostname) $(date)"
command -v nvidia-smi >/dev/null && nvidia-smi --query-gpu=name,memory.total --format=csv

SPLIT=$MODE; EXTRA=(); RES=results_exp1   # its own folder: no clash with older runs in results/
if [ "$MODE" = smoke ]; then SPLIT=val; EXTRA=(--limit 2); RES=results_smoke; fi
LIST10=""; [ "$SPLIT" = test ] && LIST10=n100      # the 10-second lists: val 64, test 400
COMMON=(--split "$SPLIT" --label_set rel4 --model Qwen/Qwen3-VL-8B-Instruct --results_dir "$RES"
        ${EXTRA[@]+"${EXTRA[@]}"})
CTX25=(--clip_len 0 --list_tag ctx25)
FAILED=0
step() { echo; echo "=== $* ==="; "$@" || FAILED=1; }

part_prep() {   # candidate frames (CPU; skips clips already extracted)
  step python extract_frames.py --split "$SPLIT" --label_set rel4 --clip_len 0 --list_tag ctx25 --workers 8
  step python extract_frames.py --split "$SPLIT" --label_set rel4 --clip_len 0 --list_tag ctx0 --workers 8
  step python extract_frames.py --split "$SPLIT" --label_set rel4 --clip_len 10 --list_tag "$LIST10" --workers 8
}
# E1 main: every method x K on whole phase + 25% context (H1-H4, oracle), split over 3 parts
part_1() {
  step python sweep.py "${COMMON[@]}" "${CTX25[@]}" --ks 2 4 6 --text_only \
    --selectors uniform uniform_ends random_s0 random_s1 random_s2 random_s3 random_s4
}
part_2() {
  step python sweep.py "${COMMON[@]}" "${CTX25[@]}" --ks 2 4 6 \
    --selectors sharpness_uniform hist_coverage hist_diff motion_max motion_min
}
part_3() {   # each of these reuses its features / scores over K, so they stay in one job
  step python sweep.py "${COMMON[@]}" "${CTX25[@]}" --ks 2 4 6 \
    --selectors dinov2_coverage bolt_clip oracle
}
part_4() {   # E2 sample design: the same question without neighbours (ctx0), the 10 s clips
  local E2=(uniform sharpness_uniform hist_coverage hist_diff motion_max motion_min oracle)
  step python sweep.py "${COMMON[@]}" --clip_len 0 --list_tag ctx0 --ks 2 4 --text_only --selectors "${E2[@]}"
  step python sweep.py "${COMMON[@]}" --clip_len 10 --list_tag "$LIST10" --ks 2 4 --text_only --selectors "${E2[@]}"
}
part_5() {   # E3 position hint (H5); E4 the same frames as one video, and 16 frames
  step python sweep.py "${COMMON[@]}" "${CTX25[@]}" --ks 2 4 6 --text_only --position_hint \
    --selectors uniform motion_min
  step python sweep.py "${COMMON[@]}" "${CTX25[@]}" --ks 2 4 6 16 --as_video --selectors uniform
  step python sweep.py "${COMMON[@]}" "${CTX25[@]}" --ks 16 --selectors uniform
}
part_analyze() {
  for TAG in ctx25 ctx0; do
    step python analyze.py --split "$SPLIT" --label_set rel4 --clip_len 0 --list_tag "$TAG" --results_dir "$RES"
  done
  step python analyze.py --split "$SPLIT" --label_set rel4 --clip_len 10 --list_tag "$LIST10" --results_dir "$RES"
  step python scripts/exp1/summary.py --split "$SPLIT" --results_dir "$RES"
}

case "$PART" in
  all) part_prep; part_1; part_2; part_3; part_4; part_5; part_analyze ;;
  prep|1|2|3|4|5|analyze) "part_$PART" ;;
  *) echo "unknown part $PART"; exit 2 ;;
esac
echo; [ $FAILED = 0 ] && echo "EXP1 $MODE part $PART: ALL STEPS DONE" \
                      || echo "EXP1 $MODE part $PART: SOME STEPS FAILED (see above)"
exit $FAILED
