#!/bin/bash
# Submit experiment 1 to Slurm, the GPU parts in parallel (run this on the login node).
#
#   bash scripts/exp1/submit_exp1.sh smoke   # one GPU job: every setting on 2 val clips
#   bash scripts/exp1/submit_exp1.sh val
#   bash scripts/exp1/submit_exp1.sh test    # ONCE, after val was checked
#
# val / test: prep (CPU, extracts frames) -> parts 1-5 (one GPU each, at the same time, start
# when prep succeeded) -> analyze (CPU, starts when all parts ended). Logs: logs/exp1_<job>.log.
# GPU_PARTITION / CPU_PARTITION change the partitions (default A40 / CPU).
set -eu
MODE=${1:?usage: submit_exp1.sh smoke|val|test}
GPU=(-p "${GPU_PARTITION:-A40}" --gres=gpu:1)
CPU=(-p "${CPU_PARTITION:-CPU}")
RUN=scripts/exp1/run_exp1.sh
cd "$(dirname "$0")/../.."
mkdir -p logs

if [ "$MODE" = smoke ]; then
  id=$(sbatch --parsable "${GPU[@]}" --time=02:00:00 -J exp1-smoke "$RUN" smoke all)
  echo "smoke: job $id   (log: logs/exp1_$id.log)"
  exit 0
fi
[ "$MODE" = val ] || [ "$MODE" = test ] || { echo "mode must be smoke, val or test"; exit 2; }

prep=$(sbatch --parsable "${CPU[@]}" --time=06:00:00 -J "exp1-$MODE-prep" "$RUN" "$MODE" prep)
echo "prep:    job $prep"
parts=()
for p in 1 2 3 4 5; do
  id=$(sbatch --parsable "${GPU[@]}" --dependency=afterok:"$prep" -J "exp1-$MODE-$p" "$RUN" "$MODE" "$p")
  parts+=("$id"); echo "part $p:  job $id"
done
deps=$(IFS=:; echo "${parts[*]}")
ana=$(sbatch --parsable "${CPU[@]}" --time=01:00:00 --dependency=afterany:"$deps" \
      -J "exp1-$MODE-analyze" "$RUN" "$MODE" analyze)
echo "analyze: job $ana"
echo
echo "watch:  squeue -u \$USER        logs: logs/exp1_<job>.log"
echo "a part that stopped (time limit, error): sbatch ${GPU[*]} $RUN $MODE <part>"
