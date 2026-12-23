#!/bin/bash
#SBATCH --job-name=gp_final
#SBATCH --account=math038284
#SBATCH --partition=compute
#SBATCH --array=0-2
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=24:00:00
#SBATCH --output=gp_final-%A_%a.out
#SBATCH --error=gp_final-%A_%a.err

# One design per array element. From gpsampler: sbatch run_final.sh
# Optional small end-to-end test: sbatch run_final.sh --smoke
set -eo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit with sbatch}"
if [[ ! -f sweeps/run_final.py ]]; then
    cd "${WORK:?Set WORK or submit from gpsampler}/mini-project/gpsampler"
fi
test -f sweeps/run_final.py
test -f sweeps/final_sampling.py
test -f sweeps/final_report.py
module load languages/python/3.8.20
source .ve38/bin/activate
set -u
export PYTHONPATH="$PWD/..:$PWD${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export BLIS_NUM_THREADS=1 MPLBACKEND=Agg PYTHONUNBUFFERED=1

BASE="$PWD/results/final"
ROOT="$BASE/job-${SLURM_ARRAY_JOB_ID:?Use the default array}"
OUT="$ROOT/task-${SLURM_ARRAY_TASK_ID:?Use the default array}"
mkdir -p "$ROOT"
mkdir "$OUT"
record_failure() {
    if [[ -f "$OUT/STATUS" && $(<"$OUT/STATUS") == COMPLETE ]]; then
        echo COLLECTION_FAILED > "$ROOT/STATUS"
    else
        echo FAILED > "$OUT/STATUS"
    fi
    echo "Check $OUT/run.log and Slurm logs" >&2
}
trap record_failure ERR
echo RUNNING > "$OUT/STATUS"
echo "Writing $OUT"
cp "$0" "$OUT/submission.txt"
cp sweeps/run_final.py sweeps/final_sampling.py sweeps/final_report.py "$OUT/"
sha256sum samplers/*.py sweeps/*.py bayes_validation.py maths.py > "$OUT/source.sha256"
if git rev-parse HEAD > "$OUT/revision.txt" 2>/dev/null; then
    git diff HEAD -- samplers sweeps bayes_validation.py maths.py > "$OUT/local_changes.diff"
else
    echo "Source copy without Git metadata" > "$OUT/revision.txt"
fi
python -u -m sweeps.run_final "$ROOT" "$@" 2>&1 | tee "$OUT/run.log"
echo "Results in $ROOT. The final task writes REPORT.md."
