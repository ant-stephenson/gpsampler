#!/bin/bash
#SBATCH --job-name=gp_followups
#SBATCH --account=math038284
#SBATCH --partition=compute
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=48G
#SBATCH --time=24:00:00
#SBATCH --output=gp_followups-%j.out
#SBATCH --error=gp_followups-%j.err

# From the gpsampler checkout: sbatch run_followups.sh
# Also support the $WORK checkout used by the original Bristol submission.
set -eo pipefail
cd "${SLURM_SUBMIT_DIR:?Use sbatch}"
if [[ ! -f sweeps/run_followups.py ]]; then
    cd "${WORK:?Set WORK or submit from gpsampler}/mini-project/gpsampler"
fi
test -f sweeps/run_manuscript.py && test -f sweeps/run_followups.py || {
    echo "The gpsampler checkout must contain both Python drivers." >&2
    exit 1
}
module load languages/python/3.8.20
source .ve38/bin/activate
set -u
export PYTHONPATH="$PWD/..:$PWD${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export MPLBACKEND=Agg PYTHONUNBUFFERED=1

OUT="$PWD/results/followups/job-$SLURM_JOB_ID"
mkdir -p results/followups
mkdir "$OUT"
echo "Writing follow-ups to $OUT"
trap 'echo FAILED > "$OUT/STATUS"; echo "See $OUT/run.log and the Slurm logs" >&2' ERR
echo RUNNING > "$OUT/STATUS"
cp "$0" "$OUT/submission.txt"
cp sweeps/run_manuscript.py sweeps/run_followups.py "$OUT/"
sha256sum samplers/*.py sweeps/*.py bayes_validation.py maths.py > "$OUT/source.sha256"
if git rev-parse HEAD > "$OUT/revision.txt" 2>/dev/null; then
    git diff HEAD -- samplers sweeps bayes_validation.py maths.py > "$OUT/local_changes.diff"
else
    echo "Source copy without Git metadata" > "$OUT/revision.txt"
fi

python -u -m sweeps.run_followups "$OUT" 2>&1 | tee "$OUT/run.log"
echo COMPLETE > "$OUT/STATUS"
echo "Open $OUT/REPORT.md"
