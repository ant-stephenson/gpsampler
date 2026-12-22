#!/bin/bash
#SBATCH --job-name=gp8192
#SBATCH --account=math038284
#SBATCH --partition=compute
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=9
#SBATCH --mem=128G
#SBATCH --time=24:00:00
#SBATCH --output=gp8192-%j.out
#SBATCH --error=gp8192-%j.err

# From the gpsampler checkout: sbatch run_8192.sh
# Optional additional ordinary-RFF draw timings (see the notes before submitting):
# sbatch --array=0-14 --cpus-per-task=1 --mem=16G run_8192.sh --ordinary-times
set -eo pipefail
cd "${SLURM_SUBMIT_DIR:?Use sbatch}"
if [[ ! -f sweeps/run_8192.py ]]; then
    cd "${WORK:?Set WORK or submit from gpsampler}/mini-project/gpsampler"
fi
test -f sweeps/run_manuscript.py && test -f sweeps/run_followups.py && test -f sweeps/run_8192.py || {
    echo "Missing one or more experiment drivers" >&2
    exit 1
}
module load languages/python/3.8.20
source .ve38/bin/activate
set -u
export PYTHONPATH="$PWD/..:$PWD${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export MPLBACKEND=Agg PYTHONUNBUFFERED=1

BASE="$PWD/results/validation8192"
if [[ $# == 0 && -z "${SLURM_ARRAY_TASK_ID:-}" ]]; then
    OUT="$BASE/job-$SLURM_JOB_ID"
elif [[ $# == 1 && $1 == --ordinary-times ]]; then
    OUT="$BASE/ordinary-${SLURM_ARRAY_JOB_ID:?Submit with --array=0-14}/task-$SLURM_ARRAY_TASK_ID"
else
    echo 'Use sbatch run_8192.sh or see the optional array command in this script.' >&2
    exit 2
fi
mkdir -p "$(dirname "$OUT")"
mkdir "$OUT"
trap 'echo FAILED > "$OUT/STATUS"; echo "See $OUT/run.log and the Slurm logs" >&2' ERR
echo RUNNING > "$OUT/STATUS"
echo "Writing to $OUT"
cp "$0" "$OUT/submission.txt"
cp sweeps/run_manuscript.py sweeps/run_followups.py sweeps/run_8192.py "$OUT/"
sha256sum samplers/*.py sweeps/*.py bayes_validation.py maths.py > "$OUT/source.sha256"
if git rev-parse HEAD > "$OUT/revision.txt" 2>/dev/null; then
    git diff HEAD -- samplers sweeps bayes_validation.py maths.py > "$OUT/local_changes.diff"
else
    echo "Source copy without Git metadata" > "$OUT/revision.txt"
fi
python -u -m sweeps.run_8192 "$OUT" "$@" 2>&1 | tee "$OUT/run.log"
echo COMPLETE > "$OUT/STATUS"
echo "Open $OUT/REPORT.md"
