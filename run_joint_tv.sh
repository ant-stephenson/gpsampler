#!/bin/bash
#SBATCH --job-name=gp_joint_tv
#SBATCH --account=math038284
#SBATCH --partition=compute
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=48G
#SBATCH --time=24:00:00
#SBATCH --output=gp_joint_tv-%j.out
#SBATCH --error=gp_joint_tv-%j.err

# Submit from the gpsampler checkout with: sbatch run_joint_tv.sh
set -eo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit this job from gpsampler using sbatch}"
if [[ ! -f sweeps/joint_tv.py ]]; then
    echo "Submit from the gpsampler checkout containing sweeps/joint_tv.py." >&2
    exit 1
fi
module load languages/python/3.8.20
source .ve38/bin/activate
set -u
export PYTHONPATH="$PWD/..:$PWD${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export MPLBACKEND=Agg PYTHONUNBUFFERED=1

mkdir -p results/joint_tv
OUT="$PWD/results/joint_tv/job-$SLURM_JOB_ID"
mkdir "$OUT"
echo "Results in $OUT"
trap 'echo FAILED > "$OUT/STATUS"; echo "Job failed. See $OUT/run.log and the Slurm logs." >&2' ERR
echo RUNNING > "$OUT/STATUS"
cp "$0" "$OUT/submission.txt"
cp sweeps/joint_tv.py "$OUT/joint_tv.py"
if git rev-parse HEAD > "$OUT/revision.txt" 2>/dev/null; then
    git diff HEAD -- samplers sweeps bayes_validation.py > "$OUT/local_changes.diff"
else
    echo "Source copy without Git metadata" > "$OUT/revision.txt"
fi
sha256sum samplers/*.py sweeps/*.py bayes_validation.py > "$OUT/source.sha256"

python -u -m sweeps.joint_tv "$OUT" 2>&1 | tee "$OUT/run.log"
echo COMPLETE > "$OUT/STATUS"
echo "Results and index: $OUT/REPORT.md"
