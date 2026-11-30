#!/bin/sh
#SBATCH --job-name student
#SBATCH --error sbatch/error.e%j
#SBATCH --output sbatch/out.o%j
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task 1
#SBATCH --mem=32000
#SBATCH --partition shared-gpu,public-gpu,private-kalousis-gpu,private-cui-gpu

#SBATCH --time 12:00:00

# Distillation: trains a student on the pairs of generate_pairs.py (run_generate_pairs.sh), see train_student.py.
# Submit from the repo root: `mkdir -p sbatch && sbatch run_train_student.sh`. Checkpoints in the wandb run directory:
# best_run_fcd_nfe<K>_ema.pt for each EVAL_NFE, best_run_fcd_ema.pt for SELECT_NFE (main.py --work_type sample
# --denoiser_dir <run>/files/ --input state --nfe K, with the teacher's --dirichlet_scale and --schedule, and
# sampling.id = EVAL_SAMPLER in config/<dataset>.yaml).

DATA_DIR="./distill/qm9_quantile_map_sufficient_cosine_scale3_T128"
INIT="teacher"                 # teacher (its weights, input layer mapped) or scratch
STUDENT_INPUT="state"          # state (sees x_0) or sufficient (blind at t = 0)
EPOCHS="50"
BATCH_SIZE="256"
LR="1e-4"
SYNTHETIC="0.5"                # fraction of synthetic states (conditional quantile path x_0 -> x_1)
INVALID="drop"                 # drop, keep or correct
DROP_DUPLICATES="false"
DATA_WEIGHT="0"                # weight of the denoising loss on the training set
EVAL_SAMPLER="sid"    # quantile_map or sid (multistep consistency sampling): evaluation and checkpoint selection
EVAL_NFE="1 2 4 8"
SELECT_NFE="4"
WANDB="on"

srun apptainer exec --nv graph2.sif python3 ./train_student.py \
    --data_dir "${DATA_DIR}" \
    --init "${INIT}" \
    --student_input "${STUDENT_INPUT}" \
    --epochs "${EPOCHS}" \
    --batch_size "${BATCH_SIZE}" \
    --lr "${LR}" \
    --synthetic "${SYNTHETIC}" \
    --invalid "${INVALID}" \
    $( [ "${DROP_DUPLICATES}" = "true" ] && echo --drop_duplicates ) \
    --data_weight "${DATA_WEIGHT}" \
    --eval_sampler "${EVAL_SAMPLER}" \
    --eval_nfe ${EVAL_NFE} \
    --select_nfe "${SELECT_NFE}" \
    --wandb "${WANDB}"
