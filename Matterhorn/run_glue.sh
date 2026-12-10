# coding=utf-8
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

# Evaluate a released Matterhorn checkpoint as an M-TTFS SNN on a GLUE dev set.
# Usage: bash run_glue.sh <TASK> <K>
#   TASK: SST-2 | MRPC | STS-B | RTE | QNLI | MNLI | QQP
#   K:    dead-zone radius, 0 (lossless M-TTFS) or 1 (Matterhorn k=1)
# Example: bash run_glue.sh SST-2 0

TASK_NAME=$1
K=${2:-0}
GLUE_DIR=../GLUE-baselines/glue_data/${TASK_NAME}
TEACHER_MODEL_DIR=models/${TASK_NAME}
STUDENT_MODEL_DIR=checkpoints/${TASK_NAME}/k${K}
VOCAB_DIR=models/${TASK_NAME}
OUTPUT_DIR=./outputs
JOB_ID=eval_mttfs_k${K}

python quant_task_distill_glue_aaai27_ttfs.py \
    --data_dir ${GLUE_DIR} \
    --job_id ${JOB_ID} \
    --ACT2FN relu \
    --output_dir ${OUTPUT_DIR}/${TASK_NAME}/${JOB_ID} \
    --task_name ${TASK_NAME} \
    --teacher_model ${TEACHER_MODEL_DIR} \
    --student_model ${STUDENT_MODEL_DIR} \
    --vocab_dir ${VOCAB_DIR} \
    --weight_bits 1 \
    --weight_quant_method bwn \
    --input_bits 4 \
    --input_quant_method elastic \
    --learnable_scaling \
    --distill_rep \
    --dead_zone_k ${K} \
    --do_eval
