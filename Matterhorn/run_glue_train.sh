# coding=utf-8
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

# Train the W1A4 dead-zone QNN with knowledge distillation (T = 16, i.e. 4-bit activations).
# Usage: bash run_glue_train.sh <TASK> <K> [STUDENT_INIT]
#   K:            dead-zone radius used during training (0 or 1)
#   STUDENT_INIT: checkpoint to initialize the student from (default: the teacher).
#                 Our released checkpoints were trained in several rounds, each
#                 initialized from the previous round's kd_joint checkpoint.

TASK_NAME=$1
K=${2:-0}
GLUE_DIR=../GLUE-baselines/glue_data/${TASK_NAME}
TEACHER_MODEL_DIR=models/${TASK_NAME}
STUDENT_MODEL_DIR=${3:-models/${TASK_NAME}}
VOCAB_DIR=models/${TASK_NAME}
OUTPUT_DIR=./outputs
JOB_ID=train_w1a4_k${K}

python quant_task_distill_glue_aaai27_w1a4.py \
    --data_dir ${GLUE_DIR} \
    --job_id ${JOB_ID} \
    --warmup_proportion 0.1 \
    --eval_step 100 \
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
    --clip_lr 1e-4 \
    --weight_decay 0.01 \
    --learnable_scaling \
    --distill_rep \
    --dead_zone_k ${K} \
    --aug_train
