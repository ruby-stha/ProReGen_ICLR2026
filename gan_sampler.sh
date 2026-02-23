#!/bin/bash

CONFIGS=(
  "sample_configs/gan/colored_mnist/naive_generate.yaml" #sample config for cmnist
)

OUT_DIRS=(
  # add output dir here
)

CKPTS=(
  #add ckpt here
)

CUDA_DEVICE=4

for i in "${!CONFIGS[@]}"; do
  CONFIG_PATH="${CONFIGS[$i]}"
  OUT_DIR="${OUT_DIRS[$i]}"
  CKPT="${CKPTS[$i]}"

  echo "Running generation with config: $CONFIG_PATH"
  CUDA_VISIBLE_DEVICES=$CUDA_DEVICE python3 generate_gan_baseline_25k.py \
    --config "$CONFIG_PATH" \
    --out_dir "$OUT_DIR" \
    --ckpts "$CKPT" \
    --per_subgroup 250
done
