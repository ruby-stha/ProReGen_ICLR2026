#!/bin/bash

source /home/rs9466/miniconda310/etc/profile.d/conda.sh
conda activate py310

python evaluation/post_generation_check/cmnist/classification_result_check.py -c \
evaluation/classification/cls_check_config_cmnist.yaml -dp \
/scratch/rs9466/PRJDML/FINAL_RUNS/cmnist/cdcgan/minority/1/Seed_25/generations_31_/images
# /cmnist/vae/minority/bal/Seed_20/gens/images \
#include other paths similarly