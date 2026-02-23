#!/bin/bash

source /home/rs9466/miniconda310/etc/profile.d/conda.sh
conda activate py310

python evaluation/post_generation_check/other_ds/prdc_check.py -dp \
/mnist_zz/vae/minority/bal/Seed_20/gens/images \
#include other paths similarly
