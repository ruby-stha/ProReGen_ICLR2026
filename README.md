# ProReGen_ICLR2026

This repository provides the official PyTorch implementation of the paper <b>[ProReGen: Progressive Residual Generation under Attribute Correlations](https://openreview.net/pdf?id=2LzYaW032Q).</b>

## Installation

### Prerequisites

- [Anaconda](https://www.anaconda.com/products/distribution) or [Miniconda](https://docs.conda.io/en/latest/miniconda.html)
- CUDA-compatible GPU (recommended)

### Setup Environment

Create a new conda environment with all required dependencies using our exported environment file **environment_proregen.yml**:

```bash
conda env create -f environment_proregen.yml
```

Activate the environment:

```bash
conda activate <env>
```

## Datasets

1. Colored-MNIST
2. MNIST-Correlation
3. Corrupted-CIFAR10
4. CelebA

Datasets can be downloaded from the link [here](https://drive.google.com/drive/folders/1AYOXCVsZHBOmZNHVgaYBtmaGdh0UoU_0?usp=sharing).


## Configs

We provide configuration files including the hyperparameters and model parameters--documented with inline comments explaining key choices and listing potential alternatives where relevant--required for training or generation in **/sample_configs** folder for each dataset. 


## Training

We present the training commands for label predictor $x_2 = \hat{m}(x_1)$, conditional-VAE (naive, re-weighted, ProReGen-VAE), and conditional-GAN (naive, re-weighted, ProReGen-GAN) considering example of Colored-MNIST dataset below. Please note that we use **train_gan_naive_high_dim.py** and **train_cvae_naive_high_dim.py** files for naive/re-weighted conditional-GAN and -VAE model training respectively of MNIST-Correlation dataset.

<!-- ![Figure 1: Illustration of the proposed model.](assets/model_illustration.png)
*Figure 1: Illustration of ProReGen-VAE (left) and ProReGen-GAN (right).* -->

### I. Label Prediction Model, $x_2 = \hat{m}(x_1)$
```bash
python train_lbl_net.py --config sample_configs/label_predictor.yaml
```

### II. Conditional Variational Autoencoder (cVAE)

**Naive and Re-weighted Model Training:**

_Set data_params.reweight to True naive_train.yaml for re-weighted model training._
```bash
python train_cvae_naive_or_majority.py --config sample_configs/vae/colored_mnist/naive_train.yaml
```

**ProReGen-VAE:**

***Stage-I / Majority Training:***
```bash
python train_cvae_naive_or_majority.py --config sample_configs/vae/colored_mnist/ours_majority_train.yaml
```

***Stage-II / Minority Training:***
```bash
python train_cvae_minority_enc_dec_expansion.py --config sample_configs/vae/colored_mnist/ours_minority_train.yaml
```

### III. Conditional Generative Adversarial Network (cGAN)

**Naive and Re-weighted Model Training:**

_Set data_params.reweight to True in naive_train.yaml for re-weighted model training._
```bash
python train_gan_naive.py --config sample_configs/gan/colored_mnist/naive_train.yaml
```

**ProReGen-GAN:**

***Stage-I / Majority Training:***
```bash
python train_gan_majority.py --config sample_configs/gan/colored_mnist/ours_majority_train.yaml
```

***Stage-II / Minority Training:***
```bash
python train_gan_minority_from_generator_discr_expansion.py --config sample_configs/gan/colored_mnist/ours_minority_train.yaml
```


### IV. Ablation: Single-Stage Training of Majority and Minority
```bash
python ablation_non_two_stage.py --config sample_configs/gan/colored_mnist/ablation.yaml
```

## Generation

### Naive or Re-weighted Model

**Conditional Generative Adversarial Network (cGAN):**
```bash
python generate_gan_baseline_25k.py
    --config sample_configs/gan/colored_mnist/naive_generate.yaml
    --out_dir #enter directory you would want your generations to be saved in
    --ckpts #checkpoint location
    --per_subgroup 250
```

**Conditional Variational Autoencoder (cVAE):**
```bash
python generate_vae_baseline_25k.py --config sample_configs/vae/colored_mnist/naive_generate.yaml
```

### ProReGen (Our Model)
We generate both majority and minority generations together with the following command:
```bash
python generate_data_ours.py --config sample_configs/gan/colored_mnist/ours_generate.yaml
```


## Evaluation

1. Colored-MNIST: **evaluation/metric_scripts/cmnist**
- Config to be used for success_rate_check.sh: evaluation/classification/cls_check_config_cmnist.yaml
2. MNIST-Correlation and Corrupted-CIFAR10: **evaluation/metric_scripts/other_ds**
- Config to be used for success_rate_check.sh:
    - MNIST-Correlation: evaluation/classification/cls_check_config_mnist_zigzag.yaml
    - Corrupted-CIFAR10: evaluation/classification/cls_check_config_cifar.yaml


## Oracle Creation

```bash
python train_oracle_or_classifier.py --config sample_configs/oracle/train.yaml
python test_oracle_or_classifier.py --config sample_configs/oracle/test.yaml
```

The trained oracles for the datasets can be downloaded from the link [here](https://drive.google.com/drive/folders/17jHuxTpiPsv-j2IELt8EV59KuXt3GSZy?usp=sharing).