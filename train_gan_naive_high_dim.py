# This naive training file is used for MNIST-Zigzag, where we have high dimensional variable
# i.e. x1={even, odd}, x2={presence/absence of zigzag, four coordinates representing end points of zigzag}

import argparse
import os
from tqdm import tqdm
import shutil
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F

from data_handler.dataset import MainDataset
from utils.main_utils import get_config_from_file, sample_images_onehot, plot_loss, moving_average, set_seed

from models.cdcgan_models import (
    Generator_32x32_naive, Discriminator_32x32_naive
)


def run_GAN_batch_onehot(
    generator, discriminator, g_optimizer, d_optimizer, adversarial_loss,
    hidden_dim, real_img, cond_vec, epoch_idx, batch_idx,
    log_file_path, other_info, device
):
    """
    cond_vec: [B, n_condition_lbls]  one-hot condition vector (digit one-hot + color one-hot)
    """
    generator.train()
    discriminator.train()

    B, _, H, W = real_img.size()
    real_img = real_img.to(device)
    
    cond_vec = cond_vec.to(device)                       # [B, n_cond]     contains both label information
    other_info = other_info.to(device)
    cond_vec = torch.cat((cond_vec, other_info), dim=1).to(device)
    cond_map = cond_vec.view(B, cond_vec.shape[1], 1, 1).expand(-1, -1, H, W)

    valid = torch.ones((B, 1), dtype=real_img.dtype, device=device)
    fake = torch.zeros((B, 1), dtype=real_img.dtype, device=device)

    z = torch.randn([B, hidden_dim], device=device)

    # --------------------
    # 1) discriminator update
    # --------------------
    discriminator.zero_grad()
    real_with_cond = torch.cat([real_img, cond_map], dim=1)
    out_real = discriminator(real_with_cond)
    d_loss_real = adversarial_loss(out_real, valid)
    d_loss_real.backward()

    fake_img = generator(z, cond_vec)
    fake_with_cond = torch.cat([fake_img, cond_map], dim=1)
    out_fake = discriminator(fake_with_cond.detach())
    d_loss_fake = adversarial_loss(out_fake, fake)
    d_loss_fake.backward()

    d_loss = d_loss_real + d_loss_fake
    d_optimizer.step()

    # --------------------
    # 2) generator update
    # --------------------
    generator.zero_grad()
    out_fake_for_g = discriminator(fake_with_cond)
    g_loss = adversarial_loss(out_fake_for_g, valid)
    g_loss.backward()
    g_optimizer.step()

    with open(log_file_path, "a") as f:
        f.write(
            f"[naive-onehot] Epoch {epoch_idx} Batch {batch_idx} "
            f"D: {d_loss.item():.6f} (real {out_real.mean().item():.3f} / fake {out_fake.mean().item():.3f}) "
            f"G: {g_loss.item():.6f}\n"
        )
    return d_loss_fake.item(), d_loss_real.item(), g_loss.item()


def main():
    parser = argparse.ArgumentParser(description="Naive GAN (digit+color, one-hot) training")
    parser.add_argument("--config", "-c", dest="filename", metavar="FILE", required=True,
                        help="path to the config file")
    parser.add_argument("--seed", type=int, default=10)
    args = parser.parse_args()
    config = get_config_from_file(args)

    seed = args.seed
    set_seed(seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Device:", device)

    data = MainDataset(**config["data_params"])
    data.setup()
    reweight = bool(config["data_params"].get("reweight", False))

    # === label setting ===
    covariate_lbl_index = int(config["exp_params"]["covariate_lbl_index"])  # e.g. digit index（usually=0）
    treatment_lbl_index = int(config["exp_params"]["treatment_lbl_index"])  # e.g. color index（usually=1）
    count_covariate = int(config["exp_params"]["count_covariate"])
    count_treatment = int(config["exp_params"]["count_treatment"])

    img_dim = int(config["exp_params"]["img_dim"])     
    hidden_dim = int(config["exp_params"]["latent_dim"])                     
    n_epochs = int(config["exp_params"]["n_epochs"])
    addn_info_dims = config["exp_params"].get("addn_info_dims", 0)

    # condition channel number = digit one-hot + color one-hot
    n_condition_lbls = count_covariate + count_treatment
    n_img_channels = config["data_params"]["n_channels"]
    dataset_name = config["data_params"]["dataset_name"]
    send_normalized_info = bool(config["data_params"].get("send_normalized_info", False))
    train_loader = data.train_dataloader(reweight=reweight, count_per_lbl=count_covariate)

    # === log and sample output ===
    output_dir = f"{config['output_dirs']}/Seed_{args.seed}"
    folders = ["log_dir", "ckpt_dir", "sample_dir"]
    for v in folders:
        os.makedirs(f"{output_dir}/{v}", exist_ok=True)
    
    log_file_path = f"{output_dir}/log_dir/train_log_naive.txt"
    shutil.copy(args.filename , f"{output_dir}/log_dir")
    shutil.copy (str(Path(__file__).resolve()) , f"{output_dir}/log_dir")

    # === initialize G/D ===
    if img_dim == 32:
        generator = Generator_32x32_naive(hidden_dim, n_condition_lbls+addn_info_dims, img_channels=n_img_channels).to(device)
        discriminator = Discriminator_32x32_naive(in_channels=n_img_channels + n_condition_lbls + addn_info_dims).to(device)
    elif img_dim == 64:
        # Add Later
        pass
    else:
        raise ValueError(f"Unsupported img_dim={img_dim}")

    adversarial_loss = nn.BCELoss().to(device)
    optimizer_G = optim.AdamW(generator.parameters(),
                              lr=config["exp_params"]["lr_gen_model"], betas=(0.5, 0.999))
    optimizer_D = optim.AdamW(discriminator.parameters(),
                              lr=config["exp_params"]["lr_gen_model"], betas=(0.5, 0.999))

    # === train ===
    all_generator_losses = []
    all_discriminator_losses_fake = []
    all_discriminator_losses_real = []
    other_info = None
    for ep in range(n_epochs):
        print(f"Epoch {ep} ongoing...")
        for bid, (real_img, real_labels) in enumerate(tqdm(train_loader)):
            if send_normalized_info:
                normalized_real_lbls = real_labels[0]
                unnormalized_real_lbls = real_labels[1]
            else:
                normalized_real_lbls = real_labels
                unnormalized_real_lbls = real_labels
            if addn_info_dims > 0:
                other_info = normalized_real_lbls[-1]

            covariate = unnormalized_real_lbls[covariate_lbl_index].long().to(device)  # e.g. digit
            treatment = unnormalized_real_lbls[treatment_lbl_index].long().to(device)  # e.g. color

            cov_onehot = F.one_hot(covariate, num_classes=count_covariate).float()
            trt_onehot = F.one_hot(treatment, num_classes=count_treatment).float()
            cond_vec = torch.cat([cov_onehot, trt_onehot], dim=1)         # [B, n_condition_lbls]

            d_loss_real, d_loss_fake, g_loss = run_GAN_batch_onehot(
                generator, discriminator, optimizer_G, optimizer_D, adversarial_loss,
                hidden_dim, real_img, cond_vec, ep, bid, log_file_path, other_info, device
            )
            all_generator_losses.append(g_loss)
            all_discriminator_losses_fake.append(d_loss_fake)
            all_discriminator_losses_real.append(d_loss_real)
        plot_loss(moving_average(all_generator_losses), "Steps", "Gen Loss", "Generator Losses Per Train Step", f"{output_dir}/log_dir/gen_loss.png")
        plot_loss(moving_average(all_discriminator_losses_fake), "Steps", "Discriminator Loss-Fake", "Discriminator Loss-Fake Per Train Step", f"{output_dir}/log_dir/discr_fake_loss.png")
        plot_loss(moving_average(all_discriminator_losses_real), "Steps", "Discriminator Loss-Real", "Discriminator Loss-Real Per Train Step", f"{output_dir}/log_dir/discr_real_loss.png")
        if ep % 2 == 0:
            sample_images_onehot(
                count_covariate=count_covariate,
                count_treatment=count_treatment,
                latent_dim=hidden_dim,
                generator=generator,
                epochs_done=ep,
                sample_dir=f"{output_dir}/sample_dir",
                device=device,
                dataset_name=dataset_name,
                addn_info_dim=addn_info_dims,
                generate_count=10
            )
            torch.save({
                "generator_state_dict": generator.state_dict(),
                "discriminator_state_dict": discriminator.state_dict(),
                "optimizer_G_state_dict": optimizer_G.state_dict(),
                "optimizer_D_state_dict": optimizer_D.state_dict(),
                "epoch": ep,
            }, f"{output_dir}/ckpt_dir/gan_naive_checkpoint_{ep}.pth")

    torch.save({
        "generator_state_dict": generator.state_dict(),
        "discriminator_state_dict": discriminator.state_dict(),
        "optimizer_G_state_dict": optimizer_G.state_dict(),
        "optimizer_D_state_dict": optimizer_D.state_dict(),
        "epoch": ep,
    }, f"{output_dir}/ckpt_dir/gan_naive_checkpoint_last.pth")


if __name__ == "__main__":
    main()
