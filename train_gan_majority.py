# Stage-I majority training file

from data_handler.dataset import MainDataset
from utils.main_utils import get_config_from_file, sample_images, plot_loss, moving_average, set_seed
from models.cdcgan_models import Generator_32x32, Discriminator_32x32

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F

import argparse
from tqdm import tqdm
import os
import shutil
from pathlib import Path

def run_GAN_batch(generator, discriminator, g_optimizer, d_optimizer, adversarial_loss, hidden_dim, input_img, 
            input_lbl, n_condition_lbls, epoch_idx, batch_idx, log_file_path, device):
    generator.train()
    discriminator.train()
    batch_size = input_img.size(0)
    img_size = input_img.size(2)

    # Configure input
    real_img = input_img.to(device)
    input_lbl = input_lbl.long().to(device)
    input_lbl = F.one_hot(input_lbl, num_classes=n_condition_lbls).float()
    input_lbl = input_lbl.view(batch_size, n_condition_lbls)
   
    modified_input_labels = input_lbl.view(-1, n_condition_lbls, 1, 1).expand(-1, -1, img_size, img_size)

    # Adversarial ground truths & noise
    valid = torch.ones((batch_size, 1), dtype=real_img.dtype, device=device)
    fake = torch.zeros((batch_size, 1), dtype=real_img.dtype, device=device)
    noise = torch.randn([batch_size, hidden_dim], device=device)
    
    # Initialize the discriminator model gradient.
    discriminator.zero_grad()

    # Calculate the loss of the discriminator model on the real image.
    output, _ = discriminator(real_img, modified_input_labels)
    d_loss_real = adversarial_loss(output, valid)
    d_loss_real.backward()
    d_real = output.mean().item()

    # Generate a fake image.
    fake_img = generator(noise, input_lbl)
    
    # Calculate the loss of the discriminator model on the fake image.
    output, _ = discriminator(fake_img.detach(), modified_input_labels)
    d_loss_fake = adversarial_loss(output, fake)
    d_loss_fake.backward()
    d_fake1 = output.mean().item()
    # Update the weights of the discriminator model.
    d_loss = d_loss_real + d_loss_fake
    d_optimizer.step()

    # Initialize the generator model gradient.
    generator.zero_grad()
    # Calculate the loss of the discriminator model on the fake image.
    output, _ = discriminator(fake_img, modified_input_labels)
    # Adversarial loss.
    g_loss = adversarial_loss(output, valid)
    # Update the weights of the generator model.
    g_loss.backward()
    g_optimizer.step()
    d_fake2 = output.mean().item()

    with open(log_file_path, "a") as f:
        f.write(
            f"Train stage: adversarial "
            f"Epoch [{epoch_idx}] Batch [{batch_idx}] "
            f"D Loss: {d_loss.item():.6f} G Loss: {g_loss.item():.6f} "
            f"D(Real): {d_real:.6f} D(Fake1)/D(Fake2): {d_fake1:.6f}/{d_fake2:.6f}.\n"
        )
    
    return d_loss_fake.detach().item(), d_loss_real.detach().item(), g_loss.detach().item()


def main():
    #Config loading and param setting
    parser = argparse.ArgumentParser(description='Training and evaluation...')
    parser.add_argument('--config', '-c',
                         dest="filename",
                         metavar='FILE',
                         help='path to the config file',
                         default='')
    parser.add_argument("--seed", type=int, default=10)
    args = parser.parse_args()
    config= get_config_from_file(args)

    seed = args.seed
    set_seed(seed)

    #Device setup
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print("Device:::", device)

    #Create result directories
    output_dir = f"{config['output_dirs']}/Seed_{args.seed}"
    folders = ["log_dir", "ckpt_dir", "sample_dir"]
    for v in folders:
        os.makedirs(f"{output_dir}/{v}", exist_ok=True)

    shutil.copy(args.filename , f"{output_dir}/log_dir")
    shutil.copy (str(Path(__file__).resolve()) , f"{output_dir}/log_dir")

    #Data loading
    data = MainDataset(**config["data_params"])
    data.setup()
    train_loader = data.train_dataloader()

    #Others
    covariate_lbl_index = int(config['exp_params']['covariate_lbl_index'])
    max_lbl_value = int(config['exp_params']['count_covariate'] - 1)
    img_dim = int(config['exp_params']['img_dim'])

    #For GAN i.e. M_y(X)
    log_file_path= f"{output_dir}/log_dir/train_log.txt"
    hidden_dim = config['exp_params']['latent_dim']
    n_epochs = config['exp_params']['n_epochs']
    adversarial_loss = nn.BCELoss().to(device)

    n_condition_lbls = config['exp_params']['count_covariate']
    n_channels = config['data_params']['n_channels']
    if img_dim == 32:
        generator = Generator_32x32(hidden_dim, n_condition_lbls, img_channels=n_channels).to(device)
        discriminator = Discriminator_32x32(in_channels=n_channels+n_condition_lbls, img_channels=n_channels).to(device)
    elif img_dim == 64:
        pass
        # Adjust per need
        # generator = Generator_64x64(hidden_dim,n_condition_lbls).to(device)
        # discriminator = Discriminator_64x64(in_channels=n_channels+n_condition_lbls).to(device)
    
    optimizer_G = optim.AdamW(generator.parameters(), lr=config['exp_params']['lr_gen_model'], betas=(0.5, 0.999))
    optimizer_D = optim.AdamW(discriminator.parameters(), lr=config['exp_params']['lr_gen_model'], betas=(0.5, 0.999))

    all_generator_losses = []
    all_discriminator_losses_fake = []
    all_discriminator_losses_real = []

    for ep_id in range(n_epochs):
        print(f"Epoch {ep_id} ongoing...")
        for bid, (real_img, real_lbls) in enumerate(tqdm(train_loader)):
            input_lbls = real_lbls[covariate_lbl_index]
            d_loss_fake, d_loss_real, g_loss = run_GAN_batch(generator, discriminator, optimizer_G, optimizer_D,
                    adversarial_loss, hidden_dim, real_img, input_lbls, n_condition_lbls, ep_id, bid, 
                    log_file_path, device)
            all_generator_losses.append(g_loss)
            all_discriminator_losses_fake.append(d_loss_fake)
            all_discriminator_losses_real.append(d_loss_real)
        plot_loss(moving_average(all_generator_losses), "Steps", "Gen Loss", "Generator Losses Per Train Step", f"{output_dir}/log_dir/gen_loss.png")
        plot_loss(moving_average(all_discriminator_losses_fake), "Steps", "Discriminator Loss-Fake", "Discriminator Loss-Fake Per Train Step", f"{output_dir}/log_dir/discr_fake_loss.png")
        plot_loss(moving_average(all_discriminator_losses_real), "Steps", "Discriminator Loss-Real", "Discriminator Loss-Real Per Train Step", f"{output_dir}/log_dir/discr_real_loss.png")

        if ep_id%2==0:
            sample_images("sequential_single", 0, max_lbl_value, 100, config['exp_params']['latent_dim'], 
                        generator, ep_id, f"{output_dir}/sample_dir", device)
            torch.save({
                    'generator_state_dict': generator.state_dict(),
                    'discriminator_state_dict': discriminator.state_dict(),
                    'optimizer_G_state_dict': optimizer_G.state_dict(),
                    'optimizer_D_state_dict': optimizer_D.state_dict(),
                    'epoch': ep_id,
                }, f"{output_dir}/ckpt_dir/gan_checkpoint_{ep_id}.pth")
    
    torch.save({
            'generator_state_dict': generator.state_dict(),
            'discriminator_state_dict': discriminator.state_dict(),
            'optimizer_G_state_dict': optimizer_G.state_dict(),
            'optimizer_D_state_dict': optimizer_D.state_dict(),
            'epoch': ep_id,
        }, f"{output_dir}/ckpt_dir/gan_checkpoint_last.pth")

if __name__ == "__main__":
    main()