#This is generator-and-discriminator-expanded version for Stage-II minority training.

from data_handler.dataset import MainDataset
from utils.main_utils import get_config_from_file, visualize_grids, set_seed, plot_loss, moving_average, process_tres, visualize_grids_by_lbl
from models.cdcgan_models import Generator_32x32, Discriminator_32x32
from models.label_nets import LabelPredictor
import argparse
import torch.nn as nn
import torch.nn.functional as F
import torch
from tqdm import tqdm
import torch.optim as optim
import os
import shutil
import sys


def evaluate(val_loader, generator, label_prediction_model, covariate_lbl_index, treatment_lbl_index, 
            count_covariate, count_treatment, save_dir, ep_id, hidden_dim, device, return_extra_tres):
    batch = next(iter(val_loader))
    (real_img, real_lbls) = batch
    batch_size = real_img.shape[0]
    real_img = real_img.to(device)

    generator.eval()
    label_prediction_model.eval()
    
    covariate_lbls = real_lbls[covariate_lbl_index].long().to(device) #digit
    treatment_lbls = real_lbls[treatment_lbl_index].long().to(device) #color

    with torch.no_grad():
        one_hot_covariate_lbls = F.one_hot(covariate_lbls, num_classes=count_covariate).long().float().to(device)
        one_hot_treatment_lbls = F.one_hot(treatment_lbls, num_classes=count_treatment).long().float().to(device)
        residual_treatment = one_hot_treatment_lbls - F.softmax(label_prediction_model(one_hot_covariate_lbls), dim=1).detach()

        if return_extra_tres:
            other_info = real_lbls[-1].to(device)
            residual_treatment = process_tres(residual_treatment, other_info, real_img.shape[2], real_img.shape[3])
       
        noise = torch.randn([batch_size, hidden_dim], device=device)
        gen_minority_img = generator(noise, one_hot_covariate_lbls, "minority", residual_treatment)
    
        display_sample = gen_minority_img.detach()
        visualize_grids([display_sample, real_img], ["Y_min", "Real_min"],f"{save_dir}/grid_img_epoch{ep_id}.png")        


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
    output_dir = f"{config['output_dirs']}/Seed_{seed}"
    folders = ["log_dir", "ckpt_dir", "gen_dir_train", "expansion_discr_output_train", "gen_dir_val", "residual_effect_added", "discr_op_real_fake"]
    for v in folders:
        os.makedirs(f"{output_dir}/{v}", exist_ok=True)
    #Save necessary files for future reference
    shutil.copy("models/cdcgan_models.py", f"{output_dir}/log_dir")
    shutil.copytree("data_handler", f"{output_dir}/data_handler", dirs_exist_ok=True)
    shutil.copy(os.path.abspath(sys.argv[0]), f"{output_dir}/log_dir")
    shutil.copy(args.filename , f"{output_dir}/log_dir")

    #Data loading
    data = MainDataset(**config["data_params"])
    data.setup()
    train_loader = data.train_dataloader()
    val_loader = data.val_dataloader()
    dataset_name = config['data_params']['dataset_name']

    #Others
    covariate_lbl_index = int(config['exp_params']['covariate_lbl_index'])
    treatment_lbl_index = int(config['exp_params']['treatment_lbl_index'])
    count_covariate = int(config['exp_params']['count_covariate'])
    count_treatment = int(config['exp_params']['count_treatment'])
    img_dim = int(config['exp_params']['img_dim'])
    sample_display_style = str(config['exp_params'].get('sample_display_style', 'visualize_general'))
    
    #For GAN
    n_condition_lbls = count_covariate #to condition on covariate x1, e.g. digit in CMNIST
    hidden_dim = config['exp_params']['latent_dim']
    minority_approach = config['exp_params']['minority_approach']
    t_res_dim = config['exp_params']['t_res_dim']
    n_channels = config['data_params']['n_channels']
    return_extra_tres = bool(config['data_params'].get('return_extra_tres', False))
    if img_dim == 32:
        generator = Generator_32x32(hidden_dim, n_condition_lbls, minority_approach=minority_approach,
                        t_res_dim=t_res_dim, img_channels=n_channels, dataset=dataset_name).to(device)
        discriminator = Discriminator_32x32(in_channels=config['data_params']['n_channels']+n_condition_lbls,
                        minority_approach=minority_approach,
                        dataset=dataset_name,
                        t_res_dim=t_res_dim, img_channels=n_channels).to(device)
    elif img_dim == 64:
        pass

    #For label network: covariate to treatment
    label_prediction_model = LabelPredictor(count_covariate=count_covariate, 
                                                count_treatment=count_treatment).to(device)
    
    #Loading checkpoints
    GAN_checkpoint = torch.load(config['majority_ckpts']['GAN'], map_location=device)
    lbl_net_checkpoint = torch.load(config['majority_ckpts']['lbl_net'], map_location=device)
    label_prediction_model.load_state_dict(lbl_net_checkpoint['lbl_net'])
    label_prediction_model.eval()

    generator.load_state_dict(GAN_checkpoint['generator_state_dict'], strict=False)
    generator.eval()
    discriminator.load_state_dict(GAN_checkpoint['discriminator_state_dict'], strict=False)
    discriminator.eval()

    for name, param in generator.named_parameters():
        if not name.startswith("net."):
            param.requires_grad = False
    for name, param in discriminator.named_parameters():
        if not name.startswith("net."):
            param.requires_grad = False

    n_epochs = config['exp_params']['n_epochs']
    adversarial_loss = nn.BCELoss().to(device)

    optimizer_G = optim.AdamW(generator.net.parameters(), lr=config['exp_params']['lr_gen_model'], betas=(0.5, 0.999))
    optimizer_D = optim.AdamW(discriminator.net.parameters(), lr=config['exp_params']['lr_gen_model'], betas=(0.5, 0.999))

    
    all_generator_losses = []
    all_discriminator_losses_fake = []
    all_discriminator_losses_real = []

    for ep_id in range(n_epochs):
        print(f"Epoch {ep_id} ongoing...")
        generator.net.train()
        discriminator.net.train()
        for (real_img, real_lbls) in tqdm(train_loader):
            batch_size = real_img.shape[0]
            real_img = real_img.to(device)
            
            covariate_lbls = real_lbls[covariate_lbl_index].long().to(device) #e.g. digit
            treatment_lbls = real_lbls[treatment_lbl_index].long().to(device) #e.g. color

            one_hot_covariate_lbls = F.one_hot(covariate_lbls, num_classes=count_covariate).float().to(device)
            one_hot_treatment_lbls = F.one_hot(treatment_lbls, num_classes=count_treatment).float().to(device)

            modified_input_labels = one_hot_covariate_lbls.view(-1, count_covariate, 1, 1).expand(-1, -1, img_dim, img_dim)

            # Adversarial ground truths & noise
            valid = torch.ones((batch_size, 1), dtype=real_img.dtype, device=device)
            fake = torch.zeros((batch_size, 1), dtype=real_img.dtype, device=device)

            with torch.no_grad():
                residual_treatment = one_hot_treatment_lbls - F.softmax(label_prediction_model(one_hot_covariate_lbls), dim=1).detach()
                if return_extra_tres:
                    other_info = real_lbls[-1].to(device)
                    residual_treatment = process_tres(residual_treatment, other_info, real_img.shape[2], real_img.shape[3])
                noise = torch.randn([batch_size, hidden_dim], device=device)
                gen_majority_img = generator(noise, one_hot_covariate_lbls)
                gen_majority_img = gen_majority_img.detach()
            gen_minority_img = generator(noise, one_hot_covariate_lbls, "minority", residual_treatment)

            discriminator.zero_grad()

            output, expansion_discr_real = discriminator(real_img, modified_input_labels, "minority", residual_treatment)
            d_loss_real = adversarial_loss(output, valid)
            d_loss_real.backward()

            output, expansion_discr_fake = discriminator(gen_minority_img.detach(), modified_input_labels,  "minority", residual_treatment)
            d_loss_fake = adversarial_loss(output, fake)
            d_loss_fake.backward()
            
            # Updating the weights of the discriminator model
            d_loss = d_loss_real + d_loss_fake
            optimizer_D.step()

            generator.zero_grad()
            output, _ = discriminator(gen_minority_img, modified_input_labels,  "minority", residual_treatment)
            g_loss = adversarial_loss(output, valid)

            # Updating the weights of the generator model.
            g_loss.backward()
            optimizer_G.step()

            all_generator_losses.append(g_loss.item())
            all_discriminator_losses_fake.append(d_loss_fake.item())
            all_discriminator_losses_real.append(d_loss_real.item())

            display_sample = gen_minority_img.detach()

        if sample_display_style == "visualize_general":
            visualize_grids([gen_majority_img, display_sample, real_img], ["Y_maj", "Y_min", "Real_min"], f"{output_dir}/gen_dir_train/grid_img_epoch{ep_id}.png")
            visualize_grids([expansion_discr_real.detach(), expansion_discr_fake.detach()], ["expansion_discr_real", "expansion_discr_fake"], f"{output_dir}/expansion_discr_output_train/grid_img_epoch{ep_id}.png")
        else: #by label
            visualize_grids_by_lbl([gen_majority_img, display_sample, real_img], ["Y_maj", "Y_min", "Real_min"], f"{output_dir}/gen_dir_train/grid_img_epoch{ep_id}.png", treatment_lbls)
            visualize_grids_by_lbl([expansion_discr_real.detach(), expansion_discr_fake.detach()], ["expansion_discr_real", "expansion_discr_fake"], f"{output_dir}/expansion_discr_output_train/grid_img_epoch{ep_id}.png", treatment_lbls)

        evaluate(val_loader, generator, label_prediction_model, covariate_lbl_index, treatment_lbl_index, 
                count_covariate, count_treatment, f"{output_dir}/gen_dir_val", ep_id, hidden_dim, device,
                return_extra_tres)
        
        torch.save({
                    'modifier_network_generator_state_dict': generator.state_dict(),
                    'modifier_network_discriminator_state_dict': discriminator.state_dict(),
                    'optimizer_G_state_dict': optimizer_G.state_dict(),
                    'optimizer_D_state_dict': optimizer_D.state_dict(),
                    'epoch': ep_id,
                }, f"{output_dir}/ckpt_dir/modifier_network_checkpoint_{ep_id}.pth")

    plot_loss(moving_average(all_generator_losses), "Steps", "Gen Loss", "Generator Losses Per Train Step", f"{output_dir}/log_dir/gen_loss.png")
    plot_loss(moving_average(all_discriminator_losses_fake), "Steps", "Discriminator Loss-Fake", "Discriminator Loss-Fake Per Train Step", f"{output_dir}/log_dir/discr_fake_loss.png")
    plot_loss(moving_average(all_discriminator_losses_real), "Steps", "Discriminator Loss-Real", "Discriminator Loss-Real Per Train Step", f"{output_dir}/log_dir/discr_real_loss.png")


    
if __name__ == "__main__":
    main()