#This is generator-and-discriminator-expanded version.

from data_handler.dataset import MainDataset
from utils.main_utils import get_config_from_file, visualize_grids, set_seed, plot_loss, moving_average, process_tres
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

def freeze_unfreeze(optimizer, requires_grad=False):
    for param_group in optimizer.param_groups:
        for p in param_group['params']:
            p.requires_grad = requires_grad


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
        

def weighted_loss(adversarial_loss, sample_weights, output, target, device):
    sample_weights = sample_weights.cuda()
    per_sample_loss = adversarial_loss(output, target)
    denominator = 1 if sample_weights.sum() == 0 else sample_weights.sum()
    loss = (per_sample_loss * sample_weights.unsqueeze(1)).sum() / denominator
    return loss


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
    folders = ["log_dir", "ckpt_dir", "gen_dir_train", "expansion_discr_output_train", "gen_dir_val"]
    for v in folders:
        os.makedirs(f"{output_dir}/{v}", exist_ok=True)
        #Save necessary files for future reference
    shutil.copy("models/cdcgan.py", f"{output_dir}/log_dir")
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
    
    #For GAN
    n_condition_lbls = count_covariate #to condition on covariate X, e.g. digit in CMNIST
    hidden_dim = config['exp_params']['latent_dim']
    minority_approach = config['exp_params']['minority_approach']
    t_res_dim = config['exp_params']['t_res_dim']
    n_channels = config['data_params']['n_channels']
    return_extra_tres = bool(config['data_params'].get('return_extra_tres', False))
    if img_dim == 32:
        generator = Generator_32x32(hidden_dim, n_condition_lbls, minority_approach=minority_approach,
                        t_res_dim=t_res_dim, dataset=dataset_name, img_channels=n_channels).to(device)
        discriminator = Discriminator_32x32(in_channels=config['data_params']['n_channels']+n_condition_lbls,
                        minority_approach=minority_approach,
                        t_res_dim=t_res_dim, dataset=dataset_name, img_channels=n_channels).to(device)
    elif img_dim == 64:
        pass

    #For label network: covariate to treatment
    label_prediction_model = LabelPredictor(count_covariate=count_covariate, 
                                                count_treatment=count_treatment).to(device)
    
    #Loading checkpoints
    lbl_net_checkpoint = torch.load(config['majority_ckpts']['lbl_net'], map_location=device)
    label_prediction_model.load_state_dict(lbl_net_checkpoint['lbl_net'])
    label_prediction_model.eval()


    for name, param in generator.named_parameters():
        print(name, param.requires_grad)
    for name, param in discriminator.named_parameters():
        print(name, param.requires_grad)

    n_epochs = config['exp_params']['n_epochs']
    adversarial_loss = nn.BCELoss(reduction='none').to(device)

    optimizer_G1 = optim.AdamW(list(generator.main.parameters()) + list(generator.fc1.parameters()), lr=config['exp_params']['lr_gen_model'], betas=(0.5, 0.999))
    optimizer_G2 = optim.AdamW(generator.net.parameters(), lr=config['exp_params']['lr_gen_model'], betas=(0.5, 0.999))
    optimizer_D1 = optim.AdamW(discriminator.main.parameters(), lr=config['exp_params']['lr_gen_model'], betas=(0.5, 0.999))
    optimizer_D2 = optim.AdamW(discriminator.net.parameters(), lr=config['exp_params']['lr_gen_model'], betas=(0.5, 0.999))

    
    all_generator_losses0 = []
    all_generator_losses1 = []
    all_discriminator_losses_fake0 = []
    all_discriminator_losses_fake1 = []
    all_discriminator_losses_real0 = []
    all_discriminator_losses_real1 = []

    for ep_id in range(n_epochs):
        print(f"Epoch {ep_id} ongoing...")
        generator.train()
        discriminator.train()
        for (real_img, real_lbls, weights1, weights2) in tqdm(train_loader):
            batch_size = real_img.shape[0]
            real_img = real_img.to(device)
            weights1 = weights1.to(device)
            weights2 = weights2.to(device)
            
            covariate_lbls = real_lbls[covariate_lbl_index].long().to(device) #e.g. digit
            treatment_lbls = real_lbls[treatment_lbl_index].long().to(device) #e.g. color

            one_hot_covariate_lbls = F.one_hot(covariate_lbls, num_classes=count_covariate).float().to(device)
            one_hot_treatment_lbls = F.one_hot(treatment_lbls, num_classes=count_treatment).float().to(device)

            modified_input_labels = one_hot_covariate_lbls.view(-1, count_covariate, 1, 1).expand(-1, -1, img_dim, img_dim)

            valid = torch.ones((batch_size, 1), dtype=real_img.dtype, device=device)
            fake = torch.zeros((batch_size, 1), dtype=real_img.dtype, device=device)

            with torch.no_grad():
                residual_treatment = one_hot_treatment_lbls - F.softmax(label_prediction_model(one_hot_covariate_lbls), dim=1).detach()
                noise = torch.randn([batch_size, hidden_dim], device=device)
            
            g1_img = generator(noise, one_hot_covariate_lbls) #expected majority
            g2_img = generator(noise, one_hot_covariate_lbls, "minority", residual_treatment) #expected minority

            optimizer_D1.zero_grad()
            d1_real, _ = discriminator(real_img, modified_input_labels)
            d1_fake, _ = discriminator(g1_img.detach(), modified_input_labels)
            d1_loss_real = weighted_loss(adversarial_loss, weights1, d1_real, valid, device)
            d1_loss_real.backward()
            d1_loss_fake = weighted_loss(adversarial_loss, weights1, d1_fake, fake, device)
            d1_loss_fake.backward()
            d1_loss = d1_loss_real + d1_loss_fake
            
            optimizer_D2.zero_grad()
            freeze_unfreeze(optimizer_D1, requires_grad=False)
            d2_real, _ = discriminator(real_img, modified_input_labels, "minority", residual_treatment)
            d2_fake, _ = discriminator(g2_img.detach(), modified_input_labels,  "minority", residual_treatment)
            d2_loss_real = weighted_loss(adversarial_loss, weights2, d2_real, valid, device)
            d2_loss_real.backward()
            d2_loss_fake = weighted_loss(adversarial_loss, weights2, d2_fake, fake, device)
            d2_loss_fake.backward()
            d2_loss = d2_loss_real + d2_loss_fake
            freeze_unfreeze(optimizer_D1, requires_grad=True)

            optimizer_D1.step()
            optimizer_D2.step()


            optimizer_G1.zero_grad()
            d1_gen_op, _ = discriminator(g1_img, modified_input_labels)
            g1_loss = weighted_loss(adversarial_loss, weights1, d1_gen_op, valid, device)
            g1_loss.backward()
            

            optimizer_G2.zero_grad()
            freeze_unfreeze(optimizer_G1, requires_grad=False)
            d2_gen_op, _ = discriminator(g2_img, modified_input_labels,  "minority", residual_treatment)
            g2_loss = weighted_loss(adversarial_loss, weights2, d2_gen_op, valid, device)
            g2_loss.backward()
            freeze_unfreeze(optimizer_G1, requires_grad=True)

            optimizer_G1.step()
            optimizer_G2.step()


            all_generator_losses0.append(g1_loss.item())
            all_generator_losses1.append(g2_loss.item())
            all_discriminator_losses_real0.append(d1_loss_real.item())
            all_discriminator_losses_fake0.append(d1_loss_fake.item())
            all_discriminator_losses_real1.append(d2_loss_real.item())
            all_discriminator_losses_fake1.append(d2_loss_fake.item())


        visualize_grids([g1_img.detach(), g2_img.detach(), real_img], ["Y_maj", "Y_min", "Real_data"], f"{output_dir}/gen_dir_train/grid_img_epoch{ep_id}.png")

        # evaluate(val_loader, generator, label_prediction_model, covariate_lbl_index, treatment_lbl_index, 
        #         count_covariate, count_treatment, f"{output_dir}/gen_dir_val", ep_id, hidden_dim, device,
        #         return_extra_tres)
        
        torch.save({
                    'modifier_network_generator_state_dict': generator.state_dict(),
                    'modifier_network_discriminator_state_dict': discriminator.state_dict(),
                    'optimizer_G1_state_dict': optimizer_G1.state_dict(),
                    'optimizer_G2_state_dict': optimizer_G2.state_dict(),
                    'optimizer_D1_state_dict': optimizer_D1.state_dict(),
                    'optimizer_D2_state_dict': optimizer_D2.state_dict(),
                    'epoch': ep_id,
                }, f"{output_dir}/ckpt_dir/modifier_network_checkpoint_{ep_id}.pth")

    plot_loss(moving_average(all_generator_losses0), "Steps", "Gen Loss", "Majority Generator Losses Per Train Step", f"{output_dir}/log_dir/gen_loss0.png")
    plot_loss(moving_average(all_generator_losses1), "Steps", "Gen Loss", "Minority Generator Losses Per Train Step", f"{output_dir}/log_dir/gen_loss1.png")
    plot_loss(moving_average(all_discriminator_losses_fake0), "Steps", "Majority Discriminator Loss-Fake", "Discriminator Loss-Fake Per Train Step", f"{output_dir}/log_dir/discr_fake_loss_1.png")
    plot_loss(moving_average(all_discriminator_losses_fake1), "Steps", "Minority Discriminator Loss-Fake", "Discriminator Loss-Real Per Train Step", f"{output_dir}/log_dir/discr_fake_loss_2.png")
    plot_loss(moving_average(all_discriminator_losses_real0), "Steps", "Majority Discriminator Loss-Real", "Discriminator Loss-Fake Per Train Step", f"{output_dir}/log_dir/discr_real_loss_1.png")
    plot_loss(moving_average(all_discriminator_losses_real1), "Steps", "Majority Discriminator Loss-Real", "Discriminator Loss-Fake Per Train Step", f"{output_dir}/log_dir/discr_real_loss_2png")
    # plot_loss(moving_average(all), "Steps", "Minority Discriminator Loss-Real", "Discriminator Loss-Real Per Train Step", f"{output_dir}/log_dir/discr_real_loss_2.png")


    
if __name__ == "__main__":
    main()