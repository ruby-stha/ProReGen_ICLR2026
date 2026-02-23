from utils.main_utils import get_config_from_file, set_seed
from models.cdcgan_models import Generator_32x32
from models.label_nets import LabelPredictor
import argparse
import torch.nn.functional as F
import torch
import os
from models.VAE.vae_main import VAEMain
from utils.generation_utils import get_subgroups, resize_and_replace
from utils.main_utils import get_config_from_file, get_extra_info_by_dataset, process_tres, postprocess_and_display
import numpy as np


def generate_data(hidden_dim_min, per_subgroup_count, op_HW, generation_dir, device,
                covariate_lbl_index, treatment_lbl_index, covariate_count, treatment_count,
                label_prediction_model, model, generate_for_model, 
                dataset_name, HW, manipulate_residual_with_addn_info=False):
    with torch.no_grad():
        maj_subgroup, min_subgroups = get_subgroups(covariate_count, treatment_count)

        for bid, sub_group in enumerate(maj_subgroup.keys()):
            print(f"processing subgroup {sub_group}...")
            covariate_lbls = torch.tensor(sub_group[covariate_lbl_index]).repeat(per_subgroup_count,1).reshape(per_subgroup_count,).to(device)
            one_hot_covariate_lbls = F.one_hot(covariate_lbls, num_classes=covariate_count).float().to(device)
            noise = torch.randn([per_subgroup_count, hidden_dim_min], device=device)
            if generate_for_model == "GAN_generator_expanded":
                Y_maj = model(noise, one_hot_covariate_lbls)
            elif generate_for_model=="VAE_decoder_expanded":
                test_labels = torch.tensor(one_hot_covariate_lbls, device=device).view(-1,covariate_count)
                random_zs = torch.cat((noise, test_labels), dim = 1)
                Y_maj, _ = model.decoder(random_zs)
            Y_maj = postprocess_and_display(Y_maj, generation_dir, bid, per_subgroup_count, sub_group[0], sub_group[1])

        for bid, sub_group in enumerate(min_subgroups.keys()):
            print(f"processing subgroup {sub_group}...")
            noise = torch.randn([per_subgroup_count, hidden_dim_min], device=device)
            covariate_lbls = torch.tensor(sub_group[covariate_lbl_index]).repeat(per_subgroup_count,1).reshape(per_subgroup_count,).to(device)
            treatment_lbls = torch.tensor(sub_group[treatment_lbl_index]).repeat(per_subgroup_count,1).reshape(per_subgroup_count,).to(device)
            one_hot_covariate_lbls = F.one_hot(covariate_lbls, num_classes=covariate_count).float().to(device)
            one_hot_treatment_lbls = F.one_hot(treatment_lbls, num_classes=treatment_count).float().to(device)
            residual_treatment = one_hot_treatment_lbls - F.softmax(label_prediction_model(one_hot_covariate_lbls), dim=1).detach()
            if manipulate_residual_with_addn_info:
                addn_info = get_extra_info_by_dataset(dataset_name, treatment_lbls, device, normalize=False)
                addn_info = addn_info.int()
                residual_treatment = process_tres(residual_treatment, addn_info, HW, HW)

            if generate_for_model == "GAN_generator_expanded":
                Y_min = model(noise, one_hot_covariate_lbls, "minority", residual_treatment)
            elif generate_for_model=="VAE_decoder_expanded":
                test_labels = torch.tensor(one_hot_covariate_lbls, device=device).view(-1,covariate_count)
                random_zs = torch.cat((noise, test_labels), dim = 1)
                Y_min, _ = model.decoder(random_zs, "minority", residual_treatment, test_labels)
            Y_min = postprocess_and_display(Y_min, generation_dir, bid, per_subgroup_count, sub_group[0], sub_group[1])
                
        resize_and_replace(generation_dir, op_HW)
                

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
    for _,v in config['output_dirs'].items():
        os.makedirs(v, exist_ok=True)

    #Save args to file
    args_file = f"{config['output_dirs']['log_dir']}/args.txt"
    with open(args_file, "w") as f:
        for arg, value in config.items():
            f.write(f"{arg}: {value}\n")

    
    generation_dir = config["output_dirs"]["generations"]
    generate_for_model = config["generate_for_model"]

    covariate_lbl_index = int(config['exp_params']['covariate_lbl_index'])
    treatment_lbl_index = int(config['exp_params']['treatment_lbl_index'])
    covariate_count = int(config['exp_params']['count_covariate'])
    treatment_count = int(config['exp_params']['count_treatment'])
    op_HW = int(config['exp_params']['op_HW'])
    HW = int(config['exp_params']['img_size'])
    per_subgroup_count = int(config['exp_params']['per_subgroup_count'])
    manipulate_residual_with_addn_info = bool(config['exp_params'].get('manipulate_residual_with_addn_info', False))
    
    dataset_name = config['data_params']['dataset_name']
    n_channels = int(config['data_params'].get('n_channels', 3))

    #For label network: covariate to treatment
    label_prediction_model = LabelPredictor(count_covariate=covariate_count, count_treatment=treatment_count).to(device)
    lbl_net_checkpoint = torch.load(config['ckpts']['majority_lbl_net'], map_location=device)
    label_prediction_model.load_state_dict(lbl_net_checkpoint['lbl_net'])
    label_prediction_model.eval()
    
    if generate_for_model == "GAN_generator_expanded":
        n_condition_lbls = covariate_count #to condition on covariate X, e.g. digit in CMNIST
        latent_dim = config['exp_params']['latent_dim']
        minority_approach = config['exp_params']['minority_approach']
        t_res_dim = config['exp_params']['t_res_dim']
        model = Generator_32x32(latent_dim, n_condition_lbls, 
                    minority_approach=minority_approach,
                    dataset=dataset_name,
                    img_channels=n_channels,
                    t_res_dim=t_res_dim).to(device)

        #Loading checkpoints
        GAN_checkpoint = torch.load(config['ckpts']['modifier_network_generator'], map_location=device)
        model.load_state_dict(GAN_checkpoint['modifier_network_generator_state_dict'])
    elif generate_for_model == "VAE_decoder_expanded":
        # Loading VAE majority model
        config['vae_cls_params']['dataset_name'] = dataset_name
        model = VAEMain(**config['vae_cls_params']).to(device)
        ckpt_path = config["ckpts"]["minority_VAE"]
        maj_model = torch.load(ckpt_path)
        model.load_state_dict(maj_model)
        latent_dim = config['vae_cls_params']['latent_dim']
    
    model.eval() 
    generate_data(latent_dim, per_subgroup_count, op_HW, generation_dir, device, 
            covariate_lbl_index, treatment_lbl_index, covariate_count, treatment_count,
            label_prediction_model, model, generate_for_model, dataset_name, HW, 
            manipulate_residual_with_addn_info)


if __name__ == "__main__":
    main()





