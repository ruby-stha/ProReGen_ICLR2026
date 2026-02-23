from utils.main_utils import get_config_from_file, set_seed, get_extra_info_by_dataset
import argparse
import torch
import os
from models.VAE.vae_main import VAEMain
from utils.generation_utils import get_subgroups, resize_and_replace
from utils.main_utils import get_config_from_file, postprocess_and_display
import torch.nn.functional as F

def postprocess(x):
    x = (x.permute(0, 2, 3, 1) + 1.0) * 127.5
    return x.cpu().numpy()


def generate_naive(hidden_dim, vae_model, per_subgroup_count, count_lbl0, count_lbl1, op_HW, dataset_name, generation_dir, device):
    with torch.no_grad():
        maj_subgroup, min_subgroup = get_subgroups(count_lbl0, count_lbl1)
        all_subgroups = list(maj_subgroup.keys())+list(min_subgroup.keys())
        for bid, sub_group in enumerate(all_subgroups):
            print(f":::Generating subgroup {sub_group}:::")
            lbl_core = torch.tensor(sub_group[0]).repeat(per_subgroup_count,1).reshape(1, per_subgroup_count).to(device)
            lbl_spur = torch.tensor(sub_group[1]).repeat(per_subgroup_count,1).reshape(1, per_subgroup_count).to(device)
            test_labels = torch.cat((lbl_core.view(per_subgroup_count,1),lbl_spur.view(per_subgroup_count,1)), dim=1).long()
            main_onehot = F.one_hot(test_labels[:, 0], num_classes=count_lbl0)
            sup_onehot = F.one_hot(test_labels[:, 1], num_classes=count_lbl1)
            test_labels = torch.cat([main_onehot, sup_onehot], dim=1)

            extra_info = get_extra_info_by_dataset(dataset_name, lbl_spur, device)
            if extra_info is not None:
                test_labels = torch.cat([test_labels, extra_info], dim=1)

            noise = torch.randn([per_subgroup_count, hidden_dim], device=device)
            random_zs = torch.cat((noise, test_labels), dim = 1)
            gen_imgs, _ = vae_model.decoder(random_zs, run_for="naive")
                        
            postprocess_and_display(gen_imgs, generation_dir, bid, per_subgroup_count, sub_group[0], sub_group[1])
            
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
    op_HW = config["exp_params"]["op_HW"]
    count_lbl0 = config["exp_params"]["count_lbl0"]
    count_lbl1 = config["exp_params"]["count_lbl1"]
    per_subgroup_count = config["exp_params"]["per_subgroup_count"]

    # Loading VAE majority model
    vae_model = VAEMain(**config['vae_cls_params']).to(device)
    ckpt_path = config["ckpts"]["naive_VAE"]
    naive_model = torch.load(ckpt_path)
    vae_model.load_state_dict(naive_model)
    vae_model.eval()

    latent_dim = config['vae_cls_params']['latent_dim']
    dataset_name = config['data_params']['dataset_name']
    generate_naive(latent_dim, vae_model, per_subgroup_count, count_lbl0, count_lbl1, op_HW, dataset_name, generation_dir, device)

if __name__ == "__main__":
    main()





