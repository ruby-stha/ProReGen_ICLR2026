import os
import argparse
import torch
import numpy as np
from pathlib import Path
from utils.main_utils import get_config_from_file
from models.VAE.vae_main import VAEMain
from data_handler.dataset import MainDataset
from torchvision.utils import save_image
import matplotlib.pyplot as plt
from torchvision.transforms import CenterCrop
import torch.nn.functional as F


def test_vae_encoding_general(dataloader, vae_model, save_loc, save_fname, n_values_per_lbl, device):
    all_outputs = torch.tensor([])
    loader_iter = iter(dataloader)
    vae_model.eval()
    with torch.no_grad():
        for _ in range(100):
            batch = next(loader_iter)
            (test_input_, [lbl_core, _]) = batch
            test_input_ = test_input_.to(device)
            one_hot_covariate_lbls = F.one_hot(lbl_core, num_classes=n_values_per_lbl).float().to(device)
            labels = torch.tensor(one_hot_covariate_lbls, device=device).view(-1, n_values_per_lbl)
            mu, log_var, _ = vae_model.encoder(test_input_, labels)
            z = vae_model.reparameterization_trick(mu, log_var)
            z = z[0].view(1,-1)
            labels = labels[0].view(-1, n_values_per_lbl)
            z = torch.cat ((z, labels), dim = 1)
            output, _ = vae_model.decoder(z)
            output = torch.cat((test_input_[0].unsqueeze(0),output), dim=0)
            if len(all_outputs)==0:
                all_outputs = output
            else:
                all_outputs = torch.cat((all_outputs, output), dim=0)
    save_image(all_outputs.data, f"{save_loc}/{save_fname}.png", nrow=2, normalize=True)


def test_vae_encoding_each(vae_model, save_loc, lbl_core_list, num_values_per_lbl, latent_dim=32):
    num_steps = 30
    z_range = torch.linspace(-3, 3, num_steps)
    vae_model.eval()
    with torch.no_grad():
        for lbl_core in lbl_core_list:
            print("Lbl core processing: ", lbl_core)
            fig, axes = plt.subplots(latent_dim, num_steps, figsize=(num_steps, latent_dim))
            label = torch.tensor(lbl_core, device=device).view(-1,1)
            label = F.one_hot(label.long(), num_classes=num_values_per_lbl).view(-1,num_values_per_lbl)
            for i in range(latent_dim):
                for j, val in enumerate(z_range):
                    # Start from zero latent vector
                    z = torch.zeros(1, latent_dim).to(device)

                    z[0, i] = val  # vary only the i-th dim

                    # Concatenate label
                    z_cond = torch.cat((z, label), dim=1)

                    # Decode
                    output, _ = vae_model.decoder(z_cond)
                    img = output.squeeze()

                    # Prepare image for display
                    if img.dim() == 3:
                        img = img.permute(1, 2, 0).cpu().numpy()
                        img = (img + 1) / 2
                        axes[i, j].imshow(img)
                    else:
                        img = img.cpu().numpy()
                        img = (img + 1) / 2
                        axes[i, j].imshow(img, cmap="gray")

                    axes[i, j].axis('off')

            plt.tight_layout()
            plt.savefig(f"{save_loc}/img_grid_{lbl_core}.png")

def compute_kl_per_dim(mu, logvar):
    # KL per dimension
    kl = -0.5 * (1 + logvar - mu.pow(2) - logvar.exp())
    return kl.mean(dim=0)  # mean over batch, keep per-dim

def check_dimension_distribution(test_loader, vae_model, save_loc, n_values_per_lbl, latent_dim=32):
    all_test_encodings = []
    all_mu = []
    all_var = []
    vae_model.eval()
    with torch.no_grad():
        for (images, [lbl_core, _]) in test_loader:
            one_hot_covariate_lbls = F.one_hot(lbl_core, num_classes=n_values_per_lbl).float().to(device)
            labels = torch.tensor(one_hot_covariate_lbls, device=device).view(-1, n_values_per_lbl)
            x = images.to(device)
            mu, log_var, _ = vae_model.encoder(x, labels)
            z = vae_model.reparameterization_trick(mu, log_var)
            all_test_encodings.extend(z.tolist())
            all_mu.append(mu)
            all_var.append(log_var)
        saved_zs = np.array(all_test_encodings)
        dim_location = os.path.join(save_loc, "dimension_distribution")
        os.makedirs(dim_location, exist_ok=True)
        for dim in range(latent_dim):
            plt.figure()
            plt.hist(saved_zs[:, dim], bins=20, density=True, alpha=0.6, color='blue')
            plt.savefig(f"{dim_location}/{dim}.png")
            plt.close()
        
        # If most latent dimensions have KLD near 0, it means posterior is close to prior in those dimensions 
        # Checking kld per dimension:
        all_mu = torch.cat(all_mu, dim=0)
        all_var = torch.cat(all_var, dim=0)
        kl_per_dim = -0.5 * (1 + all_var - all_mu.pow(2) - all_var.exp())
        kl_per_dim_mean = kl_per_dim.mean(dim=0).cpu().numpy()
        print(kl_per_dim_mean)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Training and Evaluating the VAE Model')
    parser.add_argument('--config', '-c',
                         dest="filename",
                         metavar='FILE',
                         help='path to the config file',
                         default='')
    args = parser.parse_args()
    config= get_config_from_file(args)

    # Setting device as GPU if CUDA is available and run_on_gpu is set as True in run_config.yaml, else CPU
    device = 'cuda' if torch.cuda.is_available() and config['trainer_params']['run_on_gpu'] else 'cpu'
    print("Device:::", device)

    # Loading VAE
    vae_model = VAEMain(**config['vae_cls_params']).to(device)
    ckpt_path = config["test_checkpoints"]["vae"]
    model = torch.load(ckpt_path)
    vae_model.load_state_dict(model)

    data = MainDataset(**config["data_params"])
    data.setup()
    test_loader = data.test_dataloader()

    post_process = CenterCrop(28)
    operation = str(config["execution_params"]["operation"])
    lbl_core_list = config["execution_params"]["lbl_core_list"]
    n_values_per_lbl = int(config["execution_params"]["n_values_per_lbl"])
    latent_dim = config["vae_cls_params"]["latent_dim"]
    save_loc = os.path.join(config["save_dir"]["location"], config["save_dir"]["name"])
    retrieval_category = str(config["data_params"]["retrieval_category"])
    save_fname = f"img_{retrieval_category}"

    Path(f"{save_loc}").mkdir(exist_ok=True, parents=True)

    if operation == "test_vae_encoding_general":
        test_vae_encoding_general(test_loader, vae_model, save_loc, save_fname, n_values_per_lbl, device)
    elif operation == "test_vae_encoding_each":
        test_vae_encoding_each(vae_model, save_loc, lbl_core_list, n_values_per_lbl, latent_dim)
    elif operation == "check_dimension_distribution":
        check_dimension_distribution(test_loader, vae_model, save_loc, n_values_per_lbl, latent_dim)