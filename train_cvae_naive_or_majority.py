import os
import torch
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
from models.VAE.vae_main import VAEMain
from data_handler.dataset import MainDataset
from torch.optim import AdamW
import argparse
from utils.main_utils import get_config_from_file, rescale, set_seed
from torchvision import transforms as T
import shutil
import torch.nn.functional as F

def train_log(step_no, loss_dic):
    print(f"Loss step {step_no}: {loss_dic}")


def train(device, log_dir, naive_training, n_epochs, experiment_params, optimizer, vae_model, train_loader, val_loader, use_labels, n_labels, num_values_per_lbl, run_for):
    beta_val = experiment_params['beta_val']
    perc_loss_wt = experiment_params['perc_loss_wt']
    batch_runs_per_epoch = len(train_loader)
    best_loss = 99999
    vae_model.train()
            
    for epoch in range(n_epochs):
        print(f"Epoch Started:{epoch}")
        for batch_idx, (images, real_lbls) in enumerate(train_loader): #considering lbl_core/digit as covariate X
            curr_step = epoch*batch_runs_per_epoch + batch_idx
            optimizer.zero_grad()
            
            if naive_training:
                labels = torch.tensor([])
                for lbl in real_lbls:
                    lbl = F.one_hot(lbl, num_classes=num_values_per_lbl)
                    labels = torch.cat((labels, lbl.view(len(images), num_values_per_lbl)), dim=1).int()
                labels = torch.tensor(labels, device=device)
            else:
                covariate_lbl_index = experiment_params["covariate_lbl_index"]
                labels = torch.tensor(F.one_hot(real_lbls[covariate_lbl_index], num_classes=num_values_per_lbl), device=device).view(-1,n_labels*num_values_per_lbl)
            x = images.to(device)
            
            if use_labels:
                results = vae_model.forward(x, labels, run_for=run_for)
            else:
                pass
            train_loss = vae_model.loss_function(*results,
                                            beta=beta_val,
                                            perc_loss_wt=perc_loss_wt,
                                            curr_step=curr_step)
            loss = train_loss['loss']
            
            loss.backward()
            optimizer.step()
            
            train_log(curr_step, train_loss)
 
        vae_model.eval()
        all_valid_loss = evaluate(device, naive_training, vae_model, val_loader, experiment_params, epoch, use_labels, n_labels, num_values_per_lbl, run_for)
        if all_valid_loss <= best_loss:
            print(f"Best valid loss now {all_valid_loss}")
            best_loss = all_valid_loss
            torch.save(vae_model.state_dict(),os.path.join(log_dir, "checkpoints",
                                                            "vae_chkpoint_best.ckpt"))
        torch.save(vae_model.state_dict(),os.path.join(log_dir, "checkpoints",
                                                            "vae_chkpoint_last.ckpt"))

        viz_test_images(vae_model, naive_training, f"Test_Epoch_{epoch}.png", val_loader, experiment_params, device, log_dir, use_labels, n_labels, num_values_per_lbl, run_for)
        
        vae_model.train()
    

def evaluate(device, naive_training, vae_model, valid_loader, experiment_params, epoch, use_labels, n_labels, num_values_per_lbl, run_for):
    beta_val = experiment_params['beta_val']
    perc_loss_wt = experiment_params['perc_loss_wt']
    vae_model.eval()
    vae_loss_sum = 0
    batch_runs_per_epoch = len(valid_loader)
    
    with torch.no_grad():
        for batch_idx, (images, real_lbls) in enumerate(valid_loader):
            curr_step = epoch*batch_runs_per_epoch + batch_idx
            if naive_training:
                labels = torch.tensor([])
                for lbl in real_lbls:
                    lbl = F.one_hot(lbl, num_classes=num_values_per_lbl)
                    labels = torch.cat((labels, lbl.view(len(images), num_values_per_lbl)), dim=1).int()
                labels = torch.tensor(labels, device=device)
            else:
                covariate_lbl_index = experiment_params["covariate_lbl_index"]
                labels = torch.tensor(F.one_hot(real_lbls[covariate_lbl_index], num_classes=num_values_per_lbl), device=device).view(-1,n_labels*num_values_per_lbl)
            x = images.to(device)
            if use_labels:
                results = vae_model.forward(x, labels, run_for=run_for)
            else:
                pass
            
            all_vae_loss = vae_model.loss_function(*results,
                                            beta=beta_val,
                                            perc_loss_wt=perc_loss_wt,
                                            curr_step=curr_step)
            vae_valid_loss = all_vae_loss['loss']
            vae_loss_sum+=vae_valid_loss.item()
            
            temp = "valid_loss_"
            all_vae_loss_prefixed = {temp + str(key): val for key, val in all_vae_loss.items()}
        
            train_log(curr_step, all_vae_loss_prefixed)
    
    vae_loss_avg  = vae_loss_sum / len(valid_loader)
    return vae_loss_avg


# This is a generic method that plots and saves the image (denoted by data)
def save_image(data, title):
    figure = plt.figure(figsize=(30, 15))
    plt.subplots_adjust(hspace=0.9, wspace=0.5)
    for idx in np.arange(len(data)):
        ax = figure.add_subplot(int(np.floor(len(data) / 10)) + 1, 10, idx + 1, xticks=[], yticks=[])
        if data[idx].shape[0] > 1:
            ax.imshow(np.transpose(np.squeeze(data[idx]),(1,2,0)))
        else:
            ax.imshow(np.squeeze(data[idx]), cmap="gray")
    plt.savefig(title)
    plt.close()


def viz_test_images(model, naive_training, file_name, dataloader, experiment_params, device, log_dir, use_labels, n_labels, num_values_per_lbl, run_for):
    model.eval()
    with torch.no_grad():
        batch = next(iter(dataloader))
        (test_input_, real_lbls) = batch
        test_input_ = test_input_.to(device)
        if use_labels:
            if naive_training:
                test_labels = torch.tensor([])
                for lbl in real_lbls:
                    lbl = F.one_hot(lbl, num_classes=num_values_per_lbl)
                    test_labels = torch.cat((test_labels, lbl.view(len(test_input_), num_values_per_lbl)), dim=1).int()
                test_labels = torch.tensor(test_labels, device=device)
            else:
                covariate_lbl_index = experiment_params["covariate_lbl_index"]
                test_labels = torch.tensor(F.one_hot(real_lbls[covariate_lbl_index], num_classes=num_values_per_lbl), device=device).view(-1,n_labels*num_values_per_lbl)
            recons = model.generate(test_input_, test_labels, run_for=run_for)
        else:
            pass
        
        random_numbers = np.random.normal(0, 1, size=(10*num_values_per_lbl, model.latent_dim))
        random_zs = torch.tensor(random_numbers).float().to(recons.device)
        if use_labels:
            if naive_training: #Currently only for two labels although dynamic in other areas
                sup_label  = torch.linspace(0, num_values_per_lbl-1, num_values_per_lbl, device=device).view(1,num_values_per_lbl)
                sup_label = torch.repeat_interleave(sup_label, 10, 0)
                main_label = torch.linspace(0, num_values_per_lbl-1, num_values_per_lbl, device=device).view(num_values_per_lbl,1)
                main_label = torch.repeat_interleave(main_label, 10, 1)
                labels_eval = torch.cat((main_label.view(10*num_values_per_lbl,1),sup_label.view(10*num_values_per_lbl,1)), dim=1).long()
                main_onehot = F.one_hot(labels_eval[:, 0], num_classes=num_values_per_lbl)
                sup_onehot = F.one_hot(labels_eval[:, 1], num_classes=num_values_per_lbl)
                labels_eval = torch.cat([main_onehot, sup_onehot], dim=1)
            else:
                main_label = torch.linspace(0, num_values_per_lbl-1, num_values_per_lbl, device=device).view(num_values_per_lbl,1)
                main_label = torch.repeat_interleave(main_label, 10, 1)
                labels_eval = F.one_hot(main_label.view(10*num_values_per_lbl,).long(), num_classes=num_values_per_lbl)
                
            random_zs = torch.cat((random_zs, labels_eval), dim = 1)

        gen_imgs, _ = model.decoder(random_zs, run_for=run_for)
        gen_imgs = rescale (gen_imgs)
        test_input_ = rescale (test_input_)
        recons = rescale (recons)
        
        if use_labels:
            save_image(gen_imgs.cpu().data, os.path.join(log_dir, "GenImages",
                                                                    file_name))
        else:
            save_image(gen_imgs.cpu().data, os.path.join(log_dir, "GenImages",
                                                                    file_name))
            
        save_image(test_input_.cpu().data, os.path.join(log_dir, "TestInputs",
                                                                    file_name))
        save_image(recons.cpu().data, os.path.join(log_dir, "TestReconstructions",
                                                                file_name))


def main():
    
    parser = argparse.ArgumentParser(description='Training and Evaluating the VAE Model')
    parser.add_argument('--config', '-c',
                         dest="filename",
                         metavar='FILE',
                         help='path to the config file',
                         default='')
    parser.add_argument ("--resume_training", action="store_true")
    parser.add_argument("--seed", type=int, default=10)
    
    args = parser.parse_args()
    config= get_config_from_file(args)

    # For reproducibility
    seed = args.seed
    set_seed(seed)

    # Setting device as GPU if CUDA is available and run_on_gpu is set as True in run_config.yaml, else CPU
    device = 'cuda' if torch.cuda.is_available() and config['trainer_params']['run_on_gpu'] else 'cpu'
    print("Device:::", device)
    
    naive_training = bool(config["vae_cls_params"].get("naive_training", False))
    run_for = config["vae_cls_params"]["run_for"]
    
    config['experiment_params']["train_data_path"] = config["data_params"]["train_data_path"]
    log_dir = f"{config['log_params']['dir']}/Seed_{seed}"
    
    Path(f"{log_dir}/TestInputs").mkdir(exist_ok=True, parents=True)
    Path(f"{log_dir}/TestReconstructions").mkdir(exist_ok=True, parents=True)
    Path(f"{log_dir}/GenImages").mkdir(exist_ok=True, parents=True)
    Path(f"{log_dir}/checkpoints").mkdir(exist_ok=True, parents=True)

    shutil.copytree("data_handler", f"{log_dir}/data_handler", dirs_exist_ok=True)
    shutil.copytree("models/VAE", f"{log_dir}/VAE", dirs_exist_ok=True)
    
    shutil.copy (args.filename , log_dir)
    
    experiment_params = config['experiment_params']

    vae_model = VAEMain(**config['vae_cls_params']).to(device)
    data = MainDataset(**config["data_params"])
    data.setup()

    use_labels = config["vae_cls_params"]["use_labels"]
    n_labels = config["vae_cls_params"]["n_labels"]
    n_epochs =  config['trainer_params']['max_epochs']

    reweight = bool(config["data_params"].get("reweight", False))
    num_values_per_lbl = experiment_params["num_values_per_lbl"]
    
    train_loader = data.train_dataloader(reweight=reweight, count_per_lbl=num_values_per_lbl)
    val_loader = data.val_dataloader()
    
    parameters =  [] 
    parameters.extend(vae_model.parameters())
    
    optimizer = AdamW(parameters, lr=experiment_params['LR'], weight_decay=experiment_params['WD'])

    if args.resume_training:
        ckpt_path = config["test_checkpoints"]["vae"]
        model = torch.load(ckpt_path)
        vae_model.load_state_dict(model)

    train(device, log_dir, naive_training, n_epochs, experiment_params, optimizer, vae_model, train_loader, val_loader, use_labels, n_labels, num_values_per_lbl, run_for)

if __name__ == "__main__":
    main()