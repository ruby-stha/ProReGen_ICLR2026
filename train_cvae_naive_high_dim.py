import os
import torch
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
from models.VAE.vae_main import VAEMain
from data_handler.dataset import MainDataset
from torch.optim import AdamW
import argparse
from utils.main_utils import get_config_from_file, rescale, process_tres, is_int, get_extra_info_by_dataset, set_seed
from torchvision import transforms as T
import shutil
import torch.nn.functional as F

def train_log(step_no, loss_dic):
    print(f"Loss step {step_no}: {loss_dic}")


def process_lbl_map(real_lbls, num_values_per_onehot_lbl, batch_size, exp_params, dataset_name, H, W, device):
    combined_processed_lbl_map = None
    if dataset_name == 'mnist_zigzag':
        lbl1 = torch.tensor(F.one_hot(real_lbls[exp_params["covariate_lbl_index"]], num_classes=num_values_per_onehot_lbl), device=device).view(-1, num_values_per_onehot_lbl)
        lbl1 = lbl1.view(batch_size, num_values_per_onehot_lbl, 1, 1).expand(batch_size, num_values_per_onehot_lbl, H, W)
        lbl2 = torch.tensor(F.one_hot(real_lbls[exp_params["treatment_lbl_index"]], num_classes=num_values_per_onehot_lbl), device=device).view(-1, num_values_per_onehot_lbl)
        coord_info = real_lbls[-1]
        lbl2 = process_tres(lbl2, coord_info, H, W)
        combined_processed_lbl_map = torch.cat((lbl1, lbl2), dim=1)
    return combined_processed_lbl_map



def train(device, log_dir, naive_training, n_epochs, experiment_params, optimizer, vae_model, train_loader, 
            val_loader, use_labels, n_labels, num_values_per_onehot_lbl, run_for, data_specific_lbl_map, dataset_name,
            send_normalized_info):
    beta_val = experiment_params['beta_val']
    perc_loss_wt = experiment_params['perc_loss_wt']
    batch_runs_per_epoch = len(train_loader)
    best_loss = 99999
    vae_model.train()
            
    for epoch in range(n_epochs):
        print(f"Epoch Started:{epoch}")
        for batch_idx, (images, real_labels) in enumerate(train_loader):
            if send_normalized_info:
                normalized_real_lbls = real_labels[0]
                unnormalized_real_lbls = real_labels[1]
            else:
                normalized_real_lbls = real_labels
                unnormalized_real_lbls = real_labels
            optimizer.zero_grad()
            batch_size, _, H, W = images.shape

            if naive_training:
                labels = torch.tensor([])
                for lbl in normalized_real_lbls:
                    if (lbl.dim() == 1 or (lbl.dim() == 2 and lbl.size(1) == 1)) and is_int(lbl):
                        lbl = F.one_hot(lbl, num_classes=num_values_per_onehot_lbl).view(len(images), num_values_per_onehot_lbl)
                    labels = torch.cat((labels, lbl), dim=1)
                labels = torch.tensor(labels, device=device)
                if data_specific_lbl_map:
                    modified_label_map = process_lbl_map(unnormalized_real_lbls, num_values_per_onehot_lbl, batch_size, 
                                            experiment_params, dataset_name, H, W, device)
            else:
                covariate_lbl_index = experiment_params["covariate_lbl_index"]
                labels = torch.tensor(F.one_hot(unnormalized_real_lbls[covariate_lbl_index], 
                            num_classes=num_values_per_onehot_lbl), device=device).view(-1,n_labels*num_values_per_onehot_lbl)

            x = images.to(device)
            
            if use_labels:
                results = vae_model.forward(x, labels, run_for=run_for, modified_label_map=modified_label_map)
            else:
                pass
            train_loss = vae_model.loss_function(*results,
                                            beta=beta_val,
                                            perc_loss_wt=perc_loss_wt)
            loss = train_loss['loss']
            
            loss.backward()
            optimizer.step()
            
            train_log(epoch*batch_runs_per_epoch + batch_idx, train_loss)
 
        vae_model.eval()
        all_valid_loss = evaluate(device, naive_training, vae_model, val_loader, experiment_params, epoch, use_labels, 
                            n_labels, num_values_per_onehot_lbl, run_for, data_specific_lbl_map, dataset_name,
                            send_normalized_info)
        if all_valid_loss <= best_loss:
            print(f"Best valid loss now {all_valid_loss}")
            best_loss = all_valid_loss
            torch.save(vae_model.state_dict(),os.path.join(log_dir, "checkpoints",
                                                            "vae_chkpoint_best.ckpt"))
        torch.save(vae_model.state_dict(),os.path.join(log_dir, "checkpoints",
                                                            "vae_chkpoint_last.ckpt"))

        viz_test_images(vae_model, naive_training, f"Test_Epoch_{epoch}.png", val_loader, experiment_params, device, 
            log_dir, use_labels, n_labels, num_values_per_onehot_lbl, run_for, data_specific_lbl_map, dataset_name, 
            send_normalized_info)
        
        vae_model.train()
    

def evaluate(device, naive_training, vae_model, valid_loader, experiment_params, epoch, use_labels, n_labels, 
                num_values_per_onehot_lbl, run_for, data_specific_lbl_map, dataset_name, send_normalized_info):
    beta_val = experiment_params['beta_val']
    perc_loss_wt = experiment_params['perc_loss_wt']
    vae_model.eval()
    vae_loss_sum = 0
    batch_runs_per_epoch = len(valid_loader)
    
    with torch.no_grad():
        for batch_idx, (images, real_labels) in enumerate(valid_loader):
            batch_size, _, H, W = images.shape
            if send_normalized_info:
                normalized_real_lbls = real_labels[0]
                unnormalized_real_lbls = real_labels[1]
            else:
                normalized_real_lbls = real_labels
                unnormalized_real_lbls = real_labels
            if naive_training:
                labels = torch.tensor([])
                for lbl in normalized_real_lbls:
                    if (lbl.dim() == 1 or (lbl.dim() == 2 and lbl.size(1) == 1)) and is_int(lbl):
                        lbl = F.one_hot(lbl, num_classes=num_values_per_onehot_lbl).view(len(images), num_values_per_onehot_lbl)
                    labels = torch.cat((labels, lbl), dim=1)
                labels = torch.tensor(labels, device=device)
                if data_specific_lbl_map:
                    modified_label_map = process_lbl_map(unnormalized_real_lbls, num_values_per_onehot_lbl, batch_size, experiment_params, dataset_name, H, W, device)
            else:
                covariate_lbl_index = experiment_params["covariate_lbl_index"]
                labels = torch.tensor(F.one_hot(unnormalized_real_lbls[covariate_lbl_index], num_classes=num_values_per_onehot_lbl), device=device).view(-1,n_labels*num_values_per_onehot_lbl)
                
            x = images.to(device)
            if use_labels:
                results = vae_model.forward(x, labels, run_for=run_for, modified_label_map=modified_label_map)
            else:
                pass
            
            all_vae_loss = vae_model.loss_function(*results,
                                            beta=beta_val,
                                            perc_loss_wt=perc_loss_wt)
            vae_valid_loss = all_vae_loss['loss']
            vae_loss_sum+=vae_valid_loss.item()
            
            temp = "valid_loss_"
            all_vae_loss_prefixed = {temp + str(key): val for key, val in all_vae_loss.items()}
        
            train_log(epoch*batch_runs_per_epoch + batch_idx, all_vae_loss_prefixed)
    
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


# This method takes up one batch of val data, generates the VAE decoded version of it using the
# current state of the trained VAE model, and saves the image.
def viz_test_images(model, naive_training, file_name, dataloader, experiment_params, device, log_dir, use_labels, n_labels, 
                    num_values_per_onehot_lbl, run_for, data_specific_lbl_map, dataset_name, send_normalized_info):
    model.eval()
    with torch.no_grad():
        batch = next(iter(dataloader))
        (test_input_, real_labels) = batch
        test_input_ = test_input_.to(device)
        if send_normalized_info:
            normalized_real_lbls = real_labels[0]
            unnormalized_real_lbls = real_labels[1]
        else:
            normalized_real_lbls = real_labels
            unnormalized_real_lbls = real_labels
        if use_labels:
            if naive_training:
                batch_size, _, H, W = test_input_.shape
                test_labels = torch.tensor([])
                for lbl in normalized_real_lbls:
                    if (lbl.dim() == 1 or (lbl.dim() == 2 and lbl.size(1) == 1)) and is_int(lbl):
                        lbl = F.one_hot(lbl, num_classes=num_values_per_onehot_lbl).view(len(test_input_), num_values_per_onehot_lbl)
                    test_labels = torch.cat((test_labels, lbl), dim=1)
                test_labels = torch.tensor(test_labels, device=device)
                if data_specific_lbl_map:
                    modified_label_map = process_lbl_map(unnormalized_real_lbls, num_values_per_onehot_lbl, batch_size, experiment_params, dataset_name, H, W, device)
            else:
                covariate_lbl_index = experiment_params["covariate_lbl_index"]
                test_labels = torch.tensor(F.one_hot(unnormalized_real_lbls[covariate_lbl_index], num_classes=num_values_per_onehot_lbl), device=device).view(-1,n_labels*num_values_per_onehot_lbl)

            recons = model.generate(test_input_, test_labels, run_for=run_for, modified_label_map=modified_label_map)
        else:
            pass
        
        random_numbers = np.random.normal(0, 1, size=(10*num_values_per_onehot_lbl, model.latent_dim))
        random_zs = torch.tensor(random_numbers).float().to(recons.device)
        if use_labels:
            if naive_training: #Currently only for two labels although dynamic in other areas
                sup_label  = torch.linspace(0, num_values_per_onehot_lbl-1, num_values_per_onehot_lbl, device=device).view(1,num_values_per_onehot_lbl)
                sup_label = torch.repeat_interleave(sup_label, 10, 0)
                main_label = torch.linspace(0, num_values_per_onehot_lbl-1, num_values_per_onehot_lbl, device=device).view(num_values_per_onehot_lbl,1)
                main_label = torch.repeat_interleave(main_label, 10, 1)
                labels_eval = torch.cat((main_label.view(10*num_values_per_onehot_lbl,1),sup_label.view(10*num_values_per_onehot_lbl,1)), dim=1).long()
                main_onehot = F.one_hot(labels_eval[:, 0], num_classes=num_values_per_onehot_lbl)
                sup_onehot = F.one_hot(labels_eval[:, 1], num_classes=num_values_per_onehot_lbl)
                labels_eval = torch.cat([main_onehot, sup_onehot], dim=1)

                extra_info = get_extra_info_by_dataset(dataset_name,  sup_label.view(10*num_values_per_onehot_lbl,), device)

                if extra_info is not None:
                    labels_eval = torch.cat([labels_eval, extra_info], dim=1)

            else:
                main_label = torch.linspace(0, num_values_per_onehot_lbl-1, num_values_per_onehot_lbl, device=device).view(num_values_per_onehot_lbl,1)
                main_label = torch.repeat_interleave(main_label, 10, 1)
                labels_eval = F.one_hot(main_label.view(10*num_values_per_onehot_lbl,).long(), num_classes=num_values_per_onehot_lbl)
                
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
    n_labels = config["vae_cls_params"].get("n_labels", None)
    n_epochs =  config['trainer_params']['max_epochs']
    data_specific_lbl_map =  experiment_params['data_specific_lbl_map']
    dataset_name = config["data_params"]["dataset_name"]
    send_normalized_info = bool(config["data_params"].get("send_normalized_info", False))
    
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

    train(device, log_dir, naive_training, n_epochs, experiment_params, optimizer, vae_model, train_loader, 
        val_loader, use_labels, n_labels, num_values_per_lbl, run_for, data_specific_lbl_map, dataset_name,
        send_normalized_info)

if __name__ == "__main__":
    main()