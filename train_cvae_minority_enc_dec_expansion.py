import os
import torch
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
from models.VAE.vae_main import VAEMain
from data_handler.dataset import MainDataset
from torch.optim import AdamW
import argparse
from utils.main_utils import get_config_from_file, rescale, plot_loss, set_seed, process_tres, get_extra_info_by_dataset
from torchvision import transforms as T
import torch.nn.functional as F
from models.label_nets import LabelPredictor
import shutil


def train_log(step_no, loss_dic):
    print(f"Loss step {step_no} epochs: {loss_dic}")


def train(device, log_dir, n_epochs, beta_val, perc_loss_wt, optimizer, vae_model, label_prediction_model, 
                train_loader, val_loader, use_labels, covariate_lbl_index, treatment_lbl_index,
                covariate_count, treatment_count, num_values_per_lbl, return_extra_tres, dataset_name):
    all_recons_loss = []
    all_perc_loss = []
    batch_runs_per_epoch = len(train_loader)
    best_loss = 99999
    vae_model.encoder.net.train()
    vae_model.decoder.net.train()
            
    for epoch in range(n_epochs):
        print(f"Epoch Started:{epoch}")
        for batch_idx, (images, real_lbls) in enumerate(train_loader):
            x = images.to(device)
            covariate_lbls = real_lbls[covariate_lbl_index].to(device)
            treatment_lbls = real_lbls[treatment_lbl_index].to(device)

            with torch.no_grad():
                one_hot_covariate_lbls = F.one_hot(covariate_lbls, num_classes=covariate_count).float().to(device)
                one_hot_treatment_lbls = F.one_hot(treatment_lbls, num_classes=treatment_count).float().to(device)
                residual_treatment = one_hot_treatment_lbls - F.softmax(label_prediction_model(one_hot_covariate_lbls), dim=1).detach()
                if return_extra_tres:
                    other_info = real_lbls[-1].to(device)
                    residual_treatment = process_tres(residual_treatment, other_info, images.shape[2], images.shape[3])
            
            optimizer.zero_grad()
            one_hot_covariate_lbls = one_hot_covariate_lbls.view(-1, covariate_count)
            if use_labels:
                results = vae_model.forward(x, one_hot_covariate_lbls, "minority", residual_treatment)
            else:
                pass
            train_loss = vae_model.loss_function(*results,
                                            beta=beta_val, perc_loss_wt=perc_loss_wt)
            loss = train_loss['loss']
            
            loss.backward()
            optimizer.step()

            all_recons_loss.append(train_loss['Reconstruction_Loss'].item())
            all_perc_loss.append(train_loss['Perc_Loss'].item())
            train_log(epoch*batch_runs_per_epoch + batch_idx, train_loss)

        plot_loss(all_recons_loss, xlabel="Steps", ylabel="Recons Loss", title="Train Loss", 
                    save_path=f"{log_dir}/recons_loss.png")
        plot_loss(all_perc_loss, xlabel="Steps", ylabel="Perceptual Loss", title="Train Loss", 
                    save_path=f"{log_dir}/perc_loss.png")
        vae_model.eval()

        all_valid_loss = evaluate(device, vae_model, label_prediction_model,
                             val_loader, beta_val, perc_loss_wt, epoch, use_labels, covariate_lbl_index, 
                             treatment_lbl_index, covariate_count, treatment_count, return_extra_tres)
        if all_valid_loss <= best_loss:
            print(f"Best valid loss now {all_valid_loss}")
            best_loss = all_valid_loss
            torch.save(vae_model.state_dict(),os.path.join(log_dir, "checkpoints",
                                                            "vae_chkpoint_best.ckpt"))
        torch.save(vae_model.state_dict(),os.path.join(log_dir, "checkpoints",
                                                            "vae_chkpoint_last.ckpt"))

        viz_test_images(vae_model, label_prediction_model, f"Test_Epoch_{epoch}.png", val_loader, 
                        device, log_dir, use_labels, covariate_lbl_index, treatment_lbl_index, 
                        covariate_count, treatment_count, num_values_per_lbl, return_extra_tres,
                        dataset_name)
        
        vae_model.encoder.net.train()
        vae_model.decoder.net.train()
    

def evaluate(device, vae_model, label_prediction_model, valid_loader, beta_val, perc_loss_wt, epoch, 
            use_labels, covariate_lbl_index, treatment_lbl_index, covariate_count, treatment_count,
            return_extra_tres):
    vae_model.eval()
    vae_loss_sum = 0
    batch_runs_per_epoch = len(valid_loader)
    
    with torch.no_grad():
        for batch_idx, (images, real_lbls) in enumerate(valid_loader):
            x = images.to(device)
            covariate_lbls = real_lbls[covariate_lbl_index].to(device) #digit
            treatment_lbls = real_lbls[treatment_lbl_index].to(device) #color
            one_hot_covariate_lbls = F.one_hot(covariate_lbls, num_classes=covariate_count).float().to(device)
            one_hot_treatment_lbls = F.one_hot(treatment_lbls, num_classes=treatment_count).float().to(device)
            residual_treatment = one_hot_treatment_lbls - F.softmax(label_prediction_model(one_hot_covariate_lbls), dim=1).detach()
            if return_extra_tres:
                other_info = real_lbls[-1].to(device)
                residual_treatment = process_tres(residual_treatment, other_info, images.shape[2], images.shape[3])
            one_hot_covariate_lbls = one_hot_covariate_lbls.view(-1, covariate_count)
            
            if use_labels:
                results = vae_model.forward(x, one_hot_covariate_lbls, "minority", residual_treatment)
            else:
                pass
            
            all_vae_loss = vae_model.loss_function(*results,
                                            beta=beta_val, perc_loss_wt=perc_loss_wt)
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
# current state of the trained VAE model, and saves the image, and some generations.
def viz_test_images(model, label_prediction_model, file_name, dataloader, device, log_dir, use_labels, covariate_lbl_index,
                       treatment_lbl_index, covariate_count, treatment_count, num_values_per_lbl, return_extra_tres, dataset_name):
    model.eval()
    batch = next(iter(dataloader))
    (test_input_, real_lbls) = batch
    test_input_ = test_input_.to(device)
    covariate_lbls = real_lbls[covariate_lbl_index].to(device)
    treatment_lbls = real_lbls[treatment_lbl_index].to(device)

    with torch.no_grad():
        one_hot_covariate_lbls = F.one_hot(covariate_lbls, num_classes=covariate_count).float().to(device)
        one_hot_treatment_lbls = F.one_hot(treatment_lbls, num_classes=treatment_count).float().to(device)
        residual_treatment = one_hot_treatment_lbls - F.softmax(label_prediction_model(one_hot_covariate_lbls), dim=1).detach()
        if return_extra_tres:
            other_info = real_lbls[-1].to(device)
            residual_treatment = process_tres(residual_treatment, other_info, test_input_.shape[2], test_input_.shape[3])
    
    if use_labels:
        one_hot_covariate_lbls = one_hot_covariate_lbls.view(-1, covariate_count)
        mu, log_var, enc_net_op = model.encoder(test_input_, one_hot_covariate_lbls, "minority", residual_treatment)
        z = model.reparameterization_trick(mu, log_var)
        z = torch.cat ((z, one_hot_covariate_lbls), dim = 1)
        recons_maj, _ = model.decoder(z)
        recons_min, decoder_residual_min = model.decoder(z, "minority", residual_treatment, one_hot_covariate_lbls)
    else:
        pass
    
    random_numbers = np.random.normal(0, 1, size=(num_values_per_lbl*10, model.latent_dim))
    random_zs = torch.tensor(random_numbers).float().to(device)
    if use_labels:
        main_label = torch.linspace(0, num_values_per_lbl-1, num_values_per_lbl, device=device).view(num_values_per_lbl,1)
        main_label = torch.repeat_interleave(main_label, 10, 1)
        main_label = main_label.view(num_values_per_lbl*10, -1)

        sup_label = torch.cat((torch.linspace(1, num_values_per_lbl-1, num_values_per_lbl-1, device=device).view(num_values_per_lbl-1,1), torch.tensor([[0]]).cuda()), dim=0)
        sup_label = torch.repeat_interleave(sup_label, 10, 1)
        sup_label = sup_label.view(num_values_per_lbl*10, -1)
        with torch.no_grad():
            one_hot_covariate_lbls = F.one_hot(main_label.squeeze().long(), num_classes=covariate_count).float().to(device)
            one_hot_treatment_lbls = F.one_hot(sup_label.squeeze().long(), num_classes=treatment_count).float().to(device)
            residual_treatment = one_hot_treatment_lbls - F.softmax(label_prediction_model(one_hot_covariate_lbls), dim=1).detach()
            
            if return_extra_tres:
                other_info = get_extra_info_by_dataset(dataset_name, sup_label, device, normalize=False)
                residual_treatment = process_tres(residual_treatment, other_info, test_input_.shape[2], test_input_.shape[3])

        one_hot_covariate_lbls = one_hot_covariate_lbls.view(-1, covariate_count)
        random_zs = torch.cat((random_zs, one_hot_covariate_lbls), dim = 1)
        gen_labels = []
        for i in range (len(random_zs)):
            gen_labels.append (main_label[i])

    gen_imgs, _ = model.decoder(random_zs, "minority", residual_treatment, one_hot_covariate_lbls)
    gen_imgs = rescale (gen_imgs)
    test_input_ = rescale (test_input_)
    recons_min = rescale (recons_min)
    recons_maj = rescale (recons_maj)
    enc_net_op = rescale (enc_net_op)
    delta_img = rescale(test_input_ - enc_net_op)

    if decoder_residual_min is not None:
        decoder_residual_min = rescale (decoder_residual_min)
        save_image(decoder_residual_min.cpu().data, os.path.join(log_dir, "DecoderResidualScaled", file_name))  
    
    if use_labels:
        save_image(gen_imgs.cpu().data, os.path.join(log_dir, "GenImages", file_name))
    else:
        pass
        
    save_image(test_input_.cpu().data, os.path.join(log_dir, "TestInputs", file_name))
    save_image(recons_min.cpu().data, os.path.join(log_dir, "TestReconstructionsToMinority", file_name))
    save_image(recons_maj.cpu().data, os.path.join(log_dir, "TestReconstructionsToMajority", file_name))
    save_image(enc_net_op.cpu().data, os.path.join(log_dir, "EncoderExpansionOP", file_name))
    save_image(delta_img.cpu().data, os.path.join(log_dir, "EncoderExpansionOP_Delta", file_name))        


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
    
    config['experiment_params']["train_data_path"] = config["data_params"]["train_data_path"]
    log_dir = f"{config['log_params']['dir']}/Seed_{seed}"
    
    Path(f"{log_dir}/TestInputs").mkdir(exist_ok=True, parents=True)
    Path(f"{log_dir}/TestReconstructionsToMinority").mkdir(exist_ok=True, parents=True)
    Path(f"{log_dir}/TestReconstructionsToMajority").mkdir(exist_ok=True, parents=True)
    Path(f"{log_dir}/EncoderExpansionOP").mkdir(exist_ok=True, parents=True)
    Path(f"{log_dir}/EncoderExpansionOP_Delta").mkdir(exist_ok=True, parents=True)
    Path(f"{log_dir}/DecoderResidualScaled").mkdir(exist_ok=True, parents=True)
    Path(f"{log_dir}/GenImages").mkdir(exist_ok=True, parents=True)
    Path(f"{log_dir}/checkpoints").mkdir(exist_ok=True, parents=True)

    shutil.copytree("data_handler", f"{log_dir}/data_handler", dirs_exist_ok=True)
    shutil.copytree("models/VAE", f"{log_dir}/VAE", dirs_exist_ok=True)
    shutil.copy (args.filename , log_dir)
    
    experiment_params = config['experiment_params']

    #Others
    covariate_lbl_index = int(experiment_params['covariate_lbl_index'])
    treatment_lbl_index = int(experiment_params['treatment_lbl_index'])
    covariate_count = int(experiment_params['count_covariate'])
    treatment_count = int(experiment_params['count_treatment'])

    # Loading LabelPredictor model
    label_prediction_model = LabelPredictor(count_covariate=covariate_count, 
                                        count_treatment=treatment_count).to(device)
    lbl_net_checkpoint = torch.load(config['majority_ckpts']['lbl_net'], map_location=device)
    label_prediction_model.load_state_dict(lbl_net_checkpoint['lbl_net'])
    label_prediction_model.eval()

    # Loading VAE majority model
    dataset_name = config["data_params"]["dataset_name"]
    config['vae_cls_params']['dataset_name'] = dataset_name
    vae_model = VAEMain(**config['vae_cls_params']).to(device)
    ckpt_path = config["majority_ckpts"]["vae"]
    maj_model = torch.load(ckpt_path)
    vae_model.load_state_dict(maj_model, strict=False) #Strict=False so that the expanded part does not affect loading

    for name, param in vae_model.named_parameters():
        if not (name.startswith("decoder.net.") or name.startswith("encoder.net.")):
            param.requires_grad = False

    for name, param in vae_model.named_parameters():
        print(name, param.requires_grad)

    vae_model.eval()

    data = MainDataset(**config["data_params"])
    data.setup()

    beta_val = experiment_params['beta_val']
    perc_loss_wt = experiment_params['perc_loss_wt']
    use_labels = config["vae_cls_params"]["use_labels"]
    num_values_per_lbl = config["vae_cls_params"]["n_values_per_lbl"]
    n_epochs =  config['trainer_params']['max_epochs']
    return_extra_tres = bool(config["data_params"].get("return_extra_tres", False))

    train_loader = data.train_dataloader()
    val_loader = data.val_dataloader()
    
    parameters =  [] 
    parameters.extend(vae_model.parameters())
    
    optimizer = AdamW(parameters, lr=experiment_params['LR'], weight_decay=experiment_params['WD'])

    train(device, log_dir, n_epochs, beta_val, perc_loss_wt, optimizer, vae_model, label_prediction_model,
                train_loader, val_loader, use_labels, covariate_lbl_index, treatment_lbl_index,
                covariate_count, treatment_count, num_values_per_lbl, return_extra_tres, dataset_name)

if __name__ == "__main__":
    main()