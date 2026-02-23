from data_handler.dataset import MainDataset
from utils.main_utils import get_config_from_file, plot_loss
from models.label_nets import LabelPredictor
import argparse
import torch.nn.functional as F
import torch.optim as optim
import torch
from tqdm import tqdm
import numpy as np
import os

def run_lblnet_batch(model, optimizer_lbl_net, real_lbls, lbl_loss, count_covariate, device,
                    covariate_lbl_index, treatment_lbl_index):
    model.train()
    covariate = real_lbls[covariate_lbl_index].long() #digit/age
    treatment = real_lbls[treatment_lbl_index].long() #color/disease
    ip_one_hot_lbls = F.one_hot(covariate, num_classes=count_covariate).float()
    ip_one_hot_lbls = ip_one_hot_lbls.to(device)
    treatment = treatment.to(device)
    logits_treatment = model(ip_one_hot_lbls)
    loss = lbl_loss(logits_treatment, treatment).mean()
    loss.backward()
    optimizer_lbl_net.step()

def evaluate_label_net(model, lbl_loss, val_loader, count_covariate, device, covariate_lbl_index, treatment_lbl_index):
    model.eval()
    with torch.no_grad():
        all_loss = []
        for _, val_lbls in val_loader:
            covariate = val_lbls[covariate_lbl_index].long() #digit/age
            treatment = val_lbls[treatment_lbl_index].long() #color/disease
            ip_one_hot_lbls = F.one_hot(covariate, num_classes=count_covariate).float()
            ip_one_hot_lbls = ip_one_hot_lbls.to(device)
            treatment = treatment.to(device)
            logits_treatment = model(ip_one_hot_lbls)
            loss = lbl_loss(logits_treatment, treatment).mean()
            all_loss.append(loss.item())
    return np.array(all_loss).mean()


def main():
    #Config loading and param setting
    parser = argparse.ArgumentParser(description='Training and evaluation...')
    parser.add_argument('--config', '-c',
                         dest="filename",
                         metavar='FILE',
                         help='path to the config file',
                         default='')
    args = parser.parse_args()
    config= get_config_from_file(args)

    #Device setup
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print("Device:::", device)

    #Create result directory
    os.makedirs(config['output_dirs'], exist_ok=True)

    #Save args to file
    args_file = f"{config['output_dirs']}/args.txt"
    with open(args_file, "w") as f:
        for arg, value in config.items():
            f.write(f"{arg}: {value}\n")

    #Data loading
    data = MainDataset(**config["data_params"])
    data.setup()
    train_loader = data.train_dataloader()
    val_loader = data.val_dataloader()

    #Others
    covariate_lbl_index = int(config['exp_params']['covariate_lbl_index'])
    treatment_lbl_index = int(config['exp_params']['treatment_lbl_index'])
    count_covariate = int(config['exp_params']['count_covariate'])
    count_treatment = int(config['exp_params']['count_treatment'])
    n_epochs = config['exp_params']['n_epochs']

    #For label network: covariate to treatment i.e. M_t(X)
    lbl_loss = torch.nn.CrossEntropyLoss(reduction='none').to(device)
    label_prediction_model = LabelPredictor(count_covariate=count_covariate, 
                                                            count_treatment=count_treatment).to(device)
    optimizer_lbl_net = optim.AdamW(label_prediction_model.parameters(), lr=config['exp_params']['lr_label_net'])
    
    best_lbl_loss = 9999.99
    all_lbl_loss = []
    for ep_id in range(n_epochs):
        print(f"Epoch {ep_id} ongoing...")
        for (_, real_lbls) in tqdm(train_loader):
            run_lblnet_batch(label_prediction_model, optimizer_lbl_net, real_lbls, lbl_loss, count_covariate, device,
                    covariate_lbl_index, treatment_lbl_index)
        
        eval_lbl_loss = evaluate_label_net(label_prediction_model, lbl_loss, val_loader, count_covariate, device,
            covariate_lbl_index, treatment_lbl_index)
        if eval_lbl_loss < best_lbl_loss:
            print(f"Saved lbl net at epoch {ep_id}...")
            torch.save({
                    'lbl_net': label_prediction_model.state_dict(),
                    'optimizer_lbl_net': optimizer_lbl_net.state_dict(),
                    'epoch': ep_id,
                }, f"{config['output_dirs']}/lbl_net_best.pth")
            best_lbl_loss=eval_lbl_loss
        all_lbl_loss.append(eval_lbl_loss)
        plot_loss(all_lbl_loss, save_path=f"{config['output_dirs']}/loss.png")


if __name__ == "__main__":
    main()