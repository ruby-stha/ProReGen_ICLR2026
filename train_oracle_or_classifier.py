import argparse
from data_handler.dataset import MainDataset
from utils.main_utils import get_config_from_file, plot_loss
from models.feature_extractor_and_MLP import FeatureExtractor, MLP
import torch.nn.functional as F
import shutil
import torch
from tqdm import tqdm
import os

def train_batch(real_img, real_lbls, feature_extractor, cls_model, optimizer, device):
    correct = 0
    total = 0
    optimizer.zero_grad()
    feature_extractor.train()
    cls_model.train()
    real_img = real_img.to(device)
    real_lbls = real_lbls.to(device)
    fe = feature_extractor(real_img)
    fe = fe.squeeze()
    logits = cls_model(fe)
    loss = F.cross_entropy(logits, real_lbls.long().view(-1))
    loss.backward()
    optimizer.step()
    preds = torch.argmax(logits, dim=1)
    correct += (preds == real_lbls).sum().item()
    total += real_lbls.size(0)
    acc= correct / total
    return loss, acc

def evaluate(val_loader, feature_extractor, cls_model, train_for_lbl_index, device):
    feature_extractor.eval()
    cls_model.eval()
    all_val_loss = []
    correct = 0
    total = 0
    with torch.no_grad():
        for _, (real_img, real_lbls) in enumerate(tqdm(val_loader)):
            real_img = real_img.to(device)
            input_lbls = real_lbls[train_for_lbl_index]
            input_lbls = input_lbls.to(device)
            fe = feature_extractor(real_img)
            fe = fe.squeeze()
            logits = cls_model(fe)
            loss = F.cross_entropy(logits, input_lbls.long().view(-1))
            all_val_loss.append(loss.item())
            preds = torch.argmax(logits, dim=1)
            correct += (preds == input_lbls).sum().item()
            total += input_lbls.size(0)
    acc= correct / total
    return torch.tensor(all_val_loss).mean(), acc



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

    #Create result directories
    for _,v in config['output_dirs'].items():
        os.makedirs(v, exist_ok=True)

    #Save args to file
    args_file = f"{config['output_dirs']['log_dir']}/args.txt"
    with open(args_file, "w") as f:
        for arg, value in config.items():
            f.write(f"{arg}: {value}\n")
    
    shutil.copy("train_oracle_or_classifier.py", f"{config['output_dirs']['log_dir']}")

    #Data loading
    data = MainDataset(**config["data_params"])
    data.setup()
    train_loader = data.train_dataloader()
    val_loader = data.val_dataloader()

    n_epochs = config['exp_params']['n_epochs']
    train_for_lbl_index = config['exp_params']['train_for_lbl_index']
    n_classes = config['exp_params']['n_classes']
    model = config['exp_params']['model']
    LR = config['exp_params']['LR']
    WD = config['exp_params']['WD']

    # Params
    img_hw = config['data_params']['img_hw']
    n_channels = config['data_params']['n_channels']
    latent_dim = config['exp_params']['latent_dim']

    if model == "densenet121":
        feature_extractor = FeatureExtractor(model).to(device)
    elif model == "resnet_vgg":
        feature_extractor = FeatureExtractor(model, weight_file="/home/rs9466/DL_Projects/PRJDML/models/resnet50_scratch_weight.pkl").to(device)
    elif model == "mlp-simple":
        feature_extractor = FeatureExtractor(model, latent_dim=latent_dim, img_hw = img_hw, data_channels=n_channels).to(device)
    elif model == "resnet_18":
        feature_extractor = FeatureExtractor(model).to(device)
    cls_model = MLP(feature_extractor.output_size, n_classes).to(device)

    # --- Optimizer with two param groups ---
    if model in ["densenet121", "resnet_vgg"]:
        optimizer = torch.optim.AdamW([
            {'params': feature_extractor.parameters(), 'lr': LR*0.1},
            {'params': cls_model.parameters(), 'lr': LR}
        ], weight_decay=WD)
    else:
        optimizer = torch.optim.AdamW([
            {'params': feature_extractor.parameters(), 'lr': LR},
            {'params': cls_model.parameters(), 'lr': LR}
        ], weight_decay=WD)

    best_lbl_loss = 9999.99
    all_train_losses = []
    all_val_losses = []
    all_train_acc = []
    all_val_acc = []

    for ep_id in range(n_epochs):
        print(f"Epoch {ep_id} ongoing...")
        for _, (real_img, real_lbls) in enumerate(tqdm(train_loader)):
            input_lbls = real_lbls[train_for_lbl_index]
            train_loss, train_acc = train_batch(real_img, input_lbls, feature_extractor, cls_model, optimizer, device)
            all_train_losses.append(train_loss.item())
            all_train_acc.append(train_acc)
        avg_val_loss, val_acc = evaluate(val_loader, feature_extractor, cls_model, train_for_lbl_index, device)

        if avg_val_loss <= best_lbl_loss:
            print(f"Saved lbl net at epoch {ep_id}...")
            torch.save({
                    'oracle_fe': feature_extractor.state_dict(),
                    'oracle_cls': cls_model.state_dict(),
                    'optimizer_oracle': optimizer.state_dict(),
                    'epoch': ep_id,
                }, f"{config['output_dirs']['log_dir']}/oracle_best.pth")
            best_lbl_loss=avg_val_loss
        all_val_losses.append(avg_val_loss)
        all_val_acc.append(val_acc)
        plot_loss(all_val_losses, save_path=f"{config['output_dirs']['log_dir']}/val_loss.png")
        plot_loss(all_val_acc, title="val acc per epoch", save_path=f"{config['output_dirs']['log_dir']}/val_acc.png")
        plot_loss(all_train_losses, title="train loss per step", save_path=f"{config['output_dirs']['log_dir']}/train_loss.png")
        plot_loss(all_train_acc, title="train acc per step", save_path=f"{config['output_dirs']['log_dir']}/train_acc.png")



if __name__ == "__main__":
    main()