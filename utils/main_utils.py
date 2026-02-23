import yaml
import torch
from torchvision.utils import save_image
import matplotlib.pyplot as plt
import torchvision.utils as vutils
from torchvision import models
import torch.nn.functional as F
import random
import torch.nn as nn
import numpy as np
from skimage.draw import line
import imageio

class VGGPerceptualLoss(nn.Module):
    def __init__(self, layers="relu2_2", use_l1=True): #using relu2_2 for color
        super().__init__()
        vgg = models.vgg16(pretrained=True).features
        layer_idx = {
            "relu1_2": 4,
            "relu2_2": 9,
            "relu3_3": 16,
            "relu4_3": 23,
        }
        self.vgg = vgg[:layer_idx[layers]].eval()
        for p in self.vgg.parameters():
            p.requires_grad = False

        self.mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        self.use_l1 = use_l1

    def forward(self, x, y):
        # Resize and normalize to VGG input
        x = F.interpolate(x, size=(224, 224), mode='bilinear', align_corners=False)
        y = F.interpolate(y, size=(224, 224), mode='bilinear', align_corners=False)

        x = (x - self.mean.to(x.device)) / self.std.to(x.device)
        y = (y - self.mean.to(y.device)) / self.std.to(y.device)

        x_feat = self.vgg(x).detach()
        y_feat = self.vgg(y).detach()

        if self.use_l1:
            return F.l1_loss(x_feat, y_feat)
        else:
            return F.mse_loss(x_feat, y_feat)

def get_config_from_file(args):
    # Loading configuration parameters from the config file supplied when running the program 
     with open(args.filename, 'r') as file:
          try:
               config = yaml.safe_load(file)
          except yaml.YAMLError as exc:
               print(exc)
     return config


def sample_images(lbl_type, lbl1_min, lbl1_max, gen_count, latent_dim, generator, epochs_done, sample_dir, device, is_cdgan=True):
    with torch.no_grad():
        generator.eval()
        z = torch.randn((gen_count, latent_dim), device=device)
        if is_cdgan:
            if lbl_type == "sequential_single":
                gen_labels = torch.arange(lbl1_min, lbl1_max+1).to(device)
                gen_labels = gen_labels.repeat(gen_count//len(gen_labels))
            
            gen_imgs = generator(z[:len(gen_labels)], gen_labels)
        else:
            gen_labels = None
            gen_imgs = generator(z)
        # Generate a batch of images
        # gen_imgs = generator(z, gen_labels)
        save_image(gen_imgs.data, f"{sample_dir}/{epochs_done}.png", nrow=12, normalize=True)

def rescale(image):
    return (image - image.min()) / (image.max() - image.min())

def plot_scatter(x, y, title="Scatter Plot", xlabel="X-axis", ylabel="Y-axis", save_path=None):
    plt.figure(figsize=(8, 6))
    plt.scatter(x, y, color='b', alpha=0.6, edgecolors='k')
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.title(title)
    plt.grid(True)

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Plot saved to {save_path}")

def moving_average(data, window_size=10):
    return np.convolve(data, np.ones(window_size)/window_size, mode='valid')

def plot_loss(losses, xlabel="Epoch", ylabel="Loss", title="Validation Loss per Epoch", save_path="loss_plot.png"):
    """
    Plots and saves the training loss per batch.

    Args:
        losses (list): List of loss values recorded per batch.
        save_path (str): Path to save the plot.
    """
    plt.figure(figsize=(20, 8))
    plt.plot(range(len(losses)), losses, label=ylabel, color="b", alpha=0.7)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.title(title)
    plt.legend()
    plt.grid()
    
    # Save the plot
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()  # Close to free memory

def visualize_grids(img_grids,img_titles,save_path):
    plt.figure(figsize=(15, 5))
    for i, (each_grid, each_title) in enumerate(zip(img_grids, img_titles)):
        grid = vutils.make_grid(each_grid, nrow=8, normalize=True, scale_each=True)
        plt.subplot(1, len(img_grids), i+1)
        plt.imshow(grid.permute(1, 2, 0).cpu().numpy())  # Convert from CHW to HWC format for matplotlib
        plt.title(each_title)
        plt.axis('off')
    plt.savefig(save_path)
    plt.close()

def visualize_grids_by_lbl(img_grids, img_titles, save_path, labels=None, normalize=True, scale_each=True):
    if labels is not None:
        unique_labels = torch.unique(labels)
        num_rows = len(unique_labels)
    else:
        num_rows = 1

    plt.figure(figsize=(15, 3 * num_rows))

    for row_idx, label in enumerate(unique_labels if labels is not None else [None]):
        for col_idx, (each_grid, each_title) in enumerate(zip(img_grids, img_titles)):
            if labels is not None:
                idxs = (labels == label).nonzero(as_tuple=True)[0]
                imgs_to_show = each_grid[idxs]
                title = f"{each_title} (label={label.item()})"
            else:
                imgs_to_show = each_grid
                title = each_title

            if imgs_to_show.numel() == 0:
                continue 

            grid = vutils.make_grid(imgs_to_show, nrow=min(len(imgs_to_show), 8),
                                    normalize=normalize, scale_each=scale_each)

            plt.subplot(num_rows, len(img_grids), row_idx * len(img_grids) + col_idx + 1)
            plt.imshow(grid.permute(1, 2, 0).cpu().numpy())
            plt.title(title)
            plt.axis('off')

    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()

def scale(x_batch):
    x_batch_flat = x_batch.view(x_batch.size(0), -1)
    min_vals = x_batch_flat.min(dim=1, keepdim=True)[0].view(-1, 1, 1, 1)
    max_vals = x_batch_flat.max(dim=1, keepdim=True)[0].view(-1, 1, 1, 1)

    # scale to [0, 1] → then to [-1, 1]
    x_batch_scaled = (x_batch - min_vals) / (max_vals - min_vals + 1e-8)
    x_batch_scaled = x_batch_scaled * 2 - 1
    return x_batch_scaled


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    # Ensure deterministic behavior
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    

# This was originally created for cmnist so has the variable names set; digit represents lbl0 and color represents lbl1;
# TODO adjust variable names
@torch.no_grad()
def sample_images_onehot(
    count_covariate: int,
    count_treatment: int,
    latent_dim: int,
    generator,
    epochs_done: int,
    sample_dir: str,
    device: str,
    digit_order: torch.Tensor = None,
    color_order: torch.Tensor = None,
    dataset_name: str = None,
    addn_info_dim: int = None,
    generate_count: int = None,
    no_onehot: bool = False,
):
    if digit_order is None:
        digit_order = torch.arange(count_covariate, device=device)  # [0..9]
    if color_order is None:
        color_order = torch.arange(count_treatment, device=device)  # [0..9]

    H = len(digit_order)
    W = len(color_order)
    if generate_count:
        N = 2*generate_count #2 for the two labels
    else:
        N = H * W

    # 构造 N 个 (digit, color) 组合（按行优先排布，便于网格可视化）
    digits = digit_order.view(H, 1).repeat(1, W if generate_count is None else generate_count).reshape(-1)   # [H*W]
    colors = color_order.view(1, W).repeat(H if generate_count is None else generate_count, 1).reshape(-1)   # [H*W]

    # one-hot 并拼接成 cond_vec
    onehot_digit  = torch.nn.functional.one_hot(digits.long(), num_classes=count_covariate).float()
    onehot_color  = torch.nn.functional.one_hot(colors.long(), num_classes=count_treatment).float()
    cond_vec = torch.cat([onehot_digit, onehot_color], dim=1).to(device)  # [N, count_cov+count_trt]

    if addn_info_dim is not None:
        addn_info = get_extra_info_by_dataset(dataset_name, colors, device)
        cond_vec = torch.cat((cond_vec, addn_info), dim=1)

    # 采样噪声 & 生成
    z = torch.randn((N, latent_dim), device=device)
    generator.eval()

    if no_onehot:
        cond_vec = torch.cat((digits.view(-1,1), colors.view(-1,1), addn_info), dim=1)

    gen_imgs = generator(z, cond_vec)

    # 保存为 H×W 的网格图（通常 10×10）
    save_image(gen_imgs.data, f"{sample_dir}/{epochs_done}.png", 
                nrow=W if generate_count is None else generate_count, normalize=True)


def process_tres(t_res, coords, H, W):
    t_res_dim = t_res.shape[-1]
    t_res_map = t_res.view(-1, t_res_dim, 1, 1).expand(-1, t_res_dim, H, W)
    masked = torch.zeros_like(t_res_map)
    for i, (c0, r0, c1, r1) in enumerate(coords):
        rr, cc = line(r0, c0, r1, c1)
        valid = (rr >= 0) & (rr < H-1) & (cc >= 0) & (cc < W-1)
        rr, cc = rr[valid], cc[valid]
        masked[i, :, rr, cc] = t_res_map[i, :, rr, cc]
    return masked

def is_int(variable):
    return variable.dtype in (torch.int8, torch.int16, torch.int32, torch.int64)

def normalize_minus1_to_1(val, min, max):
    val_norm = (val - min) / (max - min)
    return val_norm

def get_extra_info_by_dataset(dataset_name, basis, device, normalize=True):
    basis = basis.squeeze()
    other_info = None
    if dataset_name == 'mnist_zigzag':
        c0, c1 = 2, 25
        pad = 2
        other_info = torch.tensor([]).to(device)
        for idx in range(len(basis)):
            if basis[idx]==1.:
                r0 = np.random.randint(low=0, high=27)
                r1 = r0 + np.random.randint(low=-5, high=5)
                coords = torch.tensor([[c0, r0, c1, r1]]) + pad
                coords = coords.to(device)
                if normalize:
                    coords = normalize_minus1_to_1(coords, -3, 33)
                if len(other_info) == 0:
                    other_info = coords
                else:
                    other_info = torch.cat((other_info, coords), dim=0)
            else:
                coords = torch.tensor([[13, 13, 13, 13]]) + pad
                coords = coords.to(device)
                if normalize:
                    coords = normalize_minus1_to_1(coords, -3, 33)
                other_info = torch.cat((other_info, coords), dim=0)
    return other_info

def postprocess_and_display(x, pth, bid, per_subgroup_count, subgrp0, subgrp1):
    x = (x.permute(0, 2, 3, 1) + 1.0) * 127.5
    x = x.cpu().numpy()
    for idx, each in enumerate(x):
        imageio.imwrite(f"{pth}/image_{idx+bid*per_subgroup_count}_{subgrp0}_{subgrp1}.png", each.squeeze().astype(np.uint8))