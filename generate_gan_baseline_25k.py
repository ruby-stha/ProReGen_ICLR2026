# generate_25k.py
import os
import argparse
from pathlib import Path
from typing import List, Tuple
import torch
import torch.nn.functional as F
import pandas as pd

from utils.main_utils import get_config_from_file, get_extra_info_by_dataset
from utils.generation_utils import resize_and_replace
from torchvision.transforms.functional import to_pil_image

# -----------------------------
# Utilities
# -----------------------------
def set_seed(seed: int = 2025):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def onehot_pairs(d: torch.Tensor, c: torch.Tensor, num_digits: int, num_colors: int) -> torch.Tensor:
    oh_d = F.one_hot(d.long(), num_classes=num_digits).float()
    oh_c = F.one_hot(c.long(), num_classes=num_colors).float()
    return torch.cat([oh_d, oh_c], dim=1)  # [B, num_digits+num_colors]

def to_01(x: torch.Tensor) -> torch.Tensor:
    return (x.clamp(-1, 1) + 1.0) / 2.0

def split_counts(total: int, n_bins: int) -> List[int]:
    base = total // n_bins
    rem = total % n_bins
    return [base + (1 if i < rem else 0) for i in range(n_bins)]

# -----------------------------
# Load generator
# -----------------------------
def load_gan_generator(ckpt_path: str, img_dim: int, hidden_dim: int, n_condition_lbls: int, img_channels: int, device: torch.device):
    from models.cdcgan_models import Generator_32x32_naive, Generator_32x32

    if img_dim == 32:
        G = Generator_32x32_naive(hidden_dim, n_condition_lbls, img_channels = img_channels).to(device)
    elif img_dim == 64:
        pass #TODO Later per need
    else:
        raise ValueError(f"Unsupported img_dim={img_dim}")

    chk = torch.load(ckpt_path, map_location=device)
    state = chk.get("generator_state_dict", chk)
    G.load_state_dict(state, strict=False)
    G.eval()
    return G

# -----------------------------
# Core generation
# -----------------------------
@torch.no_grad()
def generate_25k_from_ckpts(
    config,
    ckpt_paths: List[str],
    out_dir: str,
    per_subgroup: int = 250,
    batch_size: int = 512,
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
):
    device = torch.device(device)
    Path(out_dir).mkdir(parents=True, exist_ok=True)

    # ---- exp/data params ----
    img_dim         = int(config["exp_params"]["img_dim"])
    hidden_dim      = int(config["exp_params"]["latent_dim"])
    num_digits      = int(config["exp_params"]["count_covariate"])
    num_colors      = int(config["exp_params"]["count_treatment"])
    img_channels    = int(config["exp_params"].get("img_channels", 3))
    addn_info_dims  = int(config["exp_params"].get("addn_info_dims", 0))
    dataset_name    = config["exp_params"].get("dataset_name", None)
    ncond           = num_digits + num_colors + addn_info_dims

    # Load multiple checkpoint generators
    generators = []
    for p in ckpt_paths:
        print(f"[load] {p}")
        G = load_gan_generator(p, img_dim, hidden_dim, ncond, img_channels, device)
        generators.append(G)

    # Each (digit,color) subgroup count is evenly split across ckpts (e.g., 3 ckpts -> 84/83/83)
    shares = split_counts(per_subgroup, len(ckpt_paths))
    print("[shares per subgroup across ckpts]", shares, "sum=", sum(shares))

    rows = []  # index.csv rows

    # Iterate over all (digit,color) combinations
    combos: List[Tuple[int, int]] = [(d, c) for d in range(num_digits) for c in range(num_colors)]
    for (d, c) in combos:
        sub_dir = Path(out_dir) / f"{d}_{c}"
        sub_dir.mkdir(parents=True, exist_ok=True)

        for ckpt_idx, (ckpt_path, share) in enumerate(zip(ckpt_paths, shares)):
            if share == 0:
                continue

            remain = share
            seq = 0  # file index
            ckst = Path(ckpt_path).stem  # ckpt filename stem for traceability

            while remain > 0:
                cur = min(remain, batch_size)
                # Use fixed (d,c) one-hot condition, vary z
                z = torch.randn(cur, hidden_dim, device=device)
                d_t = torch.full((cur,), d, device=device, dtype=torch.long)
                c_t = torch.full((cur,), c, device=device, dtype=torch.long)
                cond = onehot_pairs(d_t, c_t, num_digits, num_colors)  # [cur, ncond]

                if addn_info_dims > 0:
                    addn_info = get_extra_info_by_dataset(dataset_name, c_t, device)
                    cond = torch.cat((cond, addn_info), dim=1)

                imgs = generators[ckpt_idx](z, cond)  # [-1,1], [cur, C, H, W]
                imgs = to_01(imgs).cpu()

                # Save
                for i in range(cur):
                    fname = f"{ckst}_{seq:03d}_{d}_{c}.png"
                    fpath = sub_dir / fname
                    to_pil_image(imgs[i]).save(str(fpath))
                    rows.append({"digit": d, "color": c, "ckpt": ckst, "path": str(fpath)})
                    seq += 1

                remain -= cur

    df = pd.DataFrame(rows)
    df.to_csv(Path(out_dir) / "index.csv", index=False)
    print(f"Total saved: {len(df)} images")
    print(f"Index at: {Path(out_dir) / 'index.csv'}")

# -----------------------------
# CLI
# -----------------------------
def parse_args():
    ap = argparse.ArgumentParser(description="Generate 25k naive (digit,color) images from multiple ckpts")
    # Key: align with main_utils.get_config_from_file (it uses args.filename)
    ap.add_argument("--config", "-c", dest="filename", metavar="FILE", required=True,
                    help="path to the config file")
    ap.add_argument("--ckpts", nargs="+", required=True,
                    help="Paths to generator ckpts, e.g. .../58.pth .../66.pth .../68.pth")
    ap.add_argument("--out_dir", required=True, help="Output root directory for generations")
    ap.add_argument("--per_subgroup", type=int, default=250, help="Images per (digit,color) subgroup (default=250)")
    ap.add_argument("--batch_size", type=int, default=512)
    ap.add_argument("--seed", type=int, default=2025)
    return ap.parse_args()


if __name__ == "__main__":
    args = parse_args()
    set_seed(args.seed)
    config = get_config_from_file(args)
    op_HW = config["exp_params"]["op_HW"]
    generate_25k_from_ckpts(
        config=config,
        ckpt_paths=args.ckpts,
        out_dir=args.out_dir,
        per_subgroup=args.per_subgroup,
        batch_size=args.batch_size,
    )
    for p in os.listdir(args.out_dir):
        if os.path.isdir(args.out_dir+f"/{p}"):
            resize_and_replace(args.out_dir+f"/{p}", op_HW)
