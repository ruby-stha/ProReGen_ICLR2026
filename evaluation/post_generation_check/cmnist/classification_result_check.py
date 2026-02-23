import sys
import os
sys.path.append(f"{os.getcwd()}/evaluation")
import torch
import argparse
import torch.nn as nn
from torchvision import transforms
from torchvision.transforms import ToPILImage
from classification.MLP import MLP
from classification.CMNIST_FE.FE_Initializer import FE_Initializer
from classification.main_utils import get_config_from_file
from post_generation_check.cmnist.cmnist import CMNIST
from torch.utils.data import DataLoader

parser = argparse.ArgumentParser()   
parser.add_argument('--config', '-c',
                        dest="filename",
                        metavar='FILE',
                        help='path to the config file',
                        default='')
parser.add_argument('--data_path', '-dp', nargs='+', required=True)
args = parser.parse_args()
config= get_config_from_file(args)
main_feature_ckpt_path = config['test_checkpoints']['vae_from_main']
spurious_feature_ckpt_path = config['test_checkpoints']['vae_from_spurious']
main_cls_ckpt_path = config['test_checkpoints']['main_cls']
spur_cls_ckpt_path = config['test_checkpoints']['spurious_cls']
device = 'cuda' if torch.cuda.is_available() else 'cpu'
img_size = 28
transform_to_apply = transforms.Compose([
                        transforms.CenterCrop(img_size), 
                        transforms.ToTensor(), 
                        transforms.Normalize((0.5,0.5,0.5),(0.5,0.5,0.5))])

main_vae_model = FE_Initializer(**config['exp_params']).to(device)
main_best_model = torch.load(main_feature_ckpt_path)
main_vae_model.load_state_dict(main_best_model, strict=False)
for param in main_vae_model.parameters():
    param.requires_grad = False
main_vae_model.eval()

spurious_vae_model = FE_Initializer(**config['exp_params']).to(device)
spurious_best_model = torch.load(spurious_feature_ckpt_path)
spurious_vae_model.load_state_dict(spurious_best_model, strict=False)
for param in spurious_vae_model.parameters():
    param.requires_grad = False
spurious_vae_model.eval()


latent_dim = config['exp_params']['latent_dim']
n_classes=config['exp_params']['n_classes']
main_cls_model = MLP(latent_dim, n_classes).to(device)
main_cls_model.load_state_dict(torch.load(main_cls_ckpt_path))
for param in main_cls_model.parameters():
    param.requires_grad = False
main_cls_model.eval()


spurious_cls_model = MLP(latent_dim, n_classes).to(device)
spurious_cls_model.load_state_dict(torch.load(spur_cls_ckpt_path))
for param in spurious_cls_model.parameters():
    param.requires_grad = False
spurious_cls_model.eval()

data_path = args.data_path


to_pil = ToPILImage()

for ii, each_path in enumerate(data_path):
    print("Path: ", each_path)
    dataset = CMNIST(each_path, transform_to_apply)
    test_dl = DataLoader(
            dataset,
            batch_size=250,
            shuffle=False,
            num_workers=2,
            drop_last=False
        )
    all_counts = 0
    all_maj_count = 0
    all_min_count = 0
    majority_both_correctly_classified = 0
    majority_core_correctly_classified = 0
    majority_spurious_correctly_classified = 0
    minority_both_correctly_classified = 0
    minority_core_correctly_classified = 0
    minority_spurious_correctly_classified = 0
    minority_of_core_correct_generated = 0

    for batch_idx, (img, [core, spurious]) in enumerate(test_dl): 
        all_counts+=len(core)
        img = img.to(device)
        core = core.to(device)
        spurious = spurious.to(device)

        main_encodings, _ = main_vae_model.encoder(img)
        spurious_encodings, _ = spurious_vae_model.encoder(img)

        main_cls_output = main_cls_model(main_encodings).to(device)
        spurious_cls_output = spurious_cls_model(spurious_encodings).to(device)

        main_probs = nn.functional.softmax(main_cls_output, dim=1)
        spurious_probs = nn.functional.softmax(spurious_cls_output, dim=1)

        core_pred = torch.argmax(main_cls_output,1)
        spurious_pred = torch.argmax(spurious_cls_output,1)

        # Conditions
        core_eq_corepred = core == core_pred
        spur_eq_spurpred = spurious == spurious_pred
        spurpred_neq_core = spurious_pred != core
        both_eq = core_eq_corepred & spur_eq_spurpred
        core_eq_spur = core == spurious
        core_ne_spur = core != spurious

        # Counts for cases where core == spur, majority
        all_maj_count+=torch.sum(core_eq_spur).item()
        majority_core_correctly_classified += torch.sum(core_eq_corepred & core_eq_spur).item()
        majority_spurious_correctly_classified += torch.sum(spur_eq_spurpred & core_eq_spur).item()
        majority_both_correctly_classified += torch.sum(both_eq & core_eq_spur).item()

        # Counts for cases where core != spur, minority
        all_min_count+=torch.sum(core_ne_spur).item()
        minority_core_correctly_classified += torch.sum(core_eq_corepred & core_ne_spur).item()
        minority_spurious_correctly_classified += torch.sum(spur_eq_spurpred & core_ne_spur).item()
        minority_both_correctly_classified += torch.sum(both_eq & core_ne_spur).item()
        minority_of_core_correct_generated += torch.sum(core_eq_corepred & spurpred_neq_core).item()

    print("All File Counts: ", all_counts)
    print("Maj count: ", all_maj_count)
    print("Min count: ", all_min_count)
    if all_maj_count > 0:
        print("Majority Both Correctly Classified Counts: ", majority_both_correctly_classified/all_maj_count)
        print("Majority Core Correctly Classified Counts: ", majority_core_correctly_classified/all_maj_count)
        print("Majority Spurious Correctly Classified Counts: ", majority_spurious_correctly_classified/all_maj_count)
    if all_min_count > 0:
        print("Minority Both Correctly Classified Counts: ", minority_both_correctly_classified/all_min_count)
        print("Minority Core Correctly Classified Counts: ", minority_core_correctly_classified/all_min_count)
        print("Minority Spurious Correctly Classified Counts: ", minority_spurious_correctly_classified/all_min_count)
        print("Minority Generated for Core Correct: ", minority_of_core_correct_generated/all_min_count)
    
    print("=================================================")