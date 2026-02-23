import sys
import os
sys.path.append(f"{os.getcwd()}")
from data_handler.MNIST_Zigzag import MNIST_Zigzag
from data_handler.CorruptedCIFAR10 import CorruptedCIFAR10
from models.feature_extractor_and_MLP import FeatureExtractor, MLP
from utils.main_utils import get_config_from_file
import torch
import argparse
from torchvision import transforms
from torch.utils.data import DataLoader


def load_data(name, path, transform):
    if name == 'mnist_zigzag':
        dataset = MNIST_Zigzag(path, transform, return_extra_tres=False)
    elif name == 'corrupted_cifar10':
        dataset = CorruptedCIFAR10(path, transform)
    return dataset

parser = argparse.ArgumentParser()   
parser.add_argument('--config', '-c',
                        dest="filename",
                        metavar='FILE',
                        help='path to the config file',
                        default='')
parser.add_argument('--data_path', '-dp', nargs='+', required=True)
args = parser.parse_args()
config= get_config_from_file(args)
lbl0_cls_ckpt_path = config['test_checkpoints']['lbl0_cls']
lbl1_cls_ckpt_path = config['test_checkpoints']['lbl1_cls']
device = 'cuda' if torch.cuda.is_available() else 'cpu'
n_classes = config['exp_params']['n_classes']
model = config['exp_params']['model']
latent_dim = config['exp_params']['latent_dim']
img_hw = config['data_params']['img_hw']
n_channels = config['data_params']['n_channels']
dataset_name = config['data_params']['dataset_name']

if dataset_name == 'corrupted_cifar10':
    transform_to_apply = transforms.Compose([
                        transforms.ToTensor(),
                        transforms.Normalize(mean=(0.485, 0.456, 0.406),
                                            std=(0.229, 0.224, 0.225))
                    ])
else:
    transform_to_apply = transforms.Compose([
                        transforms.ToTensor(), 
                        transforms.Normalize((0.5,),(0.5,)) if n_channels==1 else transforms.Normalize((0.5, 0.5, 0.5),(0.5, 0.5, 0.5))
                    ])

lbl1_feature_extractor = FeatureExtractor(model, latent_dim=latent_dim, 
                            img_hw = img_hw, data_channels=n_channels).to(device)
lbl2_feature_extractor = FeatureExtractor(model, latent_dim=latent_dim, 
                            img_hw = img_hw, data_channels=n_channels).to(device)
lbl1_cls_model = MLP(lbl1_feature_extractor.output_size, n_classes).to(device)
cls_checkpoint = torch.load(lbl0_cls_ckpt_path, map_location=device)
lbl1_feature_extractor.load_state_dict(cls_checkpoint['oracle_fe'])
lbl1_cls_model.load_state_dict(cls_checkpoint['oracle_cls'])
for param in lbl1_feature_extractor.parameters():
    param.requires_grad = False
for param in lbl1_cls_model.parameters():
    param.requires_grad = False
lbl1_feature_extractor.eval()
lbl1_cls_model.eval()


lbl2_cls_model = MLP(lbl2_feature_extractor.output_size, n_classes).to(device)
cls_checkpoint = torch.load(lbl1_cls_ckpt_path, map_location=device)
lbl2_feature_extractor.load_state_dict(cls_checkpoint['oracle_fe'])
lbl2_cls_model.load_state_dict(cls_checkpoint['oracle_cls'])
for param in lbl2_feature_extractor.parameters():
    param.requires_grad = False
for param in lbl2_cls_model.parameters():
    param.requires_grad = False
lbl2_feature_extractor.eval()
lbl2_cls_model.eval()


data_path = args.data_path

for ii, each_path in enumerate(data_path):
    dataset = load_data(dataset_name, each_path, transform_to_apply)
    test_dl = DataLoader(
            dataset,
            batch_size=250,
            shuffle=False,
            num_workers=2,
            drop_last=False
        )
    print("Path: ", each_path)
    predictor_percent = each_path.split("/")[-1]
    all_maj_count = 0
    all_min_count = 0

    majority_both_correctly_classified = 0
    majority_lbl0_correctly_classified = 0
    majority_lbl1_correctly_classified = 0
    minority_both_correctly_classified = 0
    minority_lbl0_correctly_classified = 0
    minority_lbl1_correctly_classified = 0

    all_correct_probs = []
    all_incorrect_probs = []

    for batch_idx, (images, [lbl0, lbl1]) in enumerate(test_dl): 
        img = images.to(device)
        lbl0 = lbl0.to(device)
        lbl1 = lbl1.to(device)
        lbl0_encodings = lbl1_feature_extractor(img).squeeze()
        lbl1_encodings = lbl2_feature_extractor(img).squeeze()

        lbl0_cls_output = lbl1_cls_model(lbl0_encodings).to(device)
        lbl1_cls_output = lbl2_cls_model(lbl1_encodings).to(device)

        lbl0_pred = torch.argmax(lbl0_cls_output,1)
        lbl1_pred = torch.argmax(lbl1_cls_output,1)

        # Conditions
        lbl0_eq_lbl0pred = lbl0 == lbl0_pred
        lbl1_eq_lbl1pred = lbl1 == lbl1_pred
        both_eq = lbl0_eq_lbl0pred & lbl1_eq_lbl1pred
        lbl0_eq_lbl1 = lbl0 == lbl1
        lbl0_ne_lbl1 = lbl0 != lbl1

        # Counts for cases where lbl0 == lbl1, majority
        all_maj_count+=torch.sum(lbl0_eq_lbl1).item()
        majority_lbl0_correctly_classified += torch.sum(lbl0_eq_lbl0pred & lbl0_eq_lbl1).item()
        majority_lbl1_correctly_classified += torch.sum(lbl1_eq_lbl1pred & lbl0_eq_lbl1).item()
        majority_both_correctly_classified += torch.sum(both_eq & lbl0_eq_lbl1).item()
        
        # Counts for cases where lbl0 != lbl1, minority
        all_min_count+=torch.sum(lbl0_ne_lbl1).item()
        minority_lbl0_correctly_classified += torch.sum(lbl0_eq_lbl0pred & lbl0_ne_lbl1).item()
        minority_lbl1_correctly_classified += torch.sum(lbl1_eq_lbl1pred & lbl0_ne_lbl1).item()
        minority_both_correctly_classified += torch.sum(both_eq & lbl0_ne_lbl1).item()

    print("All File Counts: ", all_maj_count+all_min_count)
    print("Maj count: ", all_maj_count)
    print("Min count: ", all_min_count)

    if all_maj_count > 0:
        print("Majority Both Correctly Classified Counts: ", majority_both_correctly_classified/all_maj_count)
        print("Majority lbl0 Correctly Classified Counts: ", majority_lbl0_correctly_classified/all_maj_count)
        print("Majority lbl1 Correctly Classified Counts: ", majority_lbl1_correctly_classified/all_maj_count)
    if all_min_count > 0:
        print("Minority Both Correctly Classified Counts: ", minority_both_correctly_classified/all_min_count)
        print("Minority lbl0 Correctly Classified Counts: ", minority_lbl0_correctly_classified/all_min_count)
        print("Minority lbl1 Correctly Classified Counts: ", minority_lbl1_correctly_classified/all_min_count)

    print("=================================================")