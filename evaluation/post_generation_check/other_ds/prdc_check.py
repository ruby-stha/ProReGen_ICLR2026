# For MNIST Zigzag
import sys
import os
sys.path.append(f"{os.getcwd()}")
from prdc import compute_prdc
import torch
from torchvision import models as models
from data_handler.MNIST_Zigzag import MNIST_Zigzag
from data_handler.CorruptedCIFAR10 import CorruptedCIFAR10
from torch.utils.data import DataLoader
import torch.nn as nn
import numpy as np
import random
import argparse
from torchvision import transforms as T

def seed_everything(seed=55):
    random.seed(seed)
    os.environ['PYTHONASSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = True


def extract_embeddings (model, data_loader, embedding_dic, per_group_limit, device):
    curr_group_counts = [0 for _ in range(100)]
    for _, (images, labels) in enumerate(data_loader):
        spurious_labels = labels[1]
        core_labels = labels[0]
        images = images.to(device)
        
        group_label = (core_labels * 10) + spurious_labels
        random_embeddings = model(images)
        
        for i in range (len(random_embeddings)):
            curr_group_no = group_label[i].item()
            
            if curr_group_counts[curr_group_no] < per_group_limit:
                curr_group_counts[curr_group_no] += 1
                if curr_group_no in embedding_dic.keys():
                    embedding_dic[curr_group_no].append(random_embeddings[i].detach().cpu().numpy()) 
                else:
                    embedding_dic[curr_group_no] = [random_embeddings[i].detach().cpu().numpy()]
    for group_no in embedding_dic.keys():
        assert (len(embedding_dic[group_no]) == per_group_limit)
        
    return embedding_dic
    

def main ():
    parser = argparse.ArgumentParser()   
    parser.add_argument('--gen_paths', '-dp', nargs='+', required=True)
    args = parser.parse_args()
    
    dataset_name = "dataset_name" #{mnist_zigzag, corrupted_cifar10}
    real_data_folder = "path_to_oracle_dataset"
    gen_data_folders = args.gen_paths

    if dataset_name == "mnist_zigzag":
        transform_list = [
            T.Pad(2),
            T.ToTensor(),
            T.Normalize((0.5,), (0.5,))
        ]
    else: #corrupted_cifar10 or any other dataset not requiring padding
        transform_list = [
            T.ToTensor(),
            T.Normalize((0.5,), (0.5,))
        ]
    transform = T.Compose(transform_list)

    for gen_data_folder in gen_data_folders:
        seed=1225
        seed_everything(seed)
        batch_size = 128
        vgg16 = models.vgg16(pretrained=False) # Random embeddings as suggested in the paper for MNIST
        if dataset_name == "mnist_zigzag": #for grayscale dataset
            vgg16.features[0] = nn.Conv2d(1, 64, kernel_size=3, stride=1, padding=1) # change first conv layer to accept grayscale (1 channel)

        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        vgg16 = vgg16.to(device)
        vgg16.classifier = nn.Sequential(*list(vgg16.classifier.children())[:-3]) # only need features from fc2
        vgg16.eval()
        
        print("===========Real Folder: ", real_data_folder)
        print("===========Gen Folder: ", gen_data_folder)
        if dataset_name == "mnist_zigzag":
            real_dataset = MNIST_Zigzag (real_data_folder, transforms=transform, return_extra_tres=False)
            gen_dataset = MNIST_Zigzag (gen_data_folder, transforms=transform, return_extra_tres=False)
        elif dataset_name == "corrupted_cifar10":
            real_dataset = CorruptedCIFAR10(real_data_folder, transforms=transform)
            gen_dataset = CorruptedCIFAR10(gen_data_folder, transforms=transform)
        else:
            raise NotImplementedError(f"dataset not implemented.")
        
        real_dataloader = DataLoader(real_dataset, batch_size, shuffle = True, num_workers= 8, pin_memory=True, drop_last=False)
        gen_dataloader = DataLoader(gen_dataset, batch_size, shuffle = True, num_workers= 8, pin_memory=True, drop_last=False)
        
        real_embeddings = {}
        gen_embeddings = {}
        per_group_limit = 6000 if dataset_name == "mnist_zigzag" else 260 #260 for corrupted_cifar10
        
        real_embeddings = extract_embeddings(vgg16, real_dataloader, real_embeddings, per_group_limit, device)
        gen_embeddings = extract_embeddings(vgg16, gen_dataloader, gen_embeddings, per_group_limit, device)
        
        nearest_k = 5
        
        majority_embeddings_real = [] 
        majority_embeddings_gen = []
        
        minority_embeddings_real = []
        minority_embeddings_gen = []
        
        for group_no in gen_embeddings.keys():
            real_embedding_array = np.array (real_embeddings[group_no])
            gen_embedding_array = np.array (gen_embeddings[group_no])
            
            if group_no % 11 == 0:
                if len(majority_embeddings_gen) == 0:
                    majority_embeddings_real = real_embedding_array
                    majority_embeddings_gen = gen_embedding_array
                else:
                    majority_embeddings_real = np.concatenate((majority_embeddings_real, real_embedding_array))
                    majority_embeddings_gen = np.concatenate((majority_embeddings_gen, gen_embedding_array))
            else:
                if len(minority_embeddings_gen) == 0:
                    minority_embeddings_real = real_embedding_array
                    minority_embeddings_gen = gen_embedding_array
                else:
                    minority_embeddings_real = np.concatenate((minority_embeddings_real, real_embedding_array))
                    minority_embeddings_gen = np.concatenate((minority_embeddings_gen, gen_embedding_array))
                
        if len(majority_embeddings_gen) > 0:
            majority_metrics = compute_prdc(real_features=majority_embeddings_real,fake_features=majority_embeddings_gen,nearest_k=nearest_k)
            print (f"Overall majority: {majority_metrics}")
        if len(minority_embeddings_gen) > 0:
            minority_metrics = compute_prdc(real_features=minority_embeddings_real,fake_features=minority_embeddings_gen,nearest_k=nearest_k)
            print (f"Overall minority: {minority_metrics}")
    
if __name__ == "__main__":
    main ()

