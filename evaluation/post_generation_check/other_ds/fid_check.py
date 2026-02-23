import os
import shutil
import tempfile
import torch
from pytorch_fid import fid_score
import pandas as pd
from sklearn.model_selection import train_test_split
import argparse

def fill_temp_folder_by_data(path, CS_maj, CS_min, limit=None):
    core_spur_groups = [[0,0],[1,1]]
    count_maj = 0
    count_min = 0
    
    majority_limit = 12000 #for MNIST Zigzag; 1300 for Corrupted-CIFAR10
    minority_limit = 12000 #for MNIST Zigzag; 5200 for Corrupted-CIFAR10

    all_images = []
    all_core_labels = []
    all_spurious_labels = []
    for root, _, fnames in sorted(os.walk(path, followlinks=True)):
        for fname in fnames:
            if fname.endswith('.jpg') or fname.endswith('.png'):
                splitted_gen_file= fname.split("_")
                core = int(splitted_gen_file[-2])
                spurious = int(splitted_gen_file[-1].split(".")[0])
                
                all_images.append(os.path.join(root, fname))
                all_core_labels.append(core)
                all_spurious_labels.append(spurious)
    
    if len(all_images) > limit: #25000
        df = pd.DataFrame({'images': all_images, 
                                'core_labels': all_core_labels, 
                                'spurious_labels': all_spurious_labels})
            
        all_images, _, core_samples, _, spurious_samples, _ = \
                train_test_split(df['images'], 
                                df['core_labels'], df['spurious_labels'],
                                train_size=limit, stratify=df[['core_labels', 'spurious_labels']], random_state=42)
    
    for fname in all_images:
        if fname.endswith('.jpg') or fname.endswith('.png'):
            path = fname
            splitted_gen_file= fname.split("_")
            core = int(splitted_gen_file[-2])
            spurious = int(splitted_gen_file[-1].split(".")[0])
            if core == spurious:
                core = spurious = 0 #majority case
            else:
                core = spurious = 1 # minority case
            if core == core_spur_groups[0][0] and spurious == core_spur_groups[0][1]:
                if (majority_limit is None) or (count_maj <=majority_limit-1):
                    count_maj+=1
                    shutil.copy(path, CS_maj)
            elif core == core_spur_groups[1][0] and spurious == core_spur_groups[1][1]:
                if (minority_limit is None) or (count_min <=minority_limit-1):
                    count_min+=1
                    shutil.copy(path, CS_min)
    return count_maj, count_min

def get_fids(path, device, limit):
    bs = limit if limit < 50 else 50
    fid_val = fid_score.calculate_fid_given_paths(path,
                    bs,device,2048,1)
    return fid_val

def run_fid_gen_process(path_to_gen_data, real_temp_dir_maj_grp, real_temp_dir_min_grp, device, limit):
    print("Data path:")
    print(path_to_gen_data)
    gen_temp_dir_maj_grp = tempfile.mkdtemp()
    gen_temp_dir_min_grp = tempfile.mkdtemp()
    
    count_maj, count_min = fill_temp_folder_by_data(path_to_gen_data, gen_temp_dir_maj_grp, gen_temp_dir_min_grp, limit=limit)

    print("Majority gen data count: ", count_maj)
    print("Minority gen data count: ", count_min)

    if count_maj > 0:
        fid_val_maj = get_fids([real_temp_dir_maj_grp, gen_temp_dir_maj_grp], device, limit)
        print(" - maj: ", fid_val_maj)
    if count_min > 0:
        fid_val_min = get_fids([real_temp_dir_min_grp, gen_temp_dir_min_grp], device, limit)
        print(" - min: ", fid_val_min)
    
    shutil.rmtree(gen_temp_dir_maj_grp)
    shutil.rmtree(gen_temp_dir_min_grp)


parser = argparse.ArgumentParser()   
parser.add_argument('--gen_paths', '-dp', nargs='+', required=True)
args = parser.parse_args()
# Real Data
device = torch.device('cuda' if (torch.cuda.is_available()) else 'cpu')
limit = 24000 #Don't change this even if you're generating only minority. this is mainly for limiting selection of oracle images 
real_temp_dir_maj_grp = tempfile.mkdtemp()
real_temp_dir_min_grp = tempfile.mkdtemp()

by_data = True
if by_data:
    path_to_real = "path_to_oracle_dataset"
    fill_temp_folder_by_data(path_to_real, real_temp_dir_maj_grp, real_temp_dir_min_grp, limit=limit)

print("Path To Real: ", path_to_real)
print("Analyzing using "+ str(limit)+ " data")
print("==================================================================")

gen_paths=args.gen_paths
for path_to_gen_data in gen_paths:
    run_fid_gen_process(path_to_gen_data, real_temp_dir_maj_grp, real_temp_dir_min_grp, device, limit)

shutil.rmtree(real_temp_dir_maj_grp)
shutil.rmtree(real_temp_dir_min_grp)