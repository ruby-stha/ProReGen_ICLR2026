import blobfile as bf
from collections import defaultdict
import random
import os
from PIL import Image
from torchvision.transforms import functional as trans_fn

def get_subgroups(attr1_count=10, attr2_count=10):

    minority_map, majority_map = {}, {}

    for i in range(attr1_count):
        for j in range(attr2_count):
            if i == j:
                majority_map[(i,j)] = []
            else:
                minority_map[(i,j)] = []

    return majority_map, minority_map


def get_subgroup_files(subgroups, data_dir):

    for entry in sorted(bf.listdir(data_dir)):

        full_path = bf.join(data_dir, entry)
        ext = entry.split(".")[-1]

        if "." in entry and ext.lower() in ["jpg", "jpeg", "png", "gif"]:
            
            color, digit = entry.split('.')[0].split('_')[-1], entry.split('.')[0].split('_')[-2]

            key = (int(digit), int(color))
            
            if key in subgroups.keys():
                subgroups[key].append(full_path)

        elif bf.isdir(full_path):
            get_subgroup_files(subgroups, full_path)

    return subgroups


def get_parent_samples_for_min_groups(maj_groups, min_groups, per_subgroup_count, same_core=True):
    for (digit, color) in min_groups:

        for i in range(per_subgroup_count):

            parent = random.choice(maj_groups[(digit, digit)]) if same_core else random.choice(maj_groups[(color, color)])
            
            min_groups[(digit, color)].append(parent)


def get_parent_samples_for_maj_groups(maj_groups, min_groups, per_subgroup_count, same_core=True):
    possible_parents = defaultdict(list)
    for (digit, color), values in min_groups.items():
        possible_parents[digit if same_core else color].extend(values)

    for (digit, color) in maj_groups:

        for i in range(per_subgroup_count):

            parent = random.choice(possible_parents[digit]) if same_core else random.choice(possible_parents[color])
            
            maj_groups[(digit, color)].append(parent)


def resize_and_replace(root_path, img_size = 28):
    for filename in os.listdir(root_path):
        if filename.endswith('.jpg') or filename.endswith('.png'):
            # Load image
            input_path = os.path.join(root_path, filename)
            output_path = os.path.join(root_path, filename)
            img = Image.open(input_path)
            H,W = img.size
            if H > img_size:
                img = trans_fn.center_crop(img,  (img_size,img_size))
            elif H < img_size:
                img = trans_fn.resize(img,  (img_size,img_size))
            img.save(output_path)