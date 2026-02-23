import random
from PIL import Image
import os
from torch.utils.data import Dataset
import pandas as pd
import torch
from utils.main_utils import normalize_minus1_to_1

IMG_EXTENSIONS = [
    '.jpg', '.JPG', '.jpeg', '.JPEG',
    '.png', '.PNG', '.ppm', '.PPM', '.bmp', '.BMP',
    '.tif', '.TIF', '.tiff', '.TIFF', '.webp',
]


def is_image_file(filename):
    return any(filename.endswith(extension) for extension in IMG_EXTENSIONS)


def make_dataset(dir, retrieval_category, max_dataset_size=float("inf")):
    images = []
    all_lbl0 = []
    all_lbl1 = []
    assert os.path.isdir(dir), '%s is not a valid directory' % dir
    for root, _, fnames in sorted(os.walk(dir, followlinks=True)):
        for fname in fnames:
            if is_image_file(fname):
                path = os.path.join(root, fname)
                lbl1 = int(fname.split("_")[-2])
                lbl2 = int(fname.split("_")[-1].split(".")[0])
                if retrieval_category=='majority' and lbl1==lbl2:
                    images.append(path)
                    all_lbl0.append(lbl1)
                    all_lbl1.append(lbl2)
                elif retrieval_category=='minority' and lbl1!=lbl2:
                    images.append(path)
                    all_lbl0.append(lbl1)
                    all_lbl1.append(lbl2)
                elif retrieval_category=='generic':
                    images.append(path)
                    all_lbl0.append(lbl1)
                    all_lbl1.append(lbl2)
    print ("Total images loaded = ", len(images))
    return images[:min(max_dataset_size, len(images))], all_lbl0, all_lbl1

def make_dataset_with_digit_limit(dir, retrieval_category, limit_each_lbl1, max_dataset_size=float("inf")):
    images = []
    count_each = {0:0, 1:0, 2:0, 3:0, 4:0, 5:0, 6:0, 7:0, 8:0, 9:0}
    assert os.path.isdir(dir), '%s is not a valid directory' % dir
    for root, _, fnames in sorted(os.walk(dir, followlinks=True)):
        for fname in fnames:
            if is_image_file(fname):
                path = os.path.join(root, fname)
                lbl1 = int(fname.split("_")[-2])
                lbl2 = int(fname.split("_")[-1].split(".")[0])
                if count_each[int(lbl1)] < limit_each_lbl1:
                    if retrieval_category=='majority' and lbl1==lbl2:
                        count_each[int(lbl1)]+=1
                        images.append(path)
                    elif retrieval_category=='minority' and lbl1!=lbl2:
                        count_each[int(lbl1)]+=1
                        images.append(path)
                    elif retrieval_category=='generic':
                        count_each[int(lbl1)]+=1
                        images.append(path)

    print ("Total images loaded = ", len(images))
    return images[:min(max_dataset_size, len(images))]


class MNIST_Zigzag(Dataset):
    def __init__(self, path, transforms, retrieval_category='generic', limit_each_lbl1 = None, customized_path_list=None, return_extra_tres=True, send_normalized_info=False):
        super().__init__()
        self.return_extra_tres = return_extra_tres
        if customized_path_list:
            self.all_paths = customized_path_list
        else:
            self.dir = path
            if limit_each_lbl1:
                self.all_paths = make_dataset_with_digit_limit(self.dir, retrieval_category, limit_each_lbl1)
            else:
                self.all_paths, self.all_lbl0, self.all_lbl1 = make_dataset(self.dir, retrieval_category)
        if self.return_extra_tres:
            self.zigzag_info = pd.read_csv(f"{self.dir}/_zigzag_metadata.csv")
        self.total_size = len(self.all_paths)
        self.img_transform = transforms
        self.send_normalized_info = send_normalized_info
        

    def __getitem__(self, index):
        A_path = self.all_paths[index]
        return self.getitem_by_path(A_path)

    def getitem_by_path(self, A_path):
        try:
            A_img = Image.open(A_path)
        except OSError as err:
            print(err)
            return self.__getitem__(random.randint(0, len(self) - 1))

        # apply image transformation
        A = self.img_transform(A_img)
        path_split = A_path.split("_")
        lbl1 = int(path_split[-2])
        lbl2 = int(path_split[-1].split(".")[0])

        if self.return_extra_tres:
            pad = 2
            if lbl2 == 1:
                c0 = self.zigzag_info.loc[self.zigzag_info["filename"] == A_path.split("/")[-1], "c0"].values[0]
                r0 = self.zigzag_info.loc[self.zigzag_info["filename"] == A_path.split("/")[-1], "r0"].values[0]
                c1 = self.zigzag_info.loc[self.zigzag_info["filename"] == A_path.split("/")[-1], "c1"].values[0]
                r1 = self.zigzag_info.loc[self.zigzag_info["filename"] == A_path.split("/")[-1], "r1"].values[0]
                other_info = torch.tensor([c0, r0, c1, r1]) + pad
            else:
                other_info = torch.tensor([13, 13, 13, 13]) + pad
            if bool(self.send_normalized_info):
                other_info_normalized = normalize_minus1_to_1(other_info, -3, 33)
                return A, [[lbl1, lbl2, other_info_normalized], [lbl1, lbl2, other_info]]
            return A, [lbl1, lbl2, other_info]
        else:
            return A, [lbl1, lbl2]

    def __len__(self):
        return self.total_size