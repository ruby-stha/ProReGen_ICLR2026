import random
from PIL import Image
import os
from torch.utils.data import Dataset

IMG_EXTENSIONS = [
    '.jpg', '.JPG', '.jpeg', '.JPEG',
    '.png', '.PNG', '.ppm', '.PPM', '.bmp', '.BMP',
    '.tif', '.TIF', '.tiff', '.TIFF', '.webp',
]


def is_image_file(filename):
    return any(filename.endswith(extension) for extension in IMG_EXTENSIONS)


def make_dataset(dir, retrieval_category, max_dataset_size=float("inf")):
    images = []
    all_lbl1 = []
    all_lbl2 = []
    assert os.path.isdir(dir), '%s is not a valid directory' % dir
    for root, _, fnames in sorted(os.walk(dir, followlinks=True)):
        for fname in fnames:
            if is_image_file(fname):
                path = os.path.join(root, fname)
                lbl1 = int(fname.split("_")[-2])
                lbl2 = int(fname.split("_")[-1].split(".")[0])
                if retrieval_category=='majority' and lbl1==lbl2:
                    images.append(path)
                    all_lbl1.append(lbl1)
                    all_lbl2.append(lbl2)
                elif retrieval_category=='minority' and lbl1!=lbl2:
                    images.append(path)
                    all_lbl1.append(lbl1)
                    all_lbl2.append(lbl2)
                elif retrieval_category=='generic':
                    images.append(path)
                    all_lbl1.append(lbl1)
                    all_lbl2.append(lbl2)
                    
    print ("Total images loaded = ", len(images))
    return images[:min(max_dataset_size, len(images))], all_lbl1, all_lbl2

def make_dataset_with_lbl1_limit(dir, retrieval_category, limit_each_lbl1, max_dataset_size=float("inf")):
    images = []
    all_lbl1 = []
    all_lbl2 = []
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
                        all_lbl1.append(lbl1)
                        all_lbl2.append(lbl2)
                    elif retrieval_category=='minority' and lbl1!=lbl2:
                        count_each[int(lbl1)]+=1
                        images.append(path)
                        all_lbl1.append(lbl1)
                        all_lbl2.append(lbl2)
                    elif retrieval_category=='generic':
                        count_each[int(lbl1)]+=1
                        images.append(path)
                        all_lbl1.append(lbl1)
                        all_lbl2.append(lbl2)
                        
    print ("Total images loaded = ", len(images))
    return images[:min(max_dataset_size, len(images))]

class CorruptedCIFAR10(Dataset):
    def __init__(self, path, transforms, retrieval_category='generic', limit_each_lbl1 = None, customized_path_list=None):
        super().__init__()
        if customized_path_list:
            self.all_paths = customized_path_list
        else:
            self.dir = path
            if limit_each_lbl1:
                self.all_paths = make_dataset_with_lbl1_limit(self.dir, retrieval_category, limit_each_lbl1)
            else:
                self.all_paths, self.all_lbl0, self.all_lbl1 = make_dataset(self.dir, retrieval_category)
        self.total_size = len(self.all_paths)
        self.img_transform = transforms
        

    def __getitem__(self, index):
        A_path = self.all_paths[index]
        return self.getitem_by_path(A_path)

    def getitem_by_path(self, A_path):
        try:
            A_img = Image.open(A_path).convert('RGB')
        except OSError as err:
            print(err)
            return self.__getitem__(random.randint(0, len(self) - 1))

        # apply image transformation
        A = self.img_transform(A_img)
        path_split = A_path.split("_")
        lbl1 = int(path_split[-2])
        lbl2 = int(path_split[-1].split(".")[0])
        return A, [lbl1, lbl2]

    def __len__(self):
        return self.total_size