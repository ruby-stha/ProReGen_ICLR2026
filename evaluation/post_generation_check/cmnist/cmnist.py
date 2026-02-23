from torchvision import transforms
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


def make_dataset(dir, max_dataset_size=float("inf"), digit=None):
    images = []
    assert os.path.isdir(dir), '%s is not a valid directory' % dir
    for root, _, fnames in sorted(os.walk(dir, followlinks=True)):
        for fname in fnames:
            if is_image_file(fname):
                path = os.path.join(root, fname)
                if digit is not None:
                    fname_digit = int(fname.split("_")[-2])
                    if fname_digit == digit:
                        images.append(path)
                else:
                    images.append(path)
    random.shuffle(images)
    return images[:min(max_dataset_size, len(images))]


class CMNIST(Dataset):
    def __init__(self, path, ip_transforms=None, pad = True, digit=None):
        super().__init__()
        self.dir = path
        self.all_paths = make_dataset(self.dir, digit=digit)
        self.total_size = len(self.all_paths)
        if ip_transforms:
            self.img_transform = ip_transforms
        else:
            transform_list = []
            if pad:
                transform_list.append(transforms.Pad(18))
            transform_list.append(transforms.ToTensor())
            transform_list.append(transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)))
            self.img_transform = transforms.Compose(transform_list)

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
        lbl = int(path_split[-2]) #core
        lbl2 = int(path_split[-1].replace(".png", "")) #spurious
            
        return A, [lbl, lbl2]

    def __len__(self):
        return self.total_size