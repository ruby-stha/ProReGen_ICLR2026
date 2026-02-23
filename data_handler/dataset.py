from data_handler.CMNIST import CMNIST
from data_handler.MNIST_Zigzag import MNIST_Zigzag
from data_handler.CorruptedCIFAR10 import CorruptedCIFAR10
from torch.utils.data import DataLoader
from typing import List, Union
from torchvision import transforms as T
import os
import torch
from torch.utils.data.sampler import WeightedRandomSampler


class MainDataset():
    def __init__(
        self,
        dataset_name: str,
        train_data_path: str,
        val_data_path: str,
        test_data_path: str,
        train_batch_size: int,
        val_batch_size: int,
        test_batch_size: int,
        retrieval_category: str = "generic",
        limit_each_core: int = None,
        bias_conflict_ratio: float = 1.0,
        resize: int = None,
        **kwargs
    ):
        self.dataset_name = dataset_name
        self.train_data_path = train_data_path
        self.val_data_path = val_data_path
        self.test_data_path = test_data_path
        self.train_batch_size = train_batch_size
        self.val_batch_size = val_batch_size
        self.test_batch_size = test_batch_size
        self.retrieval_category = retrieval_category
        self.limit_each_core = limit_each_core
        self.bias_conflict_ratio = bias_conflict_ratio
        self.resize = resize
        self.train_dataset = None
        self.val_dataset = None
        self.test_dataset = None
        self.kwargs = kwargs

    def setup(self) -> None:
        if self.dataset_name == "cmnist":
            transform = T.Compose([
                    T.Pad(2),
                    T.ToTensor(),
                    T.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
                ])
            return_sample_weights = self.kwargs.get("return_sample_weights", False)
            self.train_dataset = CMNIST(self.train_data_path, transforms=transform, retrieval_category=self.retrieval_category, limit_each_core=self.limit_each_core, return_sample_weights=return_sample_weights)
            self.val_dataset = CMNIST(self.val_data_path, transforms=transform, retrieval_category=self.retrieval_category, limit_each_core=self.limit_each_core, return_sample_weights=return_sample_weights)
            self.test_dataset = CMNIST(self.test_data_path, transforms=transform, retrieval_category=self.retrieval_category, limit_each_core=self.limit_each_core, return_sample_weights=return_sample_weights)
        elif self.dataset_name == "mnist_zigzag":
            if bool(self.kwargs["no_pad"]): #for oracle
                transform_list = [
                        T.ToTensor(),
                        T.Normalize((0.5,), (0.5,))
                    ]
            else:
                transform_list = [
                        T.Pad(2),
                        T.ToTensor(),
                        T.Normalize((0.5,), (0.5,))
                    ]
            transform = T.Compose(transform_list)
            send_normalized_info = self.kwargs.get("send_normalized_info", False)
            return_extra_tres = self.kwargs.get("return_extra_tres", False)
            self.train_dataset = MNIST_Zigzag(self.train_data_path, transforms=transform, retrieval_category=self.retrieval_category, limit_each_core=self.limit_each_core, return_extra_tres=return_extra_tres, send_normalized_info=send_normalized_info)
            self.val_dataset = MNIST_Zigzag(self.val_data_path, transforms=transform, retrieval_category=self.retrieval_category, limit_each_core=self.limit_each_core, return_extra_tres=return_extra_tres, send_normalized_info=send_normalized_info)
            self.test_dataset = MNIST_Zigzag(self.test_data_path, transforms=transform, retrieval_category=self.retrieval_category, limit_each_core=self.limit_each_core, return_extra_tres=return_extra_tres, send_normalized_info=send_normalized_info)
        elif self.dataset_name == "corrupted_cifar10":
            if bool(self.kwargs["oracle_training"]):
                train_transform = T.Compose([
                    T.RandomHorizontalFlip(),
                    T.ToTensor(),
                    T.Normalize(mean=(0.485, 0.456, 0.406),
                                std=(0.229, 0.224, 0.225))
                ])
                val_transform = T.Compose([
                    T.ToTensor(),
                    T.Normalize(mean=(0.485, 0.456, 0.406),
                                std=(0.229, 0.224, 0.225))
                ])
            else:
                train_transform = val_transform = T.Compose([
                    T.ToTensor(),
                    T.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
                ])
            self.train_dataset = CorruptedCIFAR10(self.train_data_path, transforms=train_transform, retrieval_category=self.retrieval_category, limit_each_core=self.limit_each_core)
            self.val_dataset = CorruptedCIFAR10(self.val_data_path, transforms=val_transform, retrieval_category=self.retrieval_category, limit_each_core=self.limit_each_core)
            self.test_dataset = CorruptedCIFAR10(self.test_data_path, transforms=val_transform, retrieval_category=self.retrieval_category, limit_each_core=self.limit_each_core)



    def train_dataloader(self, reweight = False, count_per_lbl = 10) -> DataLoader:
        if reweight:
            group_arr = torch.tensor(self.train_dataset.all_lbl0) * count_per_lbl + torch.tensor(self.train_dataset.all_lbl1)
            group_arr = group_arr.to(torch.int32)
            group_counts = torch.bincount(group_arr, minlength=len(torch.unique(group_arr)))  
            group_weights = 1.0 / group_counts.float()
            group_weights[torch.isinf(group_weights)] = 0
            weights = group_weights[group_arr]
            sampler = WeightedRandomSampler(weights, len(self.train_dataset.all_paths), replacement=True)
            return DataLoader(
                self.train_dataset,
                batch_size=self.train_batch_size,
                shuffle=False,
                sampler=sampler,
                num_workers=2
            )
        return DataLoader(
            self.train_dataset,
            batch_size=self.train_batch_size,
            shuffle=True,
            num_workers=2
        )

    def val_dataloader(self) -> Union[DataLoader, List[DataLoader]]:
        return DataLoader(
            self.val_dataset,
            batch_size=self.val_batch_size,
            shuffle=True,
            num_workers=2
        )
    
    def test_dataloader(self) -> Union[DataLoader, List[DataLoader]]:
        return DataLoader(
            self.test_dataset,
            batch_size=self.test_batch_size,
            shuffle=False,
            num_workers=2
        )
