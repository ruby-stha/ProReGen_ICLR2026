import torch
import torchvision
import torch.nn as nn
import pickle
import sys
import os
sys.path.append(f"{os.getcwd()}")
from models.resnet import resnet50
import torchvision.models as models

def load_state_dict(model, fname):
    """
    Set parameters converted from Caffe models authors of VGGFace2 provide.
    See https://www.robots.ox.ac.uk/~vgg/data/vgg_face2/.

    Arguments:
        model: model
        fname: file name of parameters converted from a Caffe model, assuming the file format is Pickle.
    """
    with open(fname, 'rb') as f:
        weights = pickle.load(f, encoding='latin1')

    own_state = model.state_dict()
    for name, param in weights.items():
        if name in own_state:
            try:
                own_state[name].copy_(torch.from_numpy(param))
            except Exception:
                raise RuntimeError('While copying the parameter named {}, whose dimensions in the model are {} and whose '\
                                   'dimensions in the checkpoint are {}.'.format(name, own_state[name].size(), param.size()))
        else:
            raise KeyError('unexpected key "{}" in state_dict'.format(name))

class Identity(torch.nn.Module):
    def __init__(self):
        super().__init__()
    def forward(self, x):
        return x

class FeatureExtractor(torch.nn.Module):
    def __init__(self, model, weight_file=None, **kwargs):
        super().__init__()
        self.model = model
        if model == 'densenet121':
            self.feat_extract = torchvision.models.densenet121(pretrained=True)
            self.feat_extract.classifier = Identity()
            self.output_size = 1024
        elif model == 'resnet_vgg':
            N_IDENTITY = 8631
            model = resnet50(num_classes=N_IDENTITY, include_top=False)
            load_state_dict(model, weight_file)
            self.feat_extract = model
            self.output_size = 2048
        elif model == 'mlp-simple':
            self.feat_extract = nn.Sequential(
                nn.Linear(kwargs["data_channels"] * kwargs["img_hw"] * kwargs["img_hw"], 100),
                nn.ReLU(),
                nn.Linear(100, 100),
                nn.ReLU(),
                nn.Linear(100, kwargs["latent_dim"]),
                nn.ReLU()
            )
            self.output_size = kwargs["latent_dim"]
        elif model == 'resnet_18':
            resnet18 = models.resnet18(weights="IMAGENET1K_V1")
            resnet18.conv1 = nn.Conv2d(
                3, 64, kernel_size=3, stride=1, padding=1, bias=False
            )
            resnet18.maxpool = nn.Identity()
            self.output_size = resnet18.fc.in_features
            self.feat_extract = nn.Sequential(*list(resnet18.children())[:-1])            
    
    def forward(self, x):
        if self.model == 'mlp-simple':
            x=x.view(x.shape[0],-1)
        return self.feat_extract(x)

class MLP(nn.Module):
    def __init__(self, latent_dim, num_classes = 10):
        super().__init__()
        self.classifier = nn.Linear(latent_dim, num_classes)
        
    def forward(self, z):
        return self.classifier(z)


