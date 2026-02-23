import sys
sys.path.append("..")
from .types_ import *
from .FeatureExtractor import FeatureExtractor


class FE_Initializer(nn.Module):
    def __init__(self,
                 data_channels: int,
                 img_hw: int,
                 latent_dim: int,
                 model_type: str,
                 **kwargs):
        super().__init__()
        self.latent_dim = latent_dim
        self.encoder = FeatureExtractor(data_channels, img_hw, latent_dim, model_type)
        self.model_type = model_type