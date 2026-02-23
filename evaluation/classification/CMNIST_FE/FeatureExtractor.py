from .types_ import *

class FeatureExtractor(nn.Module):
    """
    This file performs the encoding process of the Variational AutoEncoder.
    """
    def __init__(self,
                 data_channels: int,
                 img_hw: int,
                 latent_dim: int,
                 model_type: str):
        super().__init__()
        self.model_type = model_type
        if model_type == "mlp-simple":
            self.encoder = nn.Sequential(
                nn.Linear(data_channels * img_hw * img_hw, 100),
                nn.ReLU(),
                nn.Linear(100, 100),
                nn.ReLU(),
                nn.Linear(100, latent_dim),
                nn.ReLU()
            )
            self.linear_mu = nn.Linear(latent_dim,latent_dim)
            self.linear_var = nn.Linear(latent_dim,latent_dim)



    def forward(self, inp):
        if self.model_type == "mlp-simple":
            inp = inp.reshape(len(inp), -1)
            flattened = self.encoder(inp)
            mu = self.linear_mu(flattened)
            log_var = self.linear_var(flattened)
            return [mu, log_var]
        
