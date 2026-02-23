from .vae_encode_decode import VAEEncode, VAEDecode
import torch
from torch import nn, Tensor
from torch.nn import functional as F
from typing import List
from lpips import LPIPS

class VAEMain(nn.Module):
    """
    This is the main VAE file. The VAE variant that is used is Beta-VAE.
    """
    def __init__(self,
                 data_channels: int,
                 latent_dim: int,
                 final_encoder_size: int,
                 use_labels = False,
                 n_labels = 2,
                 n_values_per_lbl = 10,
                 kernel_size = 7,
                 t_res_dim = 0,
                 minority_approach = None,
                 n_channels=[32, 64, 128, 256, 512],
                 img_HW=32,
                 addn_enc_dims = None,
                 addn_dec_dims = None,
                 dataset_name = None,
                 **kwargs):
        super().__init__()
        self.latent_dim = latent_dim
        self.data_channels = data_channels
        self.minority_approach = minority_approach
        if addn_enc_dims == None:
            addn_enc_dims = n_labels*n_values_per_lbl
        if addn_dec_dims == None:
            addn_dec_dims = n_labels*n_values_per_lbl
        if use_labels:
            self.encoder = VAEEncode(data_channels + addn_enc_dims, data_channels, latent_dim, final_encoder_size, 
                                    n_channels, kernel_size, t_res_dim, minority_approach, dataset_name)
            self.decoder = VAEDecode(latent_dim + addn_dec_dims, data_channels, final_encoder_size, n_channels, 
                                    minority_approach, t_res_dim, img_HW, dataset_name)
        else:
            pass
        self.use_labels = use_labels
        self.perceptual_loss_fn = LPIPS(net='alex') 


    # This method performs reparameterization using the mean and variance produced by the encoder.
    def reparameterization_trick(self, mu: Tensor, log_var: Tensor) -> Tensor:
        std = torch.exp(0.5 * log_var)
        epsilon = torch.randn_like(std)
        return mu + epsilon * std


    # This method performs three important VAE steps: encoding, reparameterization, and decoding.
    def forward(self, inp: Tensor, labels = None, run_for = "majority", t_res=None, modified_label_map= None) -> List[Tensor]:
        mu, log_var, _ = self.encoder(inp, labels, run_for, t_res, modified_label_map)
        z = self.reparameterization_trick(mu, log_var)
        if self.use_labels:
            z = torch.cat ((z, labels), dim = 1)
        decoder_op, _ = self.decoder(z, run_for, t_res, labels)
        return [decoder_op, inp[:,:self.data_channels,:,:], mu, log_var]
            

    # This method computes the loss function of VAE. It includes two main losses:
    # Reconstruction Loss: The mean square error between the raw data and the decoded data.
    # KL Divergence: It indicates how different our latent distribution is from standard gaussian
    #                distribution N(0,1).
    def loss_function(self,
                      *args,
                      **kwargs) -> dict:
        reconstructed_data = args[0]
        inp = args[1]
        
        assert (reconstructed_data.shape[1] == inp.shape[1]) #color dimension should alwqys match
        
        mu = args[2]
        log_var = args[3]
        beta = kwargs['beta']
        reconstruction_loss = torch.mean(torch.mean(F.mse_loss(reconstructed_data, inp, reduction="none"),
                                                   dim=(1, 2, 3)))
        kld_loss = torch.mean(-0.5 * torch.mean(1 + log_var - mu ** 2 - log_var.exp(), dim=1), dim=0)
        kld_loss = kld_loss * beta
        loss = reconstruction_loss + kld_loss
        perc_loss = kwargs['perc_loss_wt']*torch.mean(self.perceptual_loss_fn(reconstructed_data, inp))
        loss = loss + perc_loss

        return {'loss': loss, 'Reconstruction_Loss': reconstruction_loss.detach(), 'KLD': kld_loss.detach(), 'Perc_Loss': perc_loss.detach()}

    # This method takes as input any raw data tensor and returns the VAE decoded data.
    def generate(self, x: Tensor, labels = None, run_for = "majority", t_res=None, modified_label_map= None):
        if self.use_labels:
            return self(x, labels, run_for, t_res, modified_label_map)[0]
        else:
            pass

    # This method simply returns the count of latent dimensions.
    def get_latent_dim(self):
        return self.latent_dim