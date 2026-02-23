import torch
from torch import nn
from typing import List

# General functionality
def initialize_weights(module):
    """Initialize weights for Conv2d, ConvTranspose2d, BatchNorm2d, and GroupNorm layers."""
    for m in module.modules():
        if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
            nn.init.normal_(m.weight, 0.0, 0.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.BatchNorm2d):
            nn.init.normal_(m.weight, 1.0, 0.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)


class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, ch_without_cond):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1)
        self.norm1 = nn.GroupNorm(8, out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1)
        self.norm2 = nn.GroupNorm(8, out_channels)
        self.skip = nn.Conv2d(ch_without_cond, out_channels, 1) if in_channels != out_channels else nn.Identity()

    def forward(self, x, t_res, covariate):
        identity = self.skip(x)
        B, _, H, W= x.shape
        if t_res.dim()!=x.dim():
            t_res = t_res.view(B, -1, 1, 1).expand(B, -1, H, W)
        if covariate.dim()!=x.dim():
            covariate = covariate.view(B, -1, 1, 1).expand(B, -1, H, W)
        x = torch.cat([x, t_res, covariate], dim=1)
        out = self.relu(self.norm1(self.conv1(x)))
        out = self.norm2(self.conv2(out))
        out += identity
        return out

class ExpansionResNetBlocks(nn.Module):
    def __init__(self, img_channels, t_res_dim, mid_channels=64, reduce_ch = True):
        super().__init__()
        if reduce_ch:
            mid_channels2 = int(mid_channels/2)
        else:
            mid_channels2 = int(mid_channels*2)
        self.relu = nn.ReLU(inplace=True)
        self.block1 = ResidualBlock(img_channels + t_res_dim*2, mid_channels, img_channels)
        self.block2 = ResidualBlock(mid_channels + t_res_dim*2, mid_channels2, mid_channels)
        self.finalConv = nn.Conv2d(mid_channels2, img_channels, 3, padding=1)

    def forward(self, x, t_res, covariate):
        x = self.block1(x, t_res, covariate)
        x = self.relu(x)
        x = self.block2(x, t_res, covariate)
        x = self.relu(x)
        x = self.finalConv(x)
        return x


class VAEEncode(nn.Module):
    """
    This file performs the encoding process of the Variational AutoEncoder.
    """
    def __init__(self,
                 data_channels: int,
                 img_channels: int,
                 latent_dim: int,
                 final_encoder_size: int,
                 n_channels: List[int],
                 kernel_size = 7,
                 t_res_dim = 10,
                 minority_approach = None,
                 dataset_name = None):
        super().__init__()
        padding = kernel_size // 2
        self.t_res_dim = t_res_dim
        self.minority_approach = minority_approach
        if minority_approach is not None:
            if minority_approach == "general_formulation_resnetstyle":
                self.net = ExpansionResNetBlocks(img_channels, t_res_dim, mid_channels=32, reduce_ch=False)
            elif self.minority_approach == "additive_formulation":
                start_ch = img_channels + t_res_dim
                if dataset_name == 'cmnist':
                    self.net = nn.Sequential(
                        nn.Conv2d(start_ch, 32, 3, padding=1),
                        nn.GroupNorm(8, 32),
                        nn.ReLU(inplace=True),

                        nn.Conv2d(32, 64, 3, padding=1),
                        nn.GroupNorm(8, 64),
                        nn.ReLU(inplace=True),

                        nn.Conv2d(64, img_channels, 3, padding=1),
                    )
                elif dataset_name == 'mnist_zigzag':
                    self.net = nn.Sequential(
                        nn.Conv2d(start_ch, 64, 3, padding=1),

                        nn.Conv2d(64, 64, 3, padding=1),
                        nn.ReLU(inplace=True),
                        nn.Conv2d(64, 64, 3, padding=1),

                        nn.Conv2d(64, 64, 3, padding=1),
                        nn.ReLU(inplace=True),
                        nn.Conv2d(64, 64, 3, padding=1),

                        nn.Conv2d(64, img_channels, 3, padding=1)
                    )
                else:
                    raise ValueError(f"No implementation for dataset={dataset_name} in minority approach={self.minority_approach}")
            else:
                raise ValueError(f"Unknown minority approach={self.minority_approach}")
        
        layers = []
        for out in n_channels:
            layers.append(
                nn.Sequential(
                    nn.Conv2d(in_channels=data_channels, out_channels=out, kernel_size=kernel_size, stride=2, padding=padding),
                    nn.BatchNorm2d(out),
                    nn.ReLU(inplace=True))
            )
            data_channels = out

        self.tanh = nn.Tanh()    
        self.encoder = nn.Sequential(*layers)
        self.final_encoder_size = final_encoder_size
        self.linear_mu = nn.Linear(n_channels[-1]*self.final_encoder_size, latent_dim)
        self.linear_var = nn.Linear(n_channels[-1]*self.final_encoder_size, latent_dim)

    def forward(self, inp, labels, run_for="majority", t_res=None, modified_label_map= None):
        net_op = None
        if modified_label_map is None:
            modified_label_map = labels.view(inp.size(0), -1, 1, 1).expand(-1, -1, inp.size()[2],inp.size()[3])
        if run_for == "majority" or run_for == "naive":
            x = torch.cat((inp, modified_label_map), dim=1)
            flattened = torch.flatten(self.encoder(x), start_dim=1)
        elif run_for == "minority":
            if t_res.dim()!=inp.dim():
                t_res = t_res.view(-1, self.t_res_dim, 1, 1).expand(-1, self.t_res_dim, inp.size()[2],inp.size()[3])
            if self.minority_approach == "general_formulation_resnetstyle":
                net_op = self.tanh(self.net(inp, t_res, modified_label_map))
            elif self.minority_approach == "additive_formulation":
                x = torch.cat((inp, t_res), dim=1)
                net_op = self.tanh(self.net(x))
            net_op_cat_covariate = torch.cat((net_op, modified_label_map), dim=1)
            flattened = torch.flatten(self.encoder(net_op_cat_covariate), start_dim=1)
        else:
            raise ValueError(f"Unknown run_for={run_for}")
        mu = self.linear_mu(flattened)
        log_var = self.linear_var(flattened)
        return [mu, log_var, net_op]


class VAEDecode(nn.Module):
    """
    This file performs the decoding process of the Variational AutoEncoder.
    Decoder with expansion units.
    """
    def __init__(self,
                 latent_dim=32, #Will be 32+n_labels in conditional version
                 img_channels=3,
                 final_encoder_size=1,
                 n_channels=[32, 64, 128, 256, 512],
                 minority_approach=None,
                 t_res_dim=0,
                 img_H_W=32,
                 dataset_name = None):
        super().__init__()
        self.minority_approach = minority_approach
        self.img_channels = img_channels
        self.img_H_W = img_H_W
        self.t_res_dim = t_res_dim
        self.final_encoder_size = final_encoder_size
        self.n_channels = n_channels
        layers = []
        self.decoder_input = nn.Linear(latent_dim, n_channels[-1] * self.final_encoder_size)
        n_channels.reverse()
        for i in range(len(n_channels) - 1):
            layers.append(
                nn.Sequential(
                    nn.ConvTranspose2d(in_channels=n_channels[i],
                                    out_channels=n_channels[i + 1],
                                    kernel_size=3,
                                    stride=2,
                                    padding=1,
                                    output_padding=1),
                    nn.BatchNorm2d(n_channels[i + 1]),
                    nn.ReLU())
            )

        layers.append(
            nn.Sequential(
                nn.ConvTranspose2d(n_channels[-1],
                                n_channels[-1],
                                kernel_size=3,
                                stride=2,
                                padding=1,
                                output_padding=1),
                nn.BatchNorm2d(n_channels[-1]),
                nn.ReLU(),
                nn.Conv2d(in_channels=n_channels[-1], out_channels=img_channels, kernel_size=3, padding=1),
            ))
        self.decoder = nn.Sequential(*layers)
        self.tanh = nn.Tanh()
        self.relu = nn.ReLU()
        
        if self.minority_approach is not None:
            if self.minority_approach == "general_formulation_resnetstyle":
                self.net = ExpansionResNetBlocks(img_channels, t_res_dim)
            elif self.minority_approach == "additive_formulation":
                start_ch = img_channels + t_res_dim
                if dataset_name == 'cmnist':
                    self.net = nn.Sequential(
                        nn.Conv2d(start_ch, 64, 3, padding=1),
                        nn.GroupNorm(8, 64),
                        nn.ReLU(inplace=True),

                        nn.Conv2d(64, 32, 3, padding=1),
                        nn.GroupNorm(8, 32),
                        nn.ReLU(inplace=True),

                        nn.Conv2d(32, img_channels, 3, padding=1),
                    )
                elif dataset_name == 'mnist_zigzag':
                    self.net = nn.Sequential(
                        nn.Conv2d(start_ch, 64, 3, padding=1),

                        nn.Conv2d(64, 64, 3, padding=1),
                        nn.ReLU(inplace=True),
                        nn.Conv2d(64, 64, 3, padding=1),

                        nn.Conv2d(64, 64, 3, padding=1),
                        nn.ReLU(inplace=True),
                        nn.Conv2d(64, 64, 3, padding=1),

                        nn.Conv2d(64, img_channels, 3, padding=1)
                    )
                else:
                    raise ValueError(f"No implementation for dataset={dataset_name} in minority approach={self.minority_approach}")
            else:
                raise ValueError(f"Unknown minority approach={self.minority_approach}")


    def forward(self, z, run_for="majority", t_res=None, labels=None):
        decoder_in = self.decoder_input(z)
        decoder_in = decoder_in.view(-1, self.n_channels[0], self.final_encoder_size, self.final_encoder_size)
        decoder_op = self.decoder(decoder_in)
        decoder_op_with_tan = self.tanh(decoder_op)
        decoder_residual = None
        if run_for == "majority" or run_for == "naive":
            final_op = decoder_op_with_tan
        elif run_for == "minority":
            if t_res.dim() == 4:
                t_map = t_res
            else:
                t_map = t_res.view(-1, self.t_res_dim, 1, 1).expand(-1, self.t_res_dim, self.img_H_W, self.img_H_W)
            
            if labels.dim() == 4:
                x1_map = labels
            else:
                x1_map = labels.view(-1, self.t_res_dim, 1, 1).expand(-1, self.t_res_dim, self.img_H_W, self.img_H_W)
            
            if self.minority_approach == "general_formulation_resnetstyle":
                final_op = self.tanh(self.net(self.relu(decoder_op), t_map, x1_map))
            elif self.minority_approach == "additive_formulation":
                core_plus = torch.cat([self.relu(decoder_op), t_map], dim=1)
                decoder_residual = self.net(core_plus)
                final_op = self.tanh(decoder_op_with_tan + decoder_residual)
        else:
            raise ValueError(f"Unknown run_for={run_for}")
        return final_op, decoder_residual

