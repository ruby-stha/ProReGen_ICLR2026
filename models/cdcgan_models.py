import torch.nn as nn
import torch.nn.functional as F
import torch

# General functionality
def initialize_weights(module):
    """Initialize weights for Conv2d, ConvTranspose2d, and BatchNorm2d layers."""
    for m in module.modules():
        if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
            nn.init.normal_(m.weight, 0.0, 0.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.BatchNorm2d):
            nn.init.normal_(m.weight, 1.0, 0.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)

##-------------------------------------------------------------------------------
# 32x32 Generator and corresponding Discriminator | Naive Training
##-------------------------------------------------------------------------------
class Generator_32x32_naive(nn.Module):
    def __init__(self, hidden_dim, n_lbls, img_channels=3, img_H_W=32) -> None:
        super().__init__()
        self.img_H_W = img_H_W
        self.n_lbls = n_lbls

        self.hidden_dim = hidden_dim + n_lbls
        self.fc1 = nn.Linear(self.hidden_dim, 256 * 8 * 8)

        self.core = nn.Sequential(
            nn.BatchNorm2d(256),
            nn.ReLU(True),

            nn.ConvTranspose2d(256, 128, 4, 2, 1),
            nn.BatchNorm2d(128),
            nn.ReLU(True),

            nn.ConvTranspose2d(128, 64, 4, 2, 1),
            nn.BatchNorm2d(64),
            nn.ReLU(True)
        )
        self.last_conv = nn.Conv2d(64, img_channels, 3, 1, 1)
        
        self.tanh = nn.Tanh()
        self.apply(initialize_weights)

    def _labels_to_onehot(self, labels: torch.Tensor) -> torch.Tensor:

        if labels is None:
            raise ValueError("labels must be provided (int or one-hot)")
        if labels.dim() == 1 or (labels.dim() == 2 and labels.size(1) == 1):
            idx = labels.view(-1).long()
            one_hot = F.one_hot(idx, num_classes=self.n_lbls).float()
        else:
            assert labels.size(1) == self.n_lbls, \
                f"labels one-hot dim {labels.size(1)} != n_lbls {self.n_lbls}"
            one_hot = labels.float()
        return one_hot

    def forward(self, z, labels=None):
        one_hot = self._labels_to_onehot(labels)
        x = torch.cat([z, one_hot], dim=1)
        x = self.fc1(x).view(-1, 256, 8, 8)
        output = self.tanh(self.last_conv(self.core(x)))
        return output                 


class Discriminator_32x32_naive(nn.Module):
    def __init__(self, in_channels) -> None:
        super().__init__()
        self.first_conv = nn.Sequential(
                nn.Conv2d(in_channels, 64, 4, 2, 1),
                nn.LeakyReLU(0.2, True)
            )
        self.core = nn.Sequential(
            nn.Conv2d(64, 128, 4, 2, 1),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, True),

            nn.Conv2d(128, 256, 4, 2, 1),
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.2, True),

            nn.Conv2d(256, 1, 4, 1, 0),
            nn.Sigmoid()
        )
        self.apply(initialize_weights)

    def forward(self, x):
        out = self.core(self.first_conv(x))
        return out.view(-1, 1)


##-------------------------------------------------------------------------------
# 32x32 Generator and corresponding Discriminator | Our Approach
##-------------------------------------------------------------------------------
class Generator_32x32(nn.Module):
    """
      - run_for='majority'
      - run_for='minority'
    """
    def __init__(self, hidden_dim, n_lbls, img_channels=3, img_H_W=32, dataset='cmnist',
                 minority_approach=None, t_res_dim=0) -> None:
        super().__init__()
        self.minority_approach = minority_approach
        self.t_res_dim = t_res_dim
        self.img_H_W = img_H_W
        self.n_lbls = n_lbls

        self.hidden_dim = hidden_dim + n_lbls
        self.fc1 = nn.Linear(self.hidden_dim, 256 * 8 * 8)

        # z⊕label → feature → image logits
        self.main = nn.Sequential(
            nn.BatchNorm2d(256),
            nn.ReLU(True),

            nn.ConvTranspose2d(256, 128, 4, 2, 1),
            nn.BatchNorm2d(128),
            nn.ReLU(True),

            nn.ConvTranspose2d(128, 64, 4, 2, 1),
            nn.BatchNorm2d(64),
            nn.ReLU(True),

            nn.Conv2d(64, img_channels, 3, 1, 1),
        )
        self.tanh = nn.Tanh()
        self.relu = nn.ReLU()

        if self.minority_approach is not None:
            if self.minority_approach == "general_formulation_resnetstyle":
                self.net = ExpansionResNetBlocks(img_channels, t_res_dim)
            elif self.minority_approach == "additive_formulation":
                start_ch = img_channels + t_res_dim
                if dataset == 'cmnist':
                    self.net = nn.Sequential(
                        nn.Conv2d(start_ch, 64, 3, padding=1),
                        nn.GroupNorm(8, 64),
                        nn.ReLU(inplace=True),

                        nn.Conv2d(64, 32, 3, padding=1),
                        nn.GroupNorm(8, 32),
                        nn.ReLU(inplace=True),

                        nn.Conv2d(32, img_channels, 3, padding=1),
                    )
                elif dataset == 'mnist_zigzag':
                    self.net = nn.Sequential(
                        nn.Conv2d(start_ch, 64, 3, padding=1),
                        nn.GroupNorm(8, 64),
                        nn.ReLU(inplace=True),
                        nn.Conv2d(64, 64, 3, padding=1),
                        nn.GroupNorm(8, 64),
                        nn.ReLU(),

                        nn.Conv2d(64, 32, 3, padding=1),
                        nn.GroupNorm(8, 32),
                        nn.ReLU(inplace=True),
                        nn.Conv2d(32, 32, 3, padding=1),
                        nn.GroupNorm(8, 32),
                        nn.ReLU(),

                        nn.Conv2d(32, img_channels, 3, padding=1)
                    )
                else:
                    raise ValueError(f"No implementation for dataset={dataset} in minority approach={self.minority_approach}")
            else:
                raise ValueError(f"Unknown minority approach={self.minority_approach}")
        self.apply(initialize_weights)

    def _labels_to_onehot(self, labels: torch.Tensor) -> torch.Tensor:

        if labels is None:
            raise ValueError("labels must be provided (int or one-hot)")
        if labels.dim() == 1 or (labels.dim() == 2 and labels.size(1) == 1):
            idx = labels.view(-1).long()
            one_hot = F.one_hot(idx, num_classes=self.n_lbls).float()
        else:
            assert labels.size(1) == self.n_lbls, \
                f"labels one-hot dim {labels.size(1)} != n_lbls {self.n_lbls}"
            one_hot = labels.float()
        return one_hot

    def forward(self, z, labels=None, run_for="majority", t_res=None):
        one_hot = self._labels_to_onehot(labels)
        x = torch.cat([z, one_hot], dim=1)
        x = self.fc1(x).view(-1, 256, 8, 8)
        core = self.main(x)

        if run_for == "majority":
            return self.tanh(core)
        elif run_for == "minority":
            if (self.minority_approach is None) or (self.t_res_dim <= 0):
                raise ValueError("minority training requires minority_approach and t_res_dim > 0")
            if t_res is None:
                raise ValueError("minority training requires t_res (treatment residual)")

            if t_res.dim() == 4:
                t_map = t_res
            else:
                t_map = t_res.view(-1, self.t_res_dim, 1, 1).expand(-1, self.t_res_dim, self.img_H_W, self.img_H_W)
            
            if one_hot.dim() == 4:
                x1_map = one_hot
            else:
                x1_map = one_hot.view(-1, self.t_res_dim, 1, 1).expand(-1, self.t_res_dim, self.img_H_W, self.img_H_W)
            
            if self.minority_approach == "general_formulation_resnetstyle":
                return self.tanh(self.net(self.relu(core), t_map, x1_map))
            elif self.minority_approach == "additive_formulation":
                core_plus = torch.cat([self.relu(core), t_map], dim=1)
                residual = self.net(core_plus)
                return self.tanh(self.tanh(core) + residual)
        else:
            raise ValueError(f"Unknown run_for={run_for}")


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

class Discriminator_32x32(nn.Module):
    """
      - run_for='majority'
      - run_for='minority'
    """
    def __init__(self, in_channels, minority_approach=None, dataset='cmnist', t_res_dim=10, img_channels = 3) -> None:
        super().__init__()
        self.t_res_dim = t_res_dim
        self.minority_approach = minority_approach
        if minority_approach is not None:
            if self.minority_approach == "general_formulation_resnetstyle":
                self.net = ExpansionResNetBlocks(img_channels, t_res_dim, mid_channels=32, reduce_ch=False)
            elif self.minority_approach == "additive_formulation":
                start_ch = img_channels + t_res_dim
                if dataset == 'cmnist':
                    self.net = nn.Sequential(
                        nn.Conv2d(start_ch, 32, 3, 1, 1),
                        nn.GroupNorm(8, 32),
                        nn.LeakyReLU(0.2, True),

                        nn.Conv2d(32, 64, 3, 1, 1),
                        nn.GroupNorm(8, 64),
                        nn.LeakyReLU(0.2, True),

                        nn.Conv2d(64, img_channels, 3, 1, 1)
                    )
                elif dataset == 'mnist_zigzag':
                    self.net = nn.Sequential(
                        nn.Conv2d(start_ch, 32, 3, padding=1),
                        nn.GroupNorm(8, 32),
                        nn.ReLU(inplace=True),
                        nn.Conv2d(32, 32, 3, padding=1),
                        nn.GroupNorm(8, 32),
                        nn.ReLU(),

                        nn.Conv2d(32, 64, 3, padding=1),
                        nn.GroupNorm(8, 64),
                        nn.ReLU(inplace=True),
                        nn.Conv2d(64, 64, 3, padding=1),
                        nn.GroupNorm(8, 64),
                        nn.ReLU(),

                        nn.Conv2d(64, img_channels, 3, padding=1)
                    )
                else:
                    raise ValueError(f"No implementation for dataset={dataset} in minority approach={self.minority_approach}")
            else:
                raise ValueError(f"Unknown minority approach={self.minority_approach}")
            
        self.main = nn.Sequential(
            nn.Conv2d(in_channels, 64, 4, 2, 1),
            nn.LeakyReLU(0.2, True),

            nn.Conv2d(64, 128, 4, 2, 1),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, True),

            nn.Conv2d(128, 256, 4, 2, 1),
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.2, True),

            nn.Conv2d(256, 1, 4, 1, 0)
        )
        self.sigmoid = nn.Sigmoid()
        self.tanh = nn.Tanh()
        self.apply(initialize_weights)

    def forward(self, x, covariate=None, run_for="majority", t_res=None):
        min_discr_features = None
        if run_for=="minority":
            if t_res.dim() < 4:
                t_res = t_res.view(-1, self.t_res_dim, 1, 1).expand(-1, self.t_res_dim, x.shape[2], x.shape[3])  # Expand to match image
            if self.minority_approach == "general_formulation_resnetstyle":
                min_discr_features = self.net(x, t_res, covariate)
            elif self.minority_approach == "additive_formulation":
                min_with_tres = torch.cat((x, t_res), dim=1)
                min_discr_features = self.net(min_with_tres)
            min_discr_features_with_cov = torch.cat((min_discr_features, covariate), dim=1)
            out = self.sigmoid(self.main(min_discr_features_with_cov))
        elif run_for=="majority":
            x = torch.cat ((x, covariate), dim=1)
            out = self.sigmoid(self.main(x))
        else:
            raise ValueError(f"Unknown run_for={run_for}")
        return out.view(-1, 1), min_discr_features
