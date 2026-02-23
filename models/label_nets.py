import torch.nn as nn

class LabelPredictor(nn.Module):
    def __init__(self, count_covariate, count_treatment, hidden_dim=32):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(count_covariate, hidden_dim),
            nn.LeakyReLU(),
            nn.Linear(hidden_dim, count_treatment),
        )
        self._initialize_weights()

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        return self.model(x)