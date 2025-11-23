import torch.nn as nn
import torch as th


class LayerNorm(nn.Module):
    def __init__(self, d_model, eps=1e-12):
        super(LayerNorm, self).__init__()
        self.gamma = nn.Parameter(th.ones(d_model))
        self.beta = nn.Parameter(th.zeros(d_model))
        self.eps = eps

    def forward(self, x):
        # x: B, N, D
        mean = x.mean(dim=-1, keepdim=True) # B, F, 1
        var = x.var(dim=-1, unbiased=False, keepdim=True) # B, F, 1

        out = (x - mean) / th.sqrt(var + self.eps)
        out = self.gamma * out + self.beta
        return out
    

class ReversibileInstanceNorm(nn.Module):
    def __init__(self, feat_size):
        super(ReversibileInstanceNorm, self).__init__()
        self.gamma = nn.Parameter(th.ones(1, 1, feat_size))
        self.beta = nn.Parameter(th.zeros(1, 1, feat_size))
        self.mean = None
        self.std =  None

    def _update_stats(self, x):
        self.mean = th.mean(x, dim=1, keepdim=True).detach()
        self.std = th.std(x, dim=1, keepdim=True).detach()
    
    def _normalize(self, x):
        self._update_stats(x)
        x_normalized = (x - self.mean) / (self.std + 1e-5)
        x_normalized = x_normalized * self.gamma + self.beta
        return x_normalized
    
    def _denormalize(self, x_normalized):
        x_denormalized = (x_normalized - self.beta) / (self.gamma + 1e-5)
        x_denormalized = x_denormalized * self.std + self.mean
        return x_denormalized

    def forward(self, x, mode='norm'):
        if mode == 'norm':
            return self._normalize(x)
        else:
            return self._denormalize(x)