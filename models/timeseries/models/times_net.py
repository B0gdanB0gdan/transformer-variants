import torch.nn as nn
import torch
from layers.embedding import TimePositionEmbedding
import torch.nn.functional as F


class Period(nn.Module):
    def __init__(self, topk=2):
        super().__init__()
        self.topk = topk

    def forward(self, x):
        T = x.shape[1]
        freq_spec = torch.abs(torch.fft.rfft(x, dim=1))
        avg_amp = freq_spec.mean(-1)
        avg_amp[:, 0] = 0
        _, topk_freqs = torch.topk(avg_amp.mean(0), k=self.topk)
        topk_periods = torch.ceil(T / topk_freqs)
        return avg_amp[:, topk_freqs], topk_freqs.detach().cpu().numpy(), topk_periods.detach().cpu().numpy()


class Inception_Block_V1(nn.Module):
    def __init__(self, in_channels, out_channels, num_kernels=6, init_weight=True):
        super(Inception_Block_V1, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.num_kernels = num_kernels
        kernels = []
        for i in range(self.num_kernels):
            kernels.append(nn.Conv2d(in_channels, out_channels, kernel_size=2 * i + 1, padding=i))
        self.kernels = nn.ModuleList(kernels)
        if init_weight:
            self._initialize_weights()

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, x):
        res_list = []
        for i in range(self.num_kernels):
            res_list.append(self.kernels[i](x))
        res = torch.stack(res_list, dim=-1).mean(-1)
        return res
    
class TimesBlock(nn.Module):
    def __init__(self, topk=2, d_model=512, d_ff=2048, n_kernels=6):
        super().__init__()
        self.inception_block = nn.Sequential(
            Inception_Block_V1(d_model, d_ff,
                               num_kernels=n_kernels),
            nn.GELU(),
            Inception_Block_V1(d_ff, d_model,
                               num_kernels=n_kernels)
        )
        self.topk = topk
        self.period = Period(topk=topk)

    def forward(self, x):
        B, T, E = x.shape
        topk_amps, topk_freqs, topk_periods = self.period(x)
        preds = []

        for fi, pi in zip(topk_freqs, topk_periods):
            fi, pi = int(fi), int(pi)
            x_pad_length = fi * pi - T
            x_pad = torch.cat([x, torch.zeros(B, x_pad_length, E, device=x.device)], dim=1)
            x_pad = x_pad.permute(0, 2, 1)
            x_reshaped = x_pad.reshape(B, E, pi, fi)
            x_inception = self.inception_block(x_reshaped)
            x_pred = x_inception.reshape(B, E, pi*fi).permute(0, 2, 1)[:, :T]
            preds.append(x_pred)
        
        imp = F.softmax(topk_amps, dim=-1).unsqueeze(1).unsqueeze(1)
        pred = torch.stack(preds, dim=-1)
        adaptive_agg = pred @ imp.permute(0, 2, 3, 1)
        return adaptive_agg.squeeze(-1)

class TimesNet(nn.Module):
    def __init__(self, feat_size, seq_len, pred_len, topk=3, d_model=512, d_ff=2048, n_kernels=6, dropout=0.1, n_layers=2):
        super().__init__()
        self.embedding = TimePositionEmbedding(feat_size=feat_size, seq_len=seq_len, d_model=d_model, dropout=dropout)
        self.times_blocks = nn.ModuleList([TimesBlock(topk=topk, d_model=d_model, d_ff=d_ff, n_kernels=n_kernels) for _ in range(n_layers)])
        self.time_proj = nn.Linear(seq_len, seq_len+pred_len)
        self.proj = nn.Linear(d_model, feat_size)
        self.layer_norm = nn.LayerNorm(d_model)
        self.pred_len = pred_len

    def forward(self, lookback, covariates=None):

        mean = lookback.mean(1, keepdim=True).detach() # B, 1, C
        std = torch.sqrt(torch.var(lookback, dim=1, keepdim=True, unbiased=False) + 1e-5).detach()
        lookback = (lookback - mean) / std

        emb = self.embedding(lookback)
        emb = self.time_proj(emb.permute(0, 2, 1)).permute(0, 2, 1)

        for block in self.times_blocks:
            emb = self.layer_norm(block(emb) + emb)

        y = self.proj(emb)[:, -self.pred_len:]
        y = y * std + mean
        return y
