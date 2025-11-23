import torch as th
import torch.nn.functional as F
import torch.nn as nn
from layers.attention import MultiHeadAttention
from layers.core import MLP
from layers.embedding import CovariateEmbedding
    

class VariateWiseMLC(nn.Module):
    def __init__(self, d_ff=2048, d_model=512, dropout=0.1):
        super().__init__()
        self.d_ff = d_ff
        self.d_model = d_model
        self.conv1 = nn.Conv1d(in_channels=d_model, out_channels=d_ff, kernel_size=1) # acts as Linear
        self.conv2 = nn.Conv1d(in_channels=d_ff, out_channels=d_model, kernel_size=1)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        y = self.conv2(self.dropout(F.relu(self.conv1(x.transpose(1, 2)))))
        return y.transpose(1, 2)
    

class EncoderLayerConv(nn.Module):
    def __init__(self, d_model=512, n_heads=8, d_ff=2048, dropout=0.1):
        super().__init__()
        self.sublayer1 = MultiHeadAttention(d_model=d_model, n_heads=n_heads)
        self.sublayer2 = VariateWiseMLC(d_ff=d_ff, d_model=d_model, dropout=dropout)
        self.layer_norm1 = nn.LayerNorm(d_model)
        self.layer_norm2 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)


    def forward(self, emb, mask=None):
        mha_vec, mha_weights = self.sublayer1(emb, emb, emb, mask)
        x = self.layer_norm1(emb + self.dropout1(mha_vec))
        y = self.layer_norm2(x + self.dropout2(self.sublayer2(x)))
        return y, mha_weights


class Encoder(nn.Module):
    def __init__(self, num_layers=6, d_model=512, n_heads=8, d_ff=2048, dropout=0.1):
        super().__init__()
        self.num_layers = num_layers
        self.layers = nn.ModuleList([EncoderLayerConv(d_model=d_model, n_heads=n_heads, d_ff=d_ff, dropout=dropout) for _ in range(num_layers)])

    def forward(self, src_batch, src_mask=None):
        x = src_batch
        mha_layers = []
        for layer in self.layers:
            x, mha_weights = layer(x, src_mask)
            mha_layers.append(mha_weights)
        return x, mha_layers


class iTransformer(nn.Module):
    def __init__(self, seq_len, pred_len, d_model=512, d_ff=2048, n_layers=6, n_heads=8, dropout=0.1):
        super().__init__()
        # x: B, N, T -> D
        # self.embedding = MLP(lookback_len, d_model, hidden_sizes=[], dropout=dropout, activation=th.nn.GELU)
        self.embedding = CovariateEmbedding(seq_len, d_model, dropout=dropout)
        # x: B, N, D -> S
        self.projection = MLP(d_model, pred_len, hidden_sizes=[], dropout=dropout, 
                              activation=th.nn.GELU, output_activation=th.nn.Identity)

        self.encoder = Encoder(num_layers=n_layers, d_model=d_model, n_heads=n_heads, d_ff=d_ff, dropout=dropout)
        # self._init_transformer()

    def _init_transformer(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def forward(self, lookback, covariates=None, src_mask=None):
        _, _, N= lookback.shape

        mean = lookback.mean(1, keepdim=True).detach() # B, 1, C
        std = th.sqrt(th.var(lookback, dim=1, keepdim=True, unbiased=False) + 1e-5).detach()
        lookback = (lookback - mean) / std

        x = lookback.transpose(1, 2)
        covariates = covariates.transpose(1, 2) if covariates is not None else None
        emb = self.embedding(x, covariates)
        emb, _ = self.encoder(emb, src_mask=src_mask)
        proj = self.projection(emb)
        y = proj.transpose(1, 2)[:, :, :N]

        y = y * std + mean
        return y
       

