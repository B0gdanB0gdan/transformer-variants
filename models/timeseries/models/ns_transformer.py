import math
from matplotlib import pyplot as plt
import torch as th
import torch.nn.functional as F
import torch.nn as nn
from layers.core import MLP
from layers.attention import DeStationaryMultiHeadAttention
from layers.embedding import StatProjector, TimePositionEmbedding
from layers.mask import TriangularCausalMask


class PositionWiseMLP(nn.Module):
    def __init__(self, d_ff=2048, d_model=512, dropout=0.1):
        super().__init__()
        self.d_ff = d_ff
        self.d_model = d_model
        self.linear1 = nn.Linear(d_model, d_ff)
        self.linear2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return self.linear2(self.dropout(F.relu(self.linear1(x))))


class EncoderLayer(nn.Module):
    def __init__(self, d_model=512, n_heads=8, d_ff=2048, dropout=0.1):
        super().__init__()
        self.sublayer1 = DeStationaryMultiHeadAttention(d_model=d_model, n_heads=n_heads)
        self.sublayer2 = PositionWiseMLP(d_ff=d_ff, d_model=d_model, dropout=dropout)
        self.layer_norm1 = nn.LayerNorm(d_model)
        self.layer_norm2 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)


    def forward(self, emb, mask=None, tau=None, delta=None):
        x = self.layer_norm1(emb + self.dropout1(self.sublayer1(query=emb, key=emb, value=emb, mask=mask, tau=tau, delta=delta)))
        y = self.layer_norm2(x + self.dropout2(self.sublayer2(x)))
        return y


class Encoder(nn.Module):
    def __init__(self, num_layers=6, d_model=512, n_heads=8, d_ff=2048, dropout=0.1):
        super().__init__()
        self.num_layers = num_layers
        self.layers = nn.ModuleList([EncoderLayer(d_model=d_model, n_heads=n_heads, d_ff=d_ff, dropout=dropout)
                                    for _ in range(num_layers)])

    def forward(self, src_batch, src_mask=None, tau=None, delta=None):
        x = src_batch
        for layer in self.layers:
            x = layer(x, src_mask, tau, delta)
        return x
    

class DecoderLayer(nn.Module):
    def __init__(self, d_model=512, n_heads=8, d_ff=2048, dropout=0.1):
        super().__init__()
        self.sublayer1 = DeStationaryMultiHeadAttention(d_model=d_model, n_heads=n_heads)
        self.sublayer2 = DeStationaryMultiHeadAttention(d_model=d_model, n_heads=n_heads)
        self.sublayer3 = PositionWiseMLP(d_ff=d_ff, d_model=d_model, dropout=dropout)
        self.layer_norm1 = nn.LayerNorm(d_model)
        self.layer_norm2 = nn.LayerNorm(d_model)
        self.layer_norm3 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.dropout3 = nn.Dropout(dropout)


    def forward(self, src_emb, targ_emb, src_mask=None, targ_mask=None, tau=None, delta=None):
        x = self.layer_norm1(targ_emb + self.dropout1(self.sublayer1(query=targ_emb, key=targ_emb, value=targ_emb, mask=targ_mask, tau=tau, delta=None)))
        y = self.layer_norm2(x + self.dropout2(self.sublayer2(query=x, key=src_emb, value=src_emb, mask=src_mask, tau=tau, delta=delta)))
        z = self.layer_norm3(y + self.dropout3(self.sublayer3(y)))
        return z


class Decoder(nn.Module):
    def __init__(self, num_layers=6, d_model=512, n_heads=8, d_ff=2048, dropout=0.1):
        super().__init__()
        self.num_layers = num_layers
        self.layers = nn.ModuleList([DecoderLayer(d_model=d_model, n_heads=n_heads, d_ff=d_ff, dropout=dropout) 
                                     for _ in range(num_layers)])

    def forward(self, src_batch, trg_batch, src_mask=None, trg_mask=None, tau=None, delta=None):
        x = trg_batch
        for layer in self.layers:
            x = layer(src_batch, x, src_mask=src_mask, targ_mask=trg_mask, tau=tau, delta=delta)
        return x
    

class CovariateEmbedding(nn.Module):
    def __init__(self, feat_size, d_model, dropout=0.1):
        super(CovariateEmbedding, self).__init__()
        self.embedding = MLP(feat_size, d_model, hidden_sizes=[], dropout=dropout, activation=th.nn.GELU)
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, x, x_mark):
        # x: B, S, F
        x = self.embedding(th.cat([x, x_mark], -1)) 
        return self.dropout(x)
    

class NsTransformer(nn.Module):
    def __init__(self, seq_len, pred_len, feat_size, cov_size, d_model=512, d_ff=2048, stat_size=64, enc_n_layers=6, dec_n_layers=6, n_heads=8, dropout=0.1, use_decoder=True):
        super().__init__()
        # x: B, N, T -> D
        self.enc_embedding = TimePositionEmbedding(feat_size=feat_size, seq_len=seq_len, d_model=d_model, dropout=dropout)
        self.dec_embedding = TimePositionEmbedding(feat_size=feat_size, seq_len=seq_len//2+pred_len, d_model=d_model, dropout=dropout)

        # x: B, N, D -> S
        self.projection = MLP(d_model, feat_size, hidden_sizes=[], dropout=dropout, 
                              activation=th.nn.ReLU, output_activation=th.nn.Identity)

        self.encoder = Encoder(num_layers=enc_n_layers, d_model=d_model, n_heads=n_heads, d_ff=d_ff, dropout=dropout)
        self.decoder = Decoder(num_layers=dec_n_layers, d_model=d_model, n_heads=n_heads, d_ff=d_ff, dropout=dropout)

        self.tau_learner = StatProjector(feat_size=feat_size, seq_len=seq_len, hidden_sizes=[stat_size, stat_size], 
                                         output_dim=1, dropout=dropout, activation=nn.ReLU)
        self.delta_learner = StatProjector(feat_size=feat_size, seq_len=seq_len, hidden_sizes=[stat_size, stat_size], 
                                           output_dim=seq_len, dropout=dropout, activation=nn.ReLU)                                 

        # self._init_transformer()
        self.use_decoder = use_decoder
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.feat_size = feat_size
        self.cov_size = cov_size

    def _init_transformer(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def forward(self, lookback, covariates=None):        

        lookback_raw = lookback.clone().detach()

        mean = lookback.mean(1, keepdim=True).detach() # B, 1, C
        std = th.sqrt(th.var(lookback, dim=1, keepdim=True, unbiased=False) + 1e-5).detach()
        lookback = (lookback - mean) / std

        tau = self.tau_learner(lookback_raw, std).exp()
        delta = self.delta_learner(lookback_raw, mean)

        B = lookback.shape[0]

        sos = th.cat([lookback[:, -self.seq_len//2:, :], th.zeros((B, self.pred_len, self.feat_size), device=lookback.device)], dim=1).clone()

        emb = self.enc_embedding(lookback)
        sos_emb = self.dec_embedding(sos)

        src_mask = None
        trg_mask = TriangularCausalMask(B, self.pred_len + self.seq_len//2, device=lookback.device).mask

        enc_emb = self.encoder(emb, src_mask=src_mask, tau=tau, delta=delta)

        if self.use_decoder:
            dec_emb = self.decoder(enc_emb, sos_emb, src_mask=src_mask, trg_mask=trg_mask, tau=tau, delta=delta)
            proj = self.projection(dec_emb)
        else:
            proj = self.projection(enc_emb)

        y = proj[:, -self.pred_len:]
        y = y * std + mean

        return y
       

