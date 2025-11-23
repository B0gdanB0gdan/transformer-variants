import torch as th
import torch.nn.functional as F
import torch.nn as nn
import math
from layers.attention import MultiHeadAttention
from layers.norm import ReversibileInstanceNorm
from layers.pos_encodings import LearnablePositionalEncoding


class PositionWiseMLP(nn.Module):
    def __init__(self, d_ff=2048, d_model=512, dropout=0.1):
        super().__init__()
        self.d_ff = d_ff
        self.d_model = d_model
        self.linear1 = nn.Linear(d_model, d_ff)
        self.linear2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return self.linear2(self.dropout(F.gelu(self.linear1(x))))


class BatchNormLayer(nn.Module):
    def __init__(self, d_model): 
        super().__init__()
        self.norm = nn.BatchNorm1d(d_model)
        
    def forward(self, x): 
        x = x.transpose(1, 2)
        x = self.norm(x)
        x = x.transpose(1, 2)
        return x


class EncoderLayer(nn.Module):
    def __init__(self, d_model=512, n_heads=8, d_ff=2048, dropout=0.1):
        super().__init__()
        self.sublayer1 = MultiHeadAttention(d_model=d_model, n_heads=n_heads)
        self.sublayer2 = PositionWiseMLP(d_ff=d_ff, d_model=d_model, dropout=dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm1 = BatchNormLayer(d_model)
        self.norm2 = BatchNormLayer(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

    def forward(self, emb, mask=None):
        B, F, S, D = emb.shape
        emb = emb.reshape(B*F, S, D)
        attn_vec, _ = self.sublayer1(emb, emb, emb, mask)
        x = self.norm1(emb + self.dropout1(attn_vec))
        y = self.norm2(x + self.dropout2(self.sublayer2(x)))
        return y.reshape(B, F, S, D)

class Encoder(nn.Module):
    def __init__(self, num_layers=6, d_model=512, n_heads=8, d_ff=2048, dropout=0.1):
        super().__init__()
        self.num_layers = num_layers
        self.layers = nn.ModuleList([EncoderLayer(d_model=d_model, n_heads=n_heads, d_ff=d_ff, dropout=dropout)
                                    for _ in range(num_layers)])

    def forward(self, src_batch, src_mask=None):
        x = src_batch
        for layer in self.layers:
            x = layer(x, src_mask)
        return x
    

class PatchLayer(nn.Module):
    def __init__(self, patch_length, patch_stride):
        super().__init__()
        self.patch_length = patch_length
        self.patch_stride = patch_stride
       
    def forward(self, x):
        last_step_value = x[:, -1:, :] 
        padding = last_step_value.expand(-1, self.patch_stride, -1)  
        x_pad = th.cat([x, padding], dim=1)
        patches = x_pad.unfold(dimension=1, size=self.patch_length, step=self.patch_stride).permute(0, 2, 1, 3)
        return patches


class RandomMaskLayer(nn.Module):
    def __init__(self, mask_ratio=0.4):
        super().__init__()
        self.mask_ratio = mask_ratio

    def forward(self, x):
        B, F, S, P = x.shape
        unif_ind = th.argsort(th.rand(B, 1, S, 1), dim=1).to('cuda')  
        sel_ind = unif_ind[:, :, :int(S*self.mask_ratio), :]
        rem_ind = unif_ind[:, :, int(S*self.mask_ratio):, :]

        sel_data = th.gather(x, dim=-1, index=sel_ind)
        rem_data = th.gather(x, dim=-1, index=rem_ind)

        sel_data.fill_(0)

        randomized_data = th.cat([sel_data.repeat(1, F, 1, P), rem_data.repeat(1, F, 1, P)], dim=2)
        randomized_data_ord = th.gather(randomized_data, dim=-1, index=unif_ind.repeat(1, F, 1, P))

        mask = (randomized_data_ord.sum(dim=-1) == 0).unsqueeze(-1)  # B, F, S, 1
        return randomized_data_ord, mask.float()



class Patch_TST_Transformer(nn.Module):
    def __init__(self, patch_length, patch_stride, seq_len, pred_len, feat_size, d_model=512, d_ff=2048, n_layers=6, n_heads=8, dropout=0.1, 
                 self_supervised=True, mask_ratio=0.4):
        super().__init__()
        self.self_supervised = self_supervised
        
        self.rnd_mask = RandomMaskLayer(mask_ratio=mask_ratio)

        n_patches = math.floor((seq_len-patch_length)/patch_stride) + 2
        self.rev_in = ReversibileInstanceNorm(feat_size=feat_size)
        self.patch_layer = PatchLayer(patch_length, patch_stride)
        self.projection = nn.Linear(patch_length, d_model)
        self.pos_enc = LearnablePositionalEncoding(n_patches, d_model)
        self.encoder = Encoder(num_layers=n_layers, d_model=d_model, n_heads=n_heads, d_ff=d_ff, dropout=dropout)

        # parameter sharing
        self.patch_flatten = nn.Flatten(start_dim=2)

        self.pred_head = nn.Linear(n_patches*d_model, pred_len)
        self.patch_head = nn.Linear(d_model, patch_length)
        # self._init_transformer()

    def _init_transformer(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def forward(self, lookback, covariates=None, src_mask=None):
        
        # lookback: B, L, F

        # instance norm
        lookback_norm = self.rev_in(lookback, mode='norm')
        patches = self.patch_layer(lookback_norm)  # B, F, S, P

        if self.self_supervised:
            masked_patches, patches_mask = self.rnd_mask(patches)
            emb = self.pos_enc(self.projection(masked_patches))
            
        else:
            emb = self.pos_enc(self.projection(patches))  # B, F, S, D

        enc = self.encoder(emb, src_mask)
        enc_fl = self.patch_flatten(enc)  # B, F, S*D

        if self.self_supervised:
            pred = self.patch_head(enc)  # B, T, F
        else:
            pred = self.pred_head(enc_fl).permute(0, 2, 1)
            pred = self.rev_in(pred, mode='denorm')
        
        if self.self_supervised:
            return pred, patches, patches_mask
        return pred

    
