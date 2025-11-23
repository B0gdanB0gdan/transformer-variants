import torch as th
import torch.nn as nn



class PositionalEncoding(nn.Module):
    def __init__(self, max_seq_len=10000, d_model=512, dropout=0.1, use_patches=False):
        super().__init__() 
        self.max_seq_len = max_seq_len
        # based on section 5.4 Regularization
        self.dropout = nn.Dropout(p=dropout)

        pe = th.zeros(max_seq_len, d_model)
        positions = th.arange(0, max_seq_len, 1).reshape(-1, 1)
        freqs = th.pow(10000, -th.arange(0, d_model, 2) / d_model)
        pe[:, 0::2] = th.sin(positions * freqs)
        pe[:, 1::2] = th.cos(positions * freqs)

        # GD won't change pos encodings
        self.register_buffer('pos_enc', pe)
        self.use_patches = use_patches

    def forward(self, x):
        if self.use_patches:
            _, _, seq_len, _ = x.shape
        else:
            _, seq_len, _ = x.shape
        return self.dropout(x+self.pos_enc[:seq_len])
    


class LearnablePositionalEncoding(nn.Module):
    def __init__(self, max_seq_len=10000, d_model=512, dropout=0.1, use_patches=False):
        super().__init__() 
        if use_patches:
            init_values = th.zeros(1, 1, max_seq_len, d_model)
        else:
            init_values = th.zeros(1, max_seq_len, d_model)
        self.pos_enc = nn.Parameter(init_values)
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, x):
        return self.dropout(x+self.pos_enc)