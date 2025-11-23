import torch.nn as nn
import torch as th
from layers.core import MLP
from layers.pos_encodings import PositionalEncoding


class CovariateEmbedding(nn.Module):
    def __init__(self, lookback_len, d_model, dropout=0.1):
        super(CovariateEmbedding, self).__init__()
        self.embedding = MLP(lookback_len, d_model, hidden_sizes=[], dropout=dropout, activation=th.nn.GELU)
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, x, x_mark=None):
        # x: B, S, F
        if x_mark is None:
            x = self.embedding(x)
        else:
            x = self.embedding(th.cat([x, x_mark], 1)) 
        return self.dropout(x)
    
class TimePositionEmbedding(nn.Module):
    def __init__(self, feat_size, seq_len, d_model, dropout=0.1):
        super(TimePositionEmbedding, self).__init__()
        self.embedding = MLP(feat_size, d_model, hidden_sizes=[], dropout=dropout, activation=th.nn.ReLU)
        self.pos_embedding = PositionalEncoding(max_seq_len=seq_len, d_model=d_model, dropout=dropout, use_patches=False)
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, x):
        # x: B, S, F
        x = self.embedding(x)
        x = self.pos_embedding(x)
        return self.dropout(x)

class StatProjector(nn.Module):
    def __init__(self, feat_size, seq_len, hidden_sizes, output_dim, dropout=0.1, activation=nn.ReLU):
        super().__init__()

        self.series_conv = nn.Conv1d(in_channels=seq_len, out_channels=1, kernel_size=3, padding=1, 
                                     padding_mode='circular', bias=False)

        self.mlp = MLP(2 * feat_size, output_dim, hidden_sizes=hidden_sizes, dropout=dropout, activation=activation)

    def forward(self, x, stat):
        # x:     B x S x E
        # stat: B x 1 x E
        batch_size = x.shape[0]
        x = self.series_conv(x)          # B x 1 x E
        x = th.cat([x, stat], dim=1) # B x 2 x E
        x = x.view(batch_size, -1) # B x 2E
        y = self.mlp(x)       # B x O
        return y