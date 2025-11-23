import torch as th
import torch.nn.functional as F
import torch.nn as nn
import math
    

class LabelSmoothing(nn.Module):
    def __init__(self, label_smoothing=0.1, vocab_size=10000):
        super().__init__()
        self.label_smoothing = label_smoothing
        self.vocab_size = vocab_size
    
    def forward(self, x, pad_idx):
        one_hot = F.one_hot(x, self.vocab_size)
        
        smooth_one_hot = one_hot * (1 - self.label_smoothing) + self.label_smoothing / self.vocab_size

        mask = (x==pad_idx).unsqueeze(-1)
        smooth_one_hot.masked_fill_(mask, 0)
        return smooth_one_hot
    

class RotaryPositionalEncoding(nn.Module):
    def __init__(self, d_model=512):
        super().__init__()
        
    def forward(self, x):
        pass


class PositionalEncoding(nn.Module):
    def __init__(self, max_seq_len=10000, d_model=512, dropout=0.1):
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

    def forward(self, x):
        _, seq_len, _ = x.shape
        return self.dropout(x+self.pos_enc[:seq_len])
        


class WordEmbedding(th.nn.Module):
    def __init__(self, vocab_size, d_model=512, dropout=0.1, use_pos_enc=False):
        super().__init__()
        self.d_model = d_model
        self.vocab_size = vocab_size
        self.use_pos_enc = use_pos_enc
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.pos_enc = PositionalEncoding(max_seq_len=5000, d_model=d_model, dropout=dropout)

    def forward(self, token_id):
        x = self.embedding(token_id) * math.sqrt(self.d_model)
        if self.use_pos_enc:
            x = self.pos_enc(x)
        return x
    

class TimeLevelEmbedding(nn.Module):
    def __init__(self, input_size, d_model=512, use_pos_enc=False):
        super().__init__()
        self.d_model = d_model
        self.input_size = input_size
        self.use_pos_enc = use_pos_enc
        self.linear = nn.Linear(input_size, d_model)
        self.pos_enc = PositionalEncoding()

    def forward(self, x_t):
        # make embedding relatively larger 
        # making weights larger is same as multiplying final result
        x = self.linear(x_t) * th.sqrt(self.d_model)
        if self.use_pos_enc:
            x = self.pos_enc(x)
        return x    


class Attention(nn.Module):
    def __init__(self, d_model=512):
        super().__init__()
        self.d_model = d_model

    def forward(self, query, key, value, mask=None):
        scaled_dot_prod = query @ key.transpose(-2, -1) / math.sqrt(self.d_model) # B, S, d_model @ B, d_model, S => B, S, S

        # mask used by decoder to prevent peaking ahead and by encoder to ignore padding
        if mask is not None:
            scaled_dot_prod.masked_fill_(mask == th.tensor(False), float("-inf"))

        return F.softmax(scaled_dot_prod, dim=-1) @ value  # B, S, S @ B, S, d_model => B, S, d_model


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model=512, n_heads=8):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.Wq = nn.Linear(d_model, d_model)
        self.Wk = nn.Linear(d_model, d_model)
        self.Wv = nn.Linear(d_model, d_model)
        self.Wo = nn.Linear(d_model, d_model)
        self.attention = Attention(d_model=self.head_dim)

    def forward(self, query, key, value, mask):
        B = query.shape[0]
        query_heads = self.Wq(query).view(B, -1, self.n_heads, self.head_dim).transpose(1, 2)  
        key_heads = self.Wk(key).view(B, -1, self.n_heads, self.head_dim).transpose(1, 2)  
        value_heads = self.Wv(value).view(B, -1, self.n_heads, self.head_dim).transpose(1, 2)
        attention = self.attention(query=query_heads, key=key_heads, value=value_heads, mask=mask) 
        return self.Wo(attention.transpose(1, 2).contiguous().view(B, -1, self.d_model))
    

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
        self.sublayer1 = MultiHeadAttention(d_model=d_model, n_heads=n_heads)
        self.sublayer2 = PositionWiseMLP(d_ff=d_ff, d_model=d_model, dropout=dropout)
        self.layer_norm1 = nn.LayerNorm(d_model)
        self.layer_norm2 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)


    def forward(self, emb, mask=None):
        x = self.layer_norm1(emb + self.dropout1(self.sublayer1(query=emb, key=emb, value=emb, mask=mask)))
        y = self.layer_norm2(x + self.dropout2(self.sublayer2(x)))
        return y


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



class DecoderLayer(nn.Module):
    def __init__(self, d_model=512, n_heads=8, d_ff=2048, dropout=0.1):
        super().__init__()
        self.sublayer1 = MultiHeadAttention(d_model=d_model, n_heads=n_heads)
        self.sublayer2 = MultiHeadAttention(d_model=d_model, n_heads=n_heads)
        self.sublayer3 = PositionWiseMLP(d_ff=d_ff, d_model=d_model, dropout=dropout)
        self.layer_norm1 = nn.LayerNorm(d_model)
        self.layer_norm2 = nn.LayerNorm(d_model)
        self.layer_norm3 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.dropout3 = nn.Dropout(dropout)


    def forward(self, src_emb, targ_emb, src_mask=None, targ_mask=None):
        x = self.layer_norm1(targ_emb + self.dropout1(self.sublayer1(query=targ_emb, key=targ_emb, value=targ_emb, mask=targ_mask)))
        y = self.layer_norm2(x + self.dropout2(self.sublayer2(query=x, key=src_emb, value=src_emb, mask=src_mask)))
        z = self.layer_norm3(y + self.dropout3(self.sublayer3(y)))
        return z


class Decoder(nn.Module):
    def __init__(self, num_layers=6, d_model=512, n_heads=8, d_ff=2048, dropout=0.1):
        super().__init__()
        self.num_layers = num_layers
        self.layers = nn.ModuleList([DecoderLayer(d_model=d_model, n_heads=n_heads, d_ff=d_ff, dropout=dropout) 
                                     for _ in range(num_layers)])

    def forward(self, src_batch, trg_batch, src_mask=None, trg_mask=None):
        x = trg_batch
        for layer in self.layers:
            x = layer(src_batch, x, src_mask, trg_mask)
        return x


class Transformer(nn.Module):
    def __init__(self, src_vocab_size, trg_vocab_size, d_model=512, d_ff=2048, n_layers=6, n_heads=8, dropout=0.1, share_weights=True):
        super().__init__()

        self.src_word_embedding = WordEmbedding(vocab_size=src_vocab_size, d_model=d_model, dropout=dropout, use_pos_enc=True)
        self.trg_word_embedding = WordEmbedding(vocab_size=trg_vocab_size, d_model=d_model, dropout=dropout, use_pos_enc=True)

        self.encoder = Encoder(num_layers=n_layers, d_model=d_model, n_heads=n_heads, d_ff=d_ff, dropout=dropout)
        self.decoder = Decoder(num_layers=n_layers, d_model=d_model, n_heads=n_heads, d_ff=d_ff, dropout=dropout)

        # parameter sharing
        self.share_weights = share_weights
        self.final_proj = nn.Linear(d_model, trg_vocab_size)
        self._init_transformer()

    def _init_transformer(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def forward(self, src_batch, targ_batch, src_mask=None, targ_mask=None):

        src_emb = self.src_word_embedding(src_batch)
        targ_emb = self.trg_word_embedding(targ_batch)

        src_emb = self.encoder(src_emb, src_mask)
        targ_emb = self.decoder(src_emb, targ_emb, src_mask, targ_mask)
        if self.share_weights:
            return targ_emb @ self.trg_word_embedding.embedding.weight.T
        return self.final_proj(targ_emb)
        #     return F.log_softmax(targ_emb @ self.trg_word_embedding.embedding.weight.T, dim=-1)
        # return F.log_softmax(self.final_proj(targ_emb), dim=-1)
    
    def encode(self, src_batch, src_mask=None):
        src_emb = self.src_word_embedding(src_batch)
        src_emb = self.encoder(src_emb, src_mask)
        return src_emb

    def decode(self, src_enc_batch, targ_batch, src_mask=None, targ_mask=None):
        targ_emb = self.trg_word_embedding(targ_batch)
        targ_emb = self.decoder(src_enc_batch, targ_emb, src_mask, targ_mask)

        if self.share_weights:
            return targ_emb @ self.trg_word_embedding.embedding.weight.T
        return self.final_proj(targ_emb)

