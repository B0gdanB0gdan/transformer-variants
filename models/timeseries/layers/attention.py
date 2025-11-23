import torch.nn as nn
import torch as th
import torch.nn.functional as F
import math 


class Attention(nn.Module):
    def __init__(self, d_model=512):
        super().__init__()
        self.d_model = d_model

    def forward(self, query, key, value, mask=None):
        scaled_dot_prod = query @ key.transpose(-2, -1) / math.sqrt(self.d_model) 

        # mask used by decoder to prevent peaking ahead and by encoder to ignore padding
        if mask is not None:
            scaled_dot_prod.masked_fill_(mask == th.tensor(False), float("-inf"))
        attn_weigths = F.softmax(scaled_dot_prod, dim=-1)
        return attn_weigths @ value, attn_weigths  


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
        attn_vec, attn_weights = self.attention(query=query_heads, key=key_heads, value=value_heads, mask=mask)
        return self.Wo(attn_vec.transpose(1, 2).contiguous().view(B, -1, self.d_model)), attn_weights
    

class DeStationaryAttention(nn.Module):
    def __init__(self, d_model=512):
        super().__init__()
        self.d_model = d_model

    def forward(self, query, key, value, mask=None, tau=None, delta=None):
        tau = 1 if tau is None else tau.unsqueeze(1).unsqueeze(1)
        delta = 0 if delta is None else delta.unsqueeze(1).unsqueeze(1)
        
        dot_prod = query @ key.transpose(-2, -1)
        dot_prod = dot_prod * tau + delta
      
        scaled_dot_prod =  dot_prod / math.sqrt(self.d_model) 

        # mask used by decoder to prevent peaking ahead and by encoder to ignore padding
        if mask is not None:
            scaled_dot_prod.masked_fill_(mask == th.tensor(False), float("-inf"))
            
        attn_weigths = F.softmax(scaled_dot_prod, dim=-1)
        return attn_weigths @ value


class DeStationaryMultiHeadAttention(nn.Module):
    def __init__(self, d_model=512, n_heads=8):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.Wq = nn.Linear(d_model, d_model)
        self.Wk = nn.Linear(d_model, d_model)
        self.Wv = nn.Linear(d_model, d_model)
        self.Wo = nn.Linear(d_model, d_model)
        self.attention = DeStationaryAttention(d_model=self.head_dim)

    def forward(self, query, key, value, mask, tau=None, delta=None):
        B = query.shape[0]
        query_heads = self.Wq(query).view(B, -1, self.n_heads, self.head_dim).transpose(1, 2)  
        key_heads = self.Wk(key).view(B, -1, self.n_heads, self.head_dim).transpose(1, 2)  
        value_heads = self.Wv(value).view(B, -1, self.n_heads, self.head_dim).transpose(1, 2)
        attn_vec = self.attention(query=query_heads, key=key_heads, value=value_heads, mask=mask, tau=tau, delta=delta)
        return self.Wo(attn_vec.transpose(1, 2).contiguous().view(B, -1, self.d_model))
    

class PatchedMultiHeadAttention(nn.Module):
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
        B, F = query.shape[0], query.shape[1]
        query_heads = self.Wq(query).view(B, F, -1, self.n_heads, self.head_dim).transpose(2, 3)  
        key_heads = self.Wk(key).view(B, F, -1, self.n_heads, self.head_dim).transpose(2, 3)  
        value_heads = self.Wv(value).view(B, F, -1, self.n_heads, self.head_dim).transpose(2, 3)
        attention, attn_weights = self.attention(query=query_heads, key=key_heads, value=value_heads, mask=mask) 
        return self.Wo(attention.transpose(2, 3).contiguous().view(B, F, -1, self.d_model))
