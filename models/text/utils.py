import torch


def generate_square_subsequent_mask(sz):
    mask = (torch.tril(torch.ones((sz, sz), device='cuda:0')) == 1)
    return mask


def create_mask(src, tgt, pad_idx):
    tgt_seq_len = tgt.shape[1]

    tgt_causal_mask = generate_square_subsequent_mask(tgt_seq_len)

    src_padding_mask = (src != pad_idx)
    tgt_padding_mask = (tgt != pad_idx)

    src_padding_mask = src_padding_mask.unsqueeze(1).unsqueeze(1)
    tgt_padding_mask = tgt_padding_mask.unsqueeze(1).unsqueeze(1)

    targ_mask = tgt_padding_mask & tgt_causal_mask

    return src_padding_mask, targ_mask, tgt_padding_mask