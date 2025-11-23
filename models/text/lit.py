import lightning as L
import numpy as np
import torch
from torch import optim, nn
from utils import create_mask, generate_square_subsequent_mask
from data import BOS_IDX, EOS_IDX, SRC_VOCAB_SIZE, TGT_VOCAB_SIZE, PAD_IDX, decode, encode
from transformer import LabelSmoothing, Transformer


class CosineWarmupScheduler(optim.lr_scheduler._LRScheduler):
    def __init__(self, optimizer, warmup, max_iters):
        self.warmup = warmup
        self.max_num_iters = max_iters
        super().__init__(optimizer)

    def get_lr(self):
        lr_factor = self.get_lr_factor(epoch=self.last_epoch)
        return [base_lr * lr_factor for base_lr in self.base_lrs]

    def get_lr_factor(self, epoch):
        lr_factor = 0.5 * (1 + np.cos(np.pi * epoch / self.max_num_iters))
        if epoch <= self.warmup:
            lr_factor *= epoch * 1.0 / self.warmup
        return lr_factor
    

class OriginalScheduler(optim.lr_scheduler._LRScheduler):
    def __init__(self, 
                 optimizer,
                 dim_embed: int,
                 warmup_steps: int,
                 last_epoch: int=-1) -> None:

        self.dim_embed = dim_embed
        self.warmup_steps = warmup_steps
        self.num_param_groups = len(optimizer.param_groups)

        super().__init__(optimizer, last_epoch)
        
    def get_lr(self) -> float:
        lr = calc_lr(self._step_count, self.dim_embed, self.warmup_steps)
        return [lr] * self.num_param_groups


def calc_lr(step, dim_embed, warmup_steps):
    return dim_embed**(-0.5) * min(step**(-0.5), step * warmup_steps**(-1.5))


class LitTransformer(L.LightningModule):
    def __init__(self, d_model=64, d_ff=128, n_layers=1, n_heads=1, dropout=0.1, warmup_steps=10000, lr=1e-4):
        super().__init__()
        self.transformer = Transformer(SRC_VOCAB_SIZE, TGT_VOCAB_SIZE, 
                                       d_model=d_model, d_ff=d_ff, n_layers=n_layers, n_heads=n_heads, dropout=dropout)
        self.d_model=d_model
        # self.objective = nn.KLDivLoss(reduction='batchmean')
        self.objective = nn.CrossEntropyLoss(ignore_index=PAD_IDX)
        self.label_smoothing = LabelSmoothing(0.1, TGT_VOCAB_SIZE)
        self.warmup_steps = warmup_steps
        self.lr=lr

    def training_step(self, batch):
        src_batch, targ_batch = batch
        B, S = targ_batch.shape[0], targ_batch[:, 1:].shape[1]
        targ_input_batch = targ_batch[:, :-1]
        targ_gt_batch = targ_batch[:, 1:]

        # for small batches sometimes ligthning passes a batch of floats to embeddings => RuntimeError
        src_batch = src_batch.to(torch.int64)
        targ_input_batch = targ_input_batch.to(torch.int64)
        targ_gt_batch = targ_gt_batch.to(torch.int64)

        src_mask, targ_mask, _ = create_mask(src_batch, targ_input_batch, PAD_IDX)

        # targ_gt_batch_smooth = self.label_smoothing(targ_gt_batch, PAD_IDX)
        pred_token_probs = self.transformer(src_batch, targ_input_batch, src_mask, targ_mask)
        # targ_gt_batch_smooth.masked_fill_((targ_gt_batch == PAD_IDX).unsqueeze(-1), 0.0)
        # pred_token_probs.masked_fill_((targ_gt_batch == PAD_IDX).unsqueeze(-1), 0.0)
        # loss = self.objective(pred_token_probs.reshape(B*S, -1), targ_gt_batch_smooth.reshape(B*S, -1))
        loss = self.objective(pred_token_probs.reshape(B*S, -1), targ_gt_batch.reshape(-1))
        self.log("train_loss", loss, prog_bar=True)
        return loss
    
    def validation_step(self, batch):
        src_batch, targ_batch = batch
        B, S = targ_batch.shape[0], targ_batch[:, 1:].shape[1]
        targ_input_batch = targ_batch[:, :-1]
        targ_gt_batch = targ_batch[:, 1:]

        src_batch = src_batch.to(torch.int64)
        targ_input_batch = targ_input_batch.to(torch.int64)
        targ_gt_batch = targ_gt_batch.to(torch.int64)

        src_mask, targ_mask, _ = create_mask(src_batch, targ_input_batch, PAD_IDX)

        # greedy decoding
        pred_token_probs = self.transformer(src_batch, targ_input_batch, src_mask, targ_mask)
        # no label smoothing might affect the val loss
        # targ_gt_batch_one_hot = torch.nn.functional.one_hot(targ_gt_batch, TGT_VOCAB_SIZE).float()
        # targ_gt_batch_one_hot.masked_fill_((targ_gt_batch == PAD_IDX).unsqueeze(-1), 0.0)
        # targ_gt_batch_smooth = self.label_smoothing(targ_gt_batch, PAD_IDX)
        # targ_gt_batch_smooth.masked_fill_((targ_gt_batch == PAD_IDX).unsqueeze(-1), 0.0)
        # pred_token_probs.masked_fill_((targ_gt_batch == PAD_IDX).unsqueeze(-1), 0.0)
        loss = self.objective(pred_token_probs.reshape(B*S, -1), targ_gt_batch.reshape(-1))

        self.log("val_loss", loss, prog_bar=True)
        
        return loss
    
    def translate(self, src_sentence: str):
        self.transformer.eval()
        src = torch.as_tensor(encode(src_sentence), device='cuda:0').reshape(1, -1)
        targ = torch.as_tensor([[BOS_IDX]], device='cuda:0')
        src_enc = self.transformer.encode(src)
        all_tokens = []

        while True:
            tgt_causal_mask = generate_square_subsequent_mask(targ.shape[-1]).unsqueeze(0)
            pred_probs = self.transformer.decode(src_enc, targ, targ_mask=tgt_causal_mask)
            pred_token = torch.argmax(pred_probs[:, -1, :], dim=-1).cpu().numpy()
            if pred_token[0] == EOS_IDX or len(all_tokens) >= 50:
                break
            all_tokens.append(pred_token[0])
            targ = torch.cat([targ, torch.as_tensor(pred_token, device='cuda:0').unsqueeze(-1)], dim=-1)
        return decode(all_tokens)
    
    def on_validation_epoch_end(self):
        print(f"""Translation: 
            \n{self.translate("Eine Gruppe von Menschen steht vor einem Iglu .")}\n
        """)

    def configure_optimizers(self):
        optimizer = optim.Adam(self.parameters(), betas=(0.9, 0.98), eps=1e-9, lr=self.lr)
        return [optimizer]#, [OriginalScheduler(optimizer, dim_embed=self.d_model, warmup_steps=self.warmup_steps)]