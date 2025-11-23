import torch
from data import BOS_IDX, EOS_IDX, PAD_IDX, SRC_VOCAB_SIZE, TGT_VOCAB_SIZE, collate_fn, decode, encode, get_dataset_splits
from transformer import Transformer
from utils import create_mask, generate_square_subsequent_mask 


DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
EPOCHS = 500


def train_epoch(model, objective, optimizer, train_dataloader):
    model.train()
    losses = 0

    for batch in train_dataloader:
        src_batch, targ_batch = batch
        src_batch = src_batch.to(DEVICE)
        targ_batch = targ_batch.to(DEVICE)

        B, S = targ_batch.shape[0], targ_batch[:, 1:].shape[1]
        targ_input_batch = targ_batch[:, :-1]
        targ_gt_batch = targ_batch[:, 1:]

        optimizer.zero_grad()

        src_mask, targ_mask, _ = create_mask(src_batch, targ_input_batch, PAD_IDX)
        pred_token_probs = model(src_batch, targ_input_batch, src_mask, targ_mask)
        
        loss = objective(pred_token_probs.reshape(B*S, -1), targ_gt_batch.reshape(-1))
        loss.backward()

        optimizer.step()
        losses += loss.item()

    return losses / len(list(train_dataloader))


def translate(transformer, src_sentence: str):
    transformer.eval()
    src = torch.as_tensor(encode(src_sentence), device='cuda:0').reshape(1, -1)
    targ = torch.as_tensor([[BOS_IDX]], device='cuda:0')
    src_enc = transformer.encode(src)
    all_tokens = []

    while True:
        tgt_causal_mask = generate_square_subsequent_mask(targ.shape[-1]).unsqueeze(0)
        pred_probs = transformer.decode(src_enc, targ, targ_mask=tgt_causal_mask)
        pred_token = torch.argmax(pred_probs[:, -1, :], dim=-1).cpu().numpy()
        if pred_token[0] == EOS_IDX or len(all_tokens) >= 50:
            break
        all_tokens.append(pred_token[0])
        targ = torch.cat([targ, torch.as_tensor(pred_token, device='cuda:0').unsqueeze(-1)], dim=-1)
    return decode(all_tokens)


def evaluate(model, objective, val_dataloader):
    model.eval()
    losses = 0

    for batch in val_dataloader:
        src_batch, targ_batch = batch

        src_batch = src_batch.to(DEVICE)
        targ_batch = targ_batch.to(DEVICE)
        B, S = targ_batch.shape[0], targ_batch[:, 1:].shape[1]
        targ_input_batch = targ_batch[:, :-1]
        targ_gt_batch = targ_batch[:, 1:]

        src_mask, targ_mask, _ = create_mask(src_batch, targ_input_batch, PAD_IDX)
        pred_token_probs = model(src_batch, targ_input_batch, src_mask, targ_mask)
        loss = objective(pred_token_probs.reshape(B*S, -1), targ_gt_batch.reshape(-1))

        losses += loss.item()

    print(f"""Translation: 
        \n{translate(model, "Eine Gruppe von Menschen steht vor einem Iglu .")}\n
    """)
    return losses / len(list(val_dataloader))



if __name__ == "__main__":
    transformer = Transformer(SRC_VOCAB_SIZE, TGT_VOCAB_SIZE, 
                                       d_model=512, d_ff=512, n_layers=2, n_heads=8, dropout=0.1)
    print(f"Trainable parameters: {sum(p.numel() for p in transformer.parameters() if p.requires_grad)}")

    transformer.to(DEVICE)
    optimizer = torch.optim.Adam(transformer.parameters(), betas=(0.9, 0.98), eps=1e-9, lr=1e-4)
    objective = torch.nn.CrossEntropyLoss(ignore_index=PAD_IDX)

    train_ds, val_ds = get_dataset_splits()

    train_loader = torch.utils.data.DataLoader(train_ds, batch_size=128, collate_fn=collate_fn)  #, shuffle=True)
    val_loader = torch.utils.data.DataLoader(val_ds, batch_size=128, collate_fn=collate_fn)
    
    for epoch in range(1, EPOCHS+1):
        train_loss = train_epoch(transformer, objective, optimizer, train_loader)
        val_loss = evaluate(transformer, objective, val_loader)
        print((f"Epoch: {epoch}, Train loss: {train_loss:.3f}, Val loss: {val_loss:.3f}"))