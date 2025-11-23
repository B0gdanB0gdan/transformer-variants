import lightning as L
from lit import LitTransformer
from data import get_dataset_splits, collate_fn
from torch.utils.data import DataLoader
from lightning.pytorch.callbacks import EarlyStopping
from lightning.pytorch.callbacks import ModelCheckpoint


if __name__ == "__main__":
    early_stopping = EarlyStopping(
        monitor='val_loss', 
        min_delta=0.001,
        patience=2
    )
    checkpoint_callback = ModelCheckpoint(
        dirpath='./saved_models',
        filename='tf_{epoch:02d}-{val_loss:.2f}',
        save_top_k=1,
        verbose=True,
        monitor='val_loss',
        mode='min',
    )

    trainer = L.Trainer(max_epochs=500,
                        default_root_dir="./lightning_logs/",
                        # early_stop_callback=early_stopping,
                        # gradient_clip_val=0.5,
                        callbacks=[checkpoint_callback])
    
    train_ds, val_ds = get_dataset_splits()

    train_loader = DataLoader(train_ds, batch_size=128, collate_fn=collate_fn)  #, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=128, collate_fn=collate_fn)

    lit_model = LitTransformer(d_model=512, d_ff=512, n_layers=3, n_heads=8, dropout=0.1, lr=1e-4)
    trainer.fit(model=lit_model, train_dataloaders=train_loader, val_dataloaders=val_loader)

