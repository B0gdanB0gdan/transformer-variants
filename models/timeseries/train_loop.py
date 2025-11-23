import numpy as np
from omegaconf import OmegaConf
import torch
from schedulers import OriginalScheduler
import matplotlib.pyplot as plt
from data_provider.data_factory import data_provider
import importlib
from utils import TimeseriesExperiment, update_yaml
from forecast import forecast, plot_forecast


DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def train_epoch(model, objective, optimizer, train_dataloader, self_supervised=True, clip_grad=False):
    model.train()
    losses = 0

    for batch in train_dataloader:
        input_seq, targ_seq, input_cov, _ = batch
        input_seq = input_seq.to(DEVICE).float()
        input_cov = input_cov.to(DEVICE).float()
        targ_seq = targ_seq.to(DEVICE).float()

        optimizer.zero_grad()

        if self_supervised:
            forecast, target, mask = model(input_seq, covariates=input_cov)
            loss = objective(forecast * mask, target * mask) 
        else:
            forecast = model(input_seq, covariates=input_cov)
            loss = objective(forecast, targ_seq)

        loss.backward()
        if clip_grad:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        losses += loss.item()

    return losses / len(list(train_dataloader))


def eval_epoch(model, objective, val_dataloader, self_supervised=True):
    model.eval()
    losses = 0

    for batch in val_dataloader:
        input_seq, targ_seq, input_cov, _ = batch
        input_seq = input_seq.to(DEVICE).float()
        input_cov = input_cov.to(DEVICE).float()
        targ_seq = targ_seq.to(DEVICE).float()

        if self_supervised:
            forecast, target, mask = model(input_seq, covariates=input_cov)
            loss = objective(forecast * mask, target * mask) 
        else:
            forecast = model(input_seq, covariates=input_cov)
            loss = objective(forecast, targ_seq)

        losses += loss.item()

    return losses / len(list(val_dataloader))

def train_loop(cfg):
    train_data, train_loader = data_provider(cfg.data, 'train', batch_size=cfg.train.batch_size)
    val_data, val_loader = data_provider(cfg.data, 'val', batch_size=cfg.train.batch_size)
    test_data, test_loader = data_provider(cfg.data, 'test', batch_size=cfg.train.batch_size)

    experiment = TimeseriesExperiment(cfg)

    module = importlib.import_module("models")
    transformer_variant_class = getattr(module, cfg.model.model_class)
    transformer_variant_args = OmegaConf.to_container(cfg.model.model_args, resolve=True)
    transformer_variant = transformer_variant_class(**transformer_variant_args)
    
    optimizer = torch.optim.Adam(transformer_variant.parameters(), lr=cfg.train.lr)
    scheduler = OriginalScheduler(optimizer, dim_embed=cfg.model.model_args.d_model, warmup_steps=10000)
    objective = torch.nn.MSELoss()  # torch.nn.SmoothL1Loss(beta=0.1)
    transformer_variant.to(DEVICE)

    num_params = sum(p.numel() for p in transformer_variant.parameters() if p.requires_grad)
    total_size_bytes = sum(p.numel() * p.element_size() for p in transformer_variant.parameters() if p.requires_grad)
    total_size_mb = total_size_bytes / (1024.0 ** 2)

    print("#Trainable parameters: {:d} \t Size (MBs): {:.2f}".format(num_params, total_size_mb))
    
    last_val_loss, cnt = np.inf, 0

    for epoch in range(1, cfg.train.epochs+1):
        train_loss = train_epoch(transformer_variant, objective, optimizer, train_loader, self_supervised=cfg.train.self_supervised)
        # scheduler.step()
        val_loss = eval_epoch(transformer_variant, objective, val_loader, self_supervised=cfg.train.self_supervised)

        print((f"Epoch: {epoch}, Train loss: {train_loss:.3f}, Val loss: {val_loss:.3f}"))

        # early stopping
        if val_loss < last_val_loss:
            print((f"Saving new best model ... Val loss reached {val_loss:.3f}"))
            experiment.save_model(transformer_variant, score=val_loss)
            cnt = 0
            last_val_loss = val_loss
        else:
            cnt += 1
            if cnt == cfg.train.patience:
                break

        if not cfg.train.self_supervised:
            # last sample may be incomplete
            idx = np.random.randint(0, len(test_data)-1)
            train_seq, train_gt, train_cov, _ = train_data[idx]
            test_seq, test_gt, test_cov, _ = test_data[idx]

            train_pred = forecast(transformer_variant, input_seq=train_seq, input_cov=train_cov)
            test_pred = forecast(transformer_variant, input_seq=test_seq, input_cov=test_cov)
            plot_forecast(input_seq=train_data.inverse_transform(train_seq),
                          pred=train_data.inverse_transform(train_pred),
                          gt=train_data.inverse_transform(train_gt),
                          filename=f"{experiment.current_results_path}/forecast_train")
            plot_forecast(input_seq=test_data.inverse_transform(test_seq),
                          pred=test_data.inverse_transform(test_pred),
                          gt=test_data.inverse_transform(test_gt),
                          filename=f"{experiment.current_results_path}/forecast_test")

    print("Testing best model ...")
    best_variant = experiment.load_best_model()
    test_mse = 0
    for i, sample in enumerate(train_loader):
        test_seq, test_gt, test_cov, _ = sample
        test_pred = forecast(best_variant, input_seq=test_seq, input_cov=test_cov)
        test_seq, test_gt = test_seq.numpy()[0], test_gt.numpy()[0]
        if i < 100:
            plot_forecast(input_seq=test_data.inverse_transform(test_seq),
                          pred=test_data.inverse_transform(test_pred),
                          gt=test_data.inverse_transform(test_gt),
                          filename=f"{experiment.model_res_path}/forecast_test")
        # unnormalized mse
        test_mse += np.mean((test_pred - test_gt)**2)
    test_mse /= len(train_loader)
    print(f"Test MSE: {test_mse:.3f}")
    update_yaml(f"{experiment.current_results_path}/test_results.yaml", f"{cfg.model.model_class}/{cfg.data.data_path}", f"{test_mse:.3f}") 
