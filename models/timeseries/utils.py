import os
from datetime import datetime
from omegaconf import OmegaConf
import torch 
import yaml 


def read_yaml(file_path):
    if os.path.exists(file_path):
        with open(file_path, 'r') as file:
            data = yaml.safe_load(file)
        return data
    else:
        return None

def update_yaml(file_path, key, value):
    data = read_yaml(file_path) or {}
    data[key] = value
    with open(file_path, 'w') as file:
        yaml.dump(data, file)


class TimeseriesExperiment:
    def __init__(self, cfg):
        self.cfg = cfg
        cwd = os.getcwd()
        self.current_results_path = os.path.join(cwd, "models/timeseries/results/")
        self.experiment_path = os.path.join(cwd, f"models/timeseries/results/{cfg.model.model_class}/")
        self.exp_time = datetime.now().strftime('%d-%m-%y-%H_%M')
        transformer_variant_args = OmegaConf.to_container(cfg.model.model_args, resolve=True)
        self.exp_args = "-".join([f"{key}={value}" for key, value in transformer_variant_args.items()])
        self.model_res_path = f"{self.experiment_path}/{self.exp_args}/{self.exp_time}"

        os.makedirs(self.current_results_path, exist_ok=True)
        os.makedirs(self.experiment_path, exist_ok=True)
        os.makedirs(self.model_res_path, exist_ok=True)

    def save_model(self, pt_model, score):
        # save config 
        score = round(score, 3)
        torch.save(pt_model, f"{self.model_res_path}/model_{score}.pth")
        conf_yaml = OmegaConf.to_yaml(self.cfg, resolve=True)
        with open(f"{self.model_res_path}/config.yaml", 'w') as outfile:
            yaml.dump(conf_yaml, outfile, default_flow_style=False)

    def load_best_model(self):
        models = os.listdir(self.model_res_path)
        models = [model for model in models if model.endswith(".pth")]
        best_model = sorted(models, key=lambda x: float(x.split("_")[1].removesuffix(".pth")))[0]
        return torch.load(f"{self.model_res_path}/{best_model}")