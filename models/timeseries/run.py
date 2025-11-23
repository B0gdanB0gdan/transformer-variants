from train_loop import train_loop
import hydra
from omegaconf import DictConfig, OmegaConf
import math 

OmegaConf.register_new_resolver("times_net_dmodel", lambda c, d_min, d_max: min(d_max, max(d_min, 2**math.ceil(math.log(c)))))
OmegaConf.register_new_resolver("eval", eval)


@hydra.main(version_base=None, config_path="config", config_name="config")
def run(cfg : DictConfig):
    print("Config:")
    print(OmegaConf.to_yaml(cfg, resolve=True))
    train_loop(cfg)


if __name__ == "__main__":
    run()