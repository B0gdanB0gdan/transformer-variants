import torch.nn as nn
import torch as th


def mlc(sizes, activation, output_activation=nn.Identity):
    layers = []
    for j in range(len(sizes)-1):
        act = activation if j < len(sizes)-2 else output_activation
        layers += [nn.Conv1d(in_channels=sizes[j], out_channels=sizes[j+1], 
                             kernel_size=3,
                             padding=2,
                             padding_mode='circular'), 
                   nn.BatchNorm1d(sizes[j]), 
                   act(), 
                   nn.MaxPool1d(kernel_size=3, stride=2, padding=1)]
    return nn.Sequential(*layers)
    

def mlp(sizes, dropout, activation, output_activation=nn.Identity):
    layers = []
    for j in range(len(sizes)-1):
        act = activation if j < len(sizes)-2 else output_activation
        layers += [nn.Linear(sizes[j], sizes[j+1]), act(), nn.Dropout(dropout)]
    return nn.Sequential(*layers)


class MLP(nn.Module):
    def __init__(self, input_dim, output_dim, hidden_sizes=[],
                 dropout=0.1, activation=nn.ReLU, output_activation=nn.Identity):
        super().__init__()
        self.mlp = mlp(sizes=[input_dim] + hidden_sizes + [output_dim], 
                       dropout=dropout,
                       activation=activation, output_activation=output_activation)

    def forward(self, x):
        return self.mlp(x)
    

class MLC(nn.Module):
    def __init__(self, input_dim, output_dim, hidden_sizes=[], 
                 dropout=0.1, activation=nn.ReLU, output_activation=nn.Identity):
        super().__init__()
        self.mlc = mlc(sizes=[input_dim] + hidden_sizes + [output_dim], 
                       dropout=dropout,
                       activation=activation, output_activation=output_activation)

    def forward(self, x):
        return self.mlc(x)
    

