import matplotlib.pyplot as plt
import torch 

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def forecast(model, input_seq, input_cov):
    model.eval()

    input_seq = torch.as_tensor(input_seq, device=DEVICE, dtype=torch.float32)
    input_cov = torch.as_tensor(input_cov, device=DEVICE, dtype=torch.float32)

    if len(input_seq.shape) == 2:
        input_seq = input_seq.unsqueeze(0)
        input_cov = input_cov.unsqueeze(0)
    
    pred = model(input_seq, input_cov).detach().cpu().numpy()[0]

    return pred


def plot_forecast(input_seq, pred, gt, filename=""):
    L = input_seq.shape[0]
    S, F = pred.shape  

    fig, axes = plt.subplots(F)
    for i in range(F):
        axes[i].plot(range(L), input_seq[:, i], c='C0')
        axes[i].plot(range(L, L+S), gt[:, i], label=f"GT({i})", c='C0')
        axes[i].plot(range(L, L+S), pred[:, i], label=f"PR({i})", c='C1')
        axes[i].legend()
    plt.savefig(filename+".png")
    plt.close(fig)