import os
import torch
from torchvision.datasets import SVHN
from torchvision import transforms
from torch.utils.data import DataLoader

def test_global_model(model, device):
    testset = SVHN(root="./data", split="test", download=True, transform=transforms.ToTensor())
    testloader = DataLoader(testset, batch_size=64)
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for x, y in testloader:
            x, y = x.to(device), y.to(device)
            outputs = model(x)
            correct += (outputs.argmax(1) == y).sum().item()
            total += y.size(0)
    return correct / total

def save_experiment_results(n_clients, history, test_acc, client_class_counts):
    result_dir = "results"
    os.makedirs(result_dir, exist_ok=True)
    filename = os.path.join(result_dir, f"clients_{n_clients}_summary.txt")
    with open(filename, "w") as f:
        f.write(f"Number of Clients: {n_clients}\n")
        f.write(f"Test Accuracy: {test_acc:.4f}\n\n")
        f.write("Client Data Distribution:\n")
        for cid, class_dist in client_class_counts.items():
            f.write(f" Client {cid}: {class_dist}\n")
