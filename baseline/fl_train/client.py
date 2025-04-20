import torch
import flwr as fl
from torch.utils.data import DataLoader, Subset
from torchvision import transforms
from torchvision.datasets import SVHN
from typing import Dict, Tuple
from model import TinyCNN

class FlowerClient(fl.client.NumPyClient):
    def __init__(self, cid, train_loader, test_loader, device):
        self.cid = cid
        self.device = device
        self.model = TinyCNN().to(self.device)
        self.train_loader = train_loader
        self.test_loader = test_loader
        self.epochs = 5
        self.criterion = torch.nn.CrossEntropyLoss()
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=0.001)

    def get_parameters(self, config=None):
        return [val.cpu().numpy() for _, val in self.model.state_dict().items()]

    def set_parameters(self, parameters):
        state_dict = self.model.state_dict()
        for k, v in zip(state_dict.keys(), parameters):
            state_dict[k] = torch.tensor(v)
        self.model.load_state_dict(state_dict, strict=True)

    def fit(self, parameters, config):
        self.set_parameters(parameters)
        self.model.train()
        total_loss = 0.0
        total_samples = 0
        for _ in range(self.epochs):
            for x, y in self.train_loader:
                x, y = x.to(self.device), y.to(self.device)
                self.optimizer.zero_grad()
                outputs = self.model(x)
                loss = self.criterion(outputs, y)
                loss.backward()
                self.optimizer.step()
                total_loss += loss.item() * x.size(0)
                total_samples += x.size(0)
        avg_loss = total_loss / total_samples if total_samples > 0 else 0.0
        return self.get_parameters(), len(self.train_loader.dataset), {"loss": avg_loss}

    def evaluate(self, parameters, config):
        self.set_parameters(parameters)
        self.model.eval()
        correct, total, loss = 0, 0, 0.0
        with torch.no_grad():
            for x, y in self.test_loader:
                x, y = x.to(self.device), y.to(self.device)
                preds = self.model(x)
                loss += self.criterion(preds, y).item() * x.size(0)
                correct += (preds.argmax(1) == y).sum().item()
                total += y.size(0)
        return loss / total, total, {"accuracy": correct / total}

def load_data(cid: int, num_clients: int, batch_size: int = 32) -> Tuple[DataLoader, DataLoader, Dict[int, Dict[int, int]]]:
    transform = transforms.Compose([transforms.ToTensor()])
    trainset = SVHN(root="./data", split="train", download=True, transform=transform)
    testset = SVHN(root="./data", split="test", download=True, transform=transform)

    class_counts = {i: {} for i in range(num_clients)}
    class_indices = {i: [] for i in range(num_clients)}
    for label in range(10):
        indices = [i for i, t in enumerate(trainset.labels) if t == label]
        chunk_size = len(indices) // num_clients
        for client_id in range(num_clients):
            start = client_id * chunk_size
            end = start + chunk_size if client_id != num_clients - 1 else len(indices)
            class_indices[client_id].extend(indices[start:end])
            class_counts[client_id][label] = end - start

    train_loader = DataLoader(Subset(trainset, class_indices[cid]), batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(testset, batch_size=batch_size)
    return train_loader, test_loader, class_counts
