import flwr as fl
from client import FlowerClient
from utils import load_svhn_data
from model import TinyCNN
import torch
import json

train_loaders_cache = {}
expected_client_count = 0

def client_fn(cid: str):
    cid_int = int(cid)
    if "train_loaders" not in train_loaders_cache or len(train_loaders_cache["train_loaders"]) <= cid_int:
        train_loaders_cache["train_loaders"] = load_svhn_data(expected_client_count)
    return FlowerClient(train_loaders_cache["train_loaders"][cid_int]).to_client()

def evaluate_global_model(model, device, loader):
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            outputs = model(x)
            _, predicted = torch.max(outputs.data, 1)
            total += y.size(0)
            correct += (predicted == y).sum().item()
    return correct / total if total > 0 else 0.0

def run_experiment(n_clients):
    global expected_client_count
    expected_client_count = n_clients
    train_loaders = load_svhn_data(n_clients)

    strategy = fl.server.strategy.FedAvg()
    hist = fl.simulation.start_simulation(
        client_fn=client_fn,
        num_clients=n_clients,
        config=fl.server.ServerConfig(num_rounds=5),
        client_resources={"num_cpus": 1},
        strategy=strategy,
    )

    # 평가 및 저장
    model = TinyCNN()
    final_parameters = hist.global_parameters
    params_dict = zip(model.state_dict().keys(), final_parameters.parameters)
    state_dict = {k: torch.tensor(v) for k, v in params_dict}
    model.load_state_dict(state_dict, strict=True)

    device = torch.device("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    accuracy = evaluate_global_model(model, device, train_loaders[0])  # 클라이언트 0의 데이터로 평가

    with open(f"global_accuracy_{n_clients}_clients.txt", "w") as f:
        f.write(f"Final Global Accuracy (client 0 data): {accuracy:.4f}\n")

    if hasattr(model, "get_all_params"):
        with open(f"global_model_params_{n_clients}_clients.json", "w") as f:
            json.dump(model.get_all_params(), f)

if __name__ == "__main__":
    for n in [2, 5, 10]:
        print(f"\n=== Starting experiment with {n} clients ===")
        run_experiment(n)
