import flwr as fl
import torch
from client import FlowerClient, load_data
from model import TinyCNN
from utils import test_global_model, save_experiment_results
from flwr.common import Context

LOCAL_EPOCHS = 2
BATCH_SIZE = 32
CLIENT_COUNTS = [2]
NUM_ROUNDS = 5

client_indices_cache = {}
device = torch.device("mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu"))
current_num_clients = 0

def client_fn(cid: str) -> fl.client.Client:
    cid_int = int(cid)
    trainloader, testloader, class_counts = load_data(cid_int, current_num_clients, BATCH_SIZE)
    client_indices_cache[cid_int] = class_counts
    return FlowerClient(cid_int, trainloader, testloader, device).to_client()

def fit_config(rnd: int):
    return {"epochs": LOCAL_EPOCHS, "batch_size": BATCH_SIZE}

def aggregate_fit_metrics(metrics):
    losses = [m["loss"] for _, m in metrics]
    return {"loss": sum(losses) / len(losses)}

def run_experiment(num_clients: int):
    global current_num_clients
    current_num_clients = num_clients
    client_indices_cache.clear()

    strategy = fl.server.strategy.FedAvg(
        fraction_fit=1.0,
        fraction_evaluate=1.0,
        min_fit_clients=num_clients,
        min_evaluate_clients=num_clients,
        min_available_clients=num_clients,
        on_fit_config_fn=fit_config,
        fit_metrics_aggregation_fn=aggregate_fit_metrics,
    )

    try:
        history = fl.simulation.start_simulation(
            client_fn=client_fn,
            num_clients=num_clients,
            config=fl.server.ServerConfig(num_rounds=NUM_ROUNDS),
            strategy=strategy,
            client_resources={"num_cpus": 1},
        )
    except Exception as e:
        print(f"Simulation failed for {num_clients} clients: {e}")
        import traceback
        traceback.print_exc()
        return

    try:
        if hasattr(history, 'metrics_distributed_fit') and len(history.metrics_distributed_fit) > 0:
            final_parameters = history.parameters
            if final_parameters is not None:
                model = TinyCNN().to(device)
                weights = fl.common.parameters_to_ndarrays(final_parameters)
                state_dict = dict(zip(model.state_dict().keys(), [torch.tensor(w) for w in weights]))
                model.load_state_dict(state_dict, strict=True)
                test_acc = test_global_model(model, device)
                save_experiment_results(num_clients, history, test_acc, client_indices_cache)
                print(f"✅ Finished experiment for {num_clients} clients. Accuracy: {test_acc:.4f}")
            else:
                print(f"⚠️ No parameters found in history for {num_clients} clients")
        else:
            print(f"⚠️ Invalid history structure for {num_clients} clients")
            print(f"History structure: {dir(history)}")
            if hasattr(history, 'metrics_distributed_fit'):
                print(f"metrics_distributed_fit length: {len(history.metrics_distributed_fit)}")
    except Exception as e:
        print(f"Post-processing failed for {num_clients} clients: {e}")
        import traceback
        traceback.print_exc()

def main():
    for n in CLIENT_COUNTS:
        run_experiment(n)

if __name__ == "__main__":
    main()
