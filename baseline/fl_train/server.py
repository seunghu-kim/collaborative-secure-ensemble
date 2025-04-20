import flwr as fl

def main():
    strategy = fl.server.strategy.FedAvg(
        min_fit_clients=2,
        min_available_clients=2,
        fraction_fit=1.0
    )

    fl.server.start_server(server_address="[::]:8080", config={"num_rounds": 5}, strategy=strategy)

if __name__ == "__main__":
    main()
