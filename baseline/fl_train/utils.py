from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Subset
import numpy as np

def load_svhn_data(n_clients):
    transform = transforms.Compose([
        transforms.Resize((32, 32)),
        transforms.ToTensor()
    ])
    train_dataset = datasets.SVHN(root="./data", split='train', download=True, transform=transform)
    data_len = len(train_dataset)
    indices = np.arange(data_len)
    np.random.shuffle(indices)
    partition_size = data_len // n_clients
    client_loaders = []
    for i in range(n_clients):
        subset_indices = indices[i * partition_size:(i + 1) * partition_size]
        subset = Subset(train_dataset, subset_indices)
        loader = DataLoader(subset, batch_size=64, shuffle=True)
        client_loaders.append(loader)
    return client_loaders
