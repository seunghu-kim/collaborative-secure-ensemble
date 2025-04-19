import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import datasets, transforms
import random
from torch.utils.data import Subset, DataLoader
import numpy as np

# Custom quadratic activation
class QuadraticActivation(nn.Module):
    def forward(self, x):
        return x ** 2

# TinyCNN model
class TinyCNN(nn.Module):
    def __init__(self):
        super(TinyCNN, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=2, stride=2),
            QuadraticActivation(),
            nn.Conv2d(64, 128, kernel_size=2, stride=2),
            QuadraticActivation(),
        )
        self.classifier = nn.Sequential(
            nn.Linear(128 * 8 * 8, 64),
            QuadraticActivation(),
            nn.Linear(64, 10)
        )

    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if torch.cuda.is_available():
    print("CUDA device name:", torch.cuda.get_device_name(0))
else:
    print("CUDA not available.")

# Parameters
tau = 0.06
print(f"Using tau = {tau}")

# Data loading
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

trainset = datasets.CIFAR10(root='./data', train=True, download=True, transform=transform)
testset = datasets.CIFAR10(root='./data', train=False, download=True, transform=transform)

# Randomly choose 5 training classes
random.seed(42)
all_classes = list(range(10))
train_classes = random.sample(all_classes, 5)

def filter_dataset(dataset, allowed_classes):
    indices = [i for i, (_, label) in enumerate(dataset) if label in allowed_classes]
    return Subset(dataset, indices)

trainset_filtered = filter_dataset(trainset, train_classes)
trainloader = DataLoader(trainset_filtered, batch_size=64, shuffle=True)
testloader = DataLoader(testset, batch_size=10, shuffle=False)

# Training (with LogitNorm loss)
def train_model(model, loader, epochs=30):
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()
    for epoch in range(epochs):
        running_loss = 0.0
        for inputs, labels in loader:
            inputs, labels = inputs.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(inputs)
            norm = outputs.norm(p=2, dim=1, keepdim=True)
            outputs_normed = outputs / (norm + 1e-7)
            loss = criterion(outputs_normed / tau, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
        print(f"Epoch {epoch+1}/{epochs}, Loss: {running_loss/len(loader):.4f}")

# Inference logging
def log_inference(model, dataloader, log_file, train_classes):
    model.eval()
    logs = []
    with torch.no_grad():
        for inputs, labels in dataloader:
            inputs, labels = inputs.to(device), labels.to(device)
            logits = model(inputs)
            raw_norms = logits.norm(p=2, dim=1, keepdim=True)
            logits_normed = logits / (raw_norms + 1e-7)
            softmax_raw = F.softmax(logits, dim=1)
            softmax_normed = F.softmax(logits_normed / tau, dim=1)

            for i in range(inputs.size(0)):
                label = labels[i].item()
                is_unseen = label not in train_classes
                pred_raw = torch.argmax(softmax_raw[i]).item()
                pred_norm = torch.argmax(softmax_normed[i]).item()

                check_raw = "✓" if pred_raw == label else "✗"
                check_norm = "✓" if pred_norm == label else "✗"

                logs.append(f"[Sample {i}]\n")
                logs.append(f"True Label: {label} {'(Unseen)' if is_unseen else '(Seen)'}\n")
                logs.append(f"Prediction (Raw): {pred_raw} {check_raw}\n")
                logs.append(f"Prediction (Normed): {pred_norm} {check_norm}\n")
                logs.append(f"Raw Logit: {logits[i].cpu().numpy().tolist()}\n")
                logs.append(f"Softmax (Raw): {softmax_raw[i].cpu().numpy().tolist()}\n")
                logs.append(f"Normalized Logit: {logits_normed[i].cpu().numpy().tolist()}\n")
                logs.append(f"Softmax (Normed): {softmax_normed[i].cpu().numpy().tolist()}\n")
                logs.append(f"Logit Norm (Raw): {raw_norms[i].item():.4f}\n")
                logs.append(f"Logit Norm (After Normalization): {logits_normed[i].norm().item():.4f}\n\n")
            break  # only 1 batch

    with open(log_file, "w") as f:
        f.writelines(logs)

# Run everything
model = TinyCNN().to(device)
train_model(model, trainloader, epochs=100)
log_inference(model, testloader, "logitnorm_inference_detailed_results.txt", train_classes)
