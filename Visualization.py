import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import datasets, transforms
import matplotlib.pyplot as plt
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.datasets import load_digits


# Load MNIST dataset
transform = transforms.ToTensor()
X_train = datasets.MNIST(root='data', train=True, download=True, transform=transform)
y_train = datasets.MNIST(root='data', train=False, download=True, transform=transform)

train_loader = DataLoader(X_train, batch_size=64, shuffle=True)
test_loader = DataLoader(y_train, batch_size=64)

# Define a simple neural network
class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(28*28, 128)
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):
        x = x.view(-1, 28*28)
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return F.log_softmax(x, dim=1)

model = Net()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

# Training loop
for epoch in range(3):
    for images, labels in train_loader:
        optimizer.zero_grad()
        output = model(images)
        loss = F.nll_loss(output, labels)
        loss.backward()
        optimizer.step()
    print(f"Epoch {epoch+1} complete")

# Test accuracy
correct = 0
total = 0
with torch.no_grad():
    for images, labels in test_loader:
        output = model(images)
        pred = output.argmax(dim=1)
        correct += (pred == labels).sum().item()
        total += labels.size(0)

print(f"Test accuracy: {correct / total:.2f}")


class NeuralNet(nn.Module):
    def __init__(self):
        super(NeuralNet, self).__init__()
        self.model = nn.Sequential(
            nn.Linear(784, 128),   # Input → 128 neurons
            nn.ReLU(),
            nn.Linear(128, 64),    # 128 → 64 neurons
            nn.ReLU(),
            nn.Linear(64, 10),     # 64 → 10 neurons (classes)
            nn.Softmax(dim=1)
        )

    def forward(self, x):
        return self.model(x)

model = NeuralNet()
print(model)
# მოდელის კომპილაცია

# -----------------------------
# 1. Load example dataset (like MNIST)
# -----------------------------
digits = load_digits()
X = digits.data / 16.0   # normalize (0–1)
y = digits.target

# Split into train/validation (similar to validation_split=0.1)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.1, random_state=42)

# Convert to PyTorch tensors
X_train = torch.tensor(X_train, dtype=torch.float32)
y_train = torch.tensor(y_train, dtype=torch.long)
X_test = torch.tensor(X_test, dtype=torch.float32)
y_test = torch.tensor(y_test, dtype=torch.long)

# Data loaders (batch_size = 32)
train_loader = DataLoader(TensorDataset(X_train, y_train), batch_size=32, shuffle=True)
val_loader = DataLoader(TensorDataset(X_test, y_test), batch_size=32)

# -----------------------------
# 2. Define model (same as before)
# -----------------------------
class NeuralNet(nn.Module):
    def __init__(self):
        super(NeuralNet, self).__init__()
        self.model = nn.Sequential(
            nn.Linear(64, 128),   # input features = 64 for sklearn digits
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 10),
            nn.Softmax(dim=1)
        )

    def forward(self, x):
        return self.model(x)

model = NeuralNet()

# -----------------------------
# 3. Compile (equivalent)
# -----------------------------
criterion = nn.CrossEntropyLoss()          # same as 'sparse_categorical_crossentropy'
optimizer = optim.Adam(model.parameters()) # same as 'adam'

# -----------------------------
# 4. Train (fit)
# -----------------------------
EPOCHS = 5
for epoch in range(EPOCHS):
    model.train()
    total_loss, correct, total = 0, 0, 0

    for X_batch, y_batch in train_loader:
        optimizer.zero_grad()
        outputs = model(X_batch)
        loss = criterion(outputs, y_batch)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        _, predicted = torch.max(outputs.data, 1)
        total += y_batch.size(0)
        correct += (predicted == y_batch).sum().item()

    train_acc = correct / total

    # Validation accuracy
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for X_batch, y_batch in val_loader:
            outputs = model(X_batch)
            _, predicted = torch.max(outputs.data, 1)
            total += y_batch.size(0)
            correct += (predicted == y_batch).sum().item()

    val_acc = correct / total

    print(f"Epoch {epoch+1}/{EPOCHS} | Loss: {total_loss/len(train_loader):.4f} | "
          f"Train Acc: {train_acc:.4f} | Val Acc: {val_acc:.4f}")

# Assume model is your PyTorch model and it's already trained
# X_test, y_test are torch tensors
# X_test shape: [num_samples, 784]
# y_test shape: [num_samples]

# Put model in evaluation mode
model.eval()

# Evaluate accuracy and loss
criterion = nn.CrossEntropyLoss()
with torch.no_grad():  # no gradient needed during evaluation
    outputs = model(X_test)
    test_loss = criterion(outputs, y_test).item()
    _, predicted = torch.max(outputs, 1)
    correct = (predicted == y_test).sum().item()
    test_acc = correct / y_test.size(0)

print(f"Test Loss: {test_loss:.4f}, Test Accuracy: {test_acc*100:.2f}%")

# Display first 10 predictions
for i in range(10):
    plt.imshow(X_test[i].reshape(8,8), cmap='gray')
    plt.title(f"True: {y_test[i].item()}, Pred: {predicted[i].item()}")
    plt.axis('off')
    plt.show()