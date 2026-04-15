import torch
import torch.nn as nn
import torch.optim as optim
from lr_controller import LRController
import random

# Create synthetic training data
def generate_sample():
    emotion = random.uniform(-1, 1)
    loss = random.uniform(0.2, 1.0)
    loss_delta = random.uniform(-0.2, 0.2)

    # Rule-based target (teacher)
    if emotion < -0.2 or loss_delta > 0:
        target = 0.5
    elif emotion > 0.2 and loss_delta < 0:
        target = 1.5
    else:
        target = 1.0

    return [emotion, loss, loss_delta], target

# Dataset
X, y = [], []
for _ in range(3000):
    features, target = generate_sample()
    X.append(features)
    y.append([target])

X = torch.tensor(X, dtype=torch.float32)
y = torch.tensor(y, dtype=torch.float32)

# Model
model = LRController()
criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=0.01)

# Training loop
for epoch in range(200):
    optimizer.zero_grad()
    output = model(X)
    loss = criterion(output, y)
    loss.backward()
    optimizer.step()

    if epoch % 20 == 0:
        print(f"Epoch {epoch}, Loss: {loss.item():.4f}")

# Save model
torch.save(model.state_dict(), "lr_controller.pth")
print("Training complete. Model saved.")
