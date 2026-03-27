import torch
import torch.nn as nn
import torch.optim as optim
from dataset_loader import get_data_loaders
import json
import os

# Device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("Loading dataset...")
train_loader, num_classes = get_data_loaders()

print("Classes:", num_classes)

# Save class names
with open("class_names.json", "w") as f:
    json.dump(train_loader.dataset.classes, f)

# ✅ Custom CNN Model
class CNNModel(nn.Module):
    def __init__(self, num_classes):
        super(CNNModel, self).__init__()

        self.conv = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(16, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )

        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 16 * 16, 128),  # ✅ updated for 128x128
            nn.ReLU(),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        x = self.conv(x)
        x = self.fc(x)
        return x


model = CNNModel(num_classes).to(device)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

print("Starting training...")

epochs = 3

for epoch in range(epochs):
    total_loss = 0

    for i, (images, labels) in enumerate(train_loader):

        images, labels = images.to(device), labels.to(device)

        outputs = model(images)
        loss = criterion(outputs, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

        if i % 50 == 0:
            print(f"Epoch {epoch+1}, Step {i}, Loss: {loss.item():.4f}")

    print(f"Epoch {epoch+1} completed, Total Loss: {total_loss:.4f}")

# Save model
if not os.path.exists("models"):
    os.makedirs("models")

torch.save(model.state_dict(), "models/plant_disease_model.pth")

print("Model saved successfully!")  