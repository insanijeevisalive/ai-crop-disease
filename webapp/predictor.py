import torch
import torch.nn as nn
from PIL import Image
from torchvision import transforms
import json

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load class names
with open("class_names.json") as f:
    class_names = json.load(f)

# SAME model structure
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
            nn.Linear(64 * 16 * 16, 128),  # ✅ updated
            nn.ReLU(),
            nn.Linear(128, len(class_names))
        )

    def forward(self, x):
        x = self.conv(x)
        x = self.fc(x)
        return x


model = CNNModel(len(class_names))
model.load_state_dict(torch.load("models/plant_disease_model.pth", map_location=device))
model.to(device)
model.eval()

transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor()
])

def predict_image(image_file):
    image = Image.open(image_file).convert("RGB")
    image = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(image)
        probs = torch.softmax(outputs, dim=1)

        confidence, predicted = torch.max(probs, 1)

    return class_names[predicted.item()], round(confidence.item() * 100, 2)