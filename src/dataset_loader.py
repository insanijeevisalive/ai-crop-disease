from torchvision import datasets, transforms
from torch.utils.data import DataLoader

def get_data_loaders():

    transform = transforms.Compose([
        transforms.Resize((128, 128)),
        transforms.ToTensor()
    ])

    train_dataset = datasets.ImageFolder(
    root="dataset/New Plant Diseases Dataset(Augmented)/New Plant Diseases Dataset(Augmented)/train",
    transform=transform
)

    train_loader = DataLoader(
        train_dataset,
        batch_size=16,
        shuffle=True
    )

    return train_loader, len(train_dataset.classes)