"""
# IFN680 project 1 Individual Report
Student Name: Pavindu Gunathilaka
Student ID: 12053988

Task 1 - dataloader

"""

import torch
import torchvision
import torchvision.transforms as transforms
import numpy as np
import matplotlib.pyplot as plt
from torch.utils.data import WeightedRandomSampler
from torch.utils.data import Subset, DataLoader, WeightedRandomSampler, random_split
import torch
import torchvision
import torchvision.transforms as transforms
import numpy as np

def loadData(filedir='trainval', batch_size=32):
    """
    Load and prepare the mushroom dataset for training and validation with 90/10 split.
    
    Args:
        filedir: Path to the data folder containing all images
        batch_size: Batch size for data loaders
        
    Returns:
        train_dataset, val_dataset, train_dataloader, val_dataloader
    """
    
    # ImageNet normalization values for pretrained models
    imagenet_means = (0.485, 0.456, 0.406)
    imagenet_stds = (0.229, 0.224, 0.225)
    
    # Data augmentation for training
    train_transform = transforms.Compose([
        transforms.RandomResizedCrop(224, scale=(0.6, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomRotation(20),
        transforms.ToTensor(),
        transforms.Normalize(imagenet_means, imagenet_stds)
    ])
    
    # Validation transform
    val_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(imagenet_means, imagenet_stds)
    ])
    
    # Load full dataset without transform first
    base_dataset = torchvision.datasets.ImageFolder(filedir)
    total_size = len(base_dataset)
    train_size = int(0.9 * total_size)
    val_size = total_size - train_size

    # Ensure reproducibility
    torch.manual_seed(42)
    train_indices, val_indices = random_split(range(total_size), [train_size, val_size])

    # Apply transforms separately
    full_train_dataset = torchvision.datasets.ImageFolder(filedir, transform=train_transform)
    full_val_dataset = torchvision.datasets.ImageFolder(filedir, transform=val_transform)

    train_dataset = Subset(full_train_dataset, train_indices.indices)
    val_dataset = Subset(full_val_dataset, val_indices.indices)

    # Handle class imbalance with WeightedRandomSampler
    train_labels = [full_train_dataset.targets[i] for i in train_indices.indices]
    lbls, counts = np.unique(train_labels, return_counts=True)
    class_weights = torch.DoubleTensor([1.0 / count for count in counts])
    sample_weights = torch.DoubleTensor([class_weights[label] for label in train_labels])

    sampler = WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(train_labels),
        replacement=True
    )

    # Create data loaders
    train_dataloader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        sampler=sampler,
        num_workers=0,
        pin_memory=False
    )

    val_dataloader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=False
    )

    return train_dataset, val_dataset, train_dataloader, val_dataloader

def visualize_data_samples(train_dataloader, class_labels, num_samples=10):
    """
    Visualize sample images from the training dataset
    
    Args:
        train_dataloader: Training data loader
        class_labels: List of class names
        num_samples: Number of samples to display
    """
    # Get a batch of training data
    data_iter = iter(train_dataloader)
    images, labels = next(data_iter)
    
    # Create figure
    fig, axes = plt.subplots(2, 5, figsize=(15, 6))
    axes = axes.ravel()
    
    for idx in range(min(num_samples, len(images))):
        # Denormalize image for visualization
        img = images[idx]
        img = img * torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1) + torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        img = torch.clamp(img, 0, 1)
        
        # Convert to numpy and transpose for matplotlib
        img_np = img.numpy().transpose((1, 2, 0))
        
        # Display image
        axes[idx].imshow(img_np)
        axes[idx].set_title(f'{class_labels[labels[idx]]}')
        axes[idx].axis('off')
    
    plt.tight_layout()
    plt.show()
    
def analyze_class_distribution(dataset):
    """
    Analyze and visualize class distribution in a dataset or Subset.
    
    Args:
        dataset: PyTorch dataset or Subset
    """
    # Handle Subset case
    if isinstance(dataset, torch.utils.data.Subset):
        base_dataset = dataset.dataset
        indices = dataset.indices
        labels = [base_dataset.targets[i] for i in indices]
        class_names = base_dataset.classes
    else:
        labels = dataset.targets
        class_names = dataset.classes

    # Count samples per class
    unique_labels, counts = np.unique(labels, return_counts=True)

    # Create bar plot
    plt.figure(figsize=(12, 6))
    bars = plt.bar(range(len(class_names)), counts)
    plt.xlabel('Class')
    plt.ylabel('Number of Samples')
    plt.title('Class Distribution in Dataset')
    plt.xticks(range(len(class_names)), class_names, rotation=45, ha='right')

    # Add count labels on bars
    for bar, count in zip(bars, counts):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                 str(count), ha='center', va='bottom')

    plt.tight_layout()
    plt.show()

    # Print statistics
    print(f"Total samples: {len(labels)}")
    print(f"Number of classes: {len(class_names)}")
    print(f"Min samples per class: {min(counts)}")
    print(f"Max samples per class: {max(counts)}")
    print(f"Average samples per class: {np.mean(counts):.2f}")
    print(f"Class imbalance ratio: {max(counts)/min(counts):.2f}")