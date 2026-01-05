"""
# IFN680 project 1 Individual Report
Student Name: Pavindu Gunathilaka
Student ID: 12053988

Task 2 - best model

"""

import torch
import torch.nn as nn
import torchvision


class Classifier(nn.Module):
    """
    ResNet-based classifier with transfer learning
    Uses pretrained ResNet18 with custom final layers for mushroom classification
    """
        
    def __init__(self, num_classes=10, freeze_backbone=True):
        super().__init__()
        
        # Load pretrained ResNet18
        self.backbone = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.DEFAULT)
        
        # Get the number of features from the last layer
        num_features = self.backbone.fc.in_features
        
        self.backbone.fc = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(num_features, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(512, 256),
            nn.ReLU(inplace=True),
            nn.Linear(256, num_classes)
        )
        
        # Freeze backbone if specified
        if freeze_backbone:
            for param in self.backbone.parameters():
                param.requires_grad = False
            # Unfreeze the final classifier layers
            for param in self.backbone.fc.parameters():
                param.requires_grad = True
        
    def forward(self, x):
        return self.backbone(x)

class MyClassifier():
    """
    Wrapper class for the best performing model
    """
    
    def __init__(self):
        self.class_labels = [
            'edible_1', 'edible_2', 'edible_3', 'edible_4', 'edible_5',
            'poisonous_1', 'poisonous_2', 'poisonous_3', 'poisonous_4', 'poisonous_5'
        ]
        
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = None
        self.poison_threshold = 0.3  # Calibrated threshold for poison detection
        
    def setup(self, f_load=True, model_path='best_model.pth'):
        """
        Initialize the model and load trained weights
        """
        self.model = Classifier(num_classes=10, freeze_backbone=True)
        self.model.to(self.device)
        
        if f_load:
            try:
                state_dict = torch.load(model_path, map_location=self.device)
                self.model.load_state_dict(state_dict)
                print(f"Model loaded from {model_path}")
            except FileNotFoundError:
                print(f"Model file {model_path} not found. Using random weights.")
        
        self.model.eval()
    
    def test_image(self, image):
        """
        Predict class label for a single PIL image
        """
        if self.model is None:
            self.setup()
            
        # Preprocess image
        transform = torchvision.transforms.Compose([
            torchvision.transforms.Resize((224, 224)),
            torchvision.transforms.ToTensor(),
            torchvision.transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
        ])
        
        # Convert to tensor and add batch dimension
        image_tensor = transform(image).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            outputs = self.model(image_tensor)
            _, predicted = torch.max(outputs, 1)
            
        return self.class_labels[predicted.item()]
    
    def test_image_calibrated(self, image):
        """
        Determine if mushroom is poisonous (True) or edible (False)
        Uses calibrated threshold based on validation performance
        """
        if self.model is None:
            self.setup()
            
        # Preprocess image
        transform = torchvision.transforms.Compose([
            torchvision.transforms.Resize((224, 224)),
            torchvision.transforms.ToTensor(),
            torchvision.transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
        ])
        
        image_tensor = transform(image).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            outputs = self.model(image_tensor)
            probabilities = torch.softmax(outputs, dim=1)
            
            # Sum probabilities for poisonous classes (indices 5-9)
            poison_prob = torch.sum(probabilities[0, 5:]).item()
            
        return poison_prob > self.poison_threshold



