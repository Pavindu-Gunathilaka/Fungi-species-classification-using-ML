"""
# IFN680 project 1 Individual Report
Student Name: Pavindu Gunathilaka
Student ID: 12053988

Task 3 - small model

"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as transforms
from PIL import Image
import numpy as np

class Classifier(nn.Module):
    """
    Define your lightweight model here (< 2M parameters).

    """
    def __init__(self,f_load=True):
        super().__init__()
        
        # More balanced CNN architecture
        # Input: 3x224x224
        
        # Initial conv with moderate stride
        self.conv1 = nn.Conv2d(3, 24, kernel_size=5, stride=2, padding=2)  # 24x112x112
        self.bn1 = nn.BatchNorm2d(24)
        
        # Depthwise separable conv block 1
        self.conv2_dw = nn.Conv2d(24, 24, kernel_size=3, stride=1, padding=1, groups=24)  # 24x112x112
        self.conv2_pw = nn.Conv2d(24, 48, kernel_size=1)  # 48x112x112
        self.bn2 = nn.BatchNorm2d(48)
        self.pool2 = nn.MaxPool2d(2, 2)  # 48x56x56
        
        # Depthwise separable conv block 2
        self.conv3_dw = nn.Conv2d(48, 48, kernel_size=3, stride=1, padding=1, groups=48)  # 48x56x56
        self.conv3_pw = nn.Conv2d(48, 96, kernel_size=1)  # 96x56x56
        self.bn3 = nn.BatchNorm2d(96)
        self.pool3 = nn.MaxPool2d(2, 2)  # 96x28x28
        
        # Depthwise separable conv block 3
        self.conv4_dw = nn.Conv2d(96, 96, kernel_size=3, stride=1, padding=1, groups=96)  # 96x28x28
        self.conv4_pw = nn.Conv2d(96, 256, kernel_size=1)  # 144x28x28
        self.bn4 = nn.BatchNorm2d(256)
        self.pool4 = nn.MaxPool2d(2, 2)  # 144x14x14
        
        # Depthwise separable conv block 4
        self.conv5_dw = nn.Conv2d(256, 256, kernel_size=3, stride=1, padding=1, groups=256)  # 144x14x14
        self.conv5_pw = nn.Conv2d(256, 512, kernel_size=1)  # 192x14x14
        self.bn5 = nn.BatchNorm2d(512)
        self.pool5 = nn.MaxPool2d(2, 2)  # 512x7x7
        
        # Final conv block for feature extraction
        self.conv6_dw = nn.Conv2d(512, 512, kernel_size=3, stride=1, padding=1, groups=512)  # 192x7x7
        self.conv6_pw = nn.Conv2d(512, 1024, kernel_size=1)  # 512x7x7
        self.bn6 = nn.BatchNorm2d(1024)
        
        # Global average pooling
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))  # 512x1x1
        
        # Classifier with intermediate layer
        self.dropout1 = nn.Dropout(0.3)
        self.fc1 = nn.Linear(1024, 256)
        self.dropout2 = nn.Dropout(0.5)
        self.fc2 = nn.Linear(256, 10)  # 10 classes
        
    def forward(self, x):

        # Initial conv
        x = F.relu(self.bn1(self.conv1(x)))
        
        # Depthwise separable conv block 1
        x = self.conv2_dw(x)
        x = F.relu(self.bn2(self.conv2_pw(x)))
        x = self.pool2(x)
        
        # Depthwise separable conv block 2
        x = self.conv3_dw(x)
        x = F.relu(self.bn3(self.conv3_pw(x)))
        x = self.pool3(x)
        
        # Depthwise separable conv block 3
        x = self.conv4_dw(x)
        x = F.relu(self.bn4(self.conv4_pw(x)))
        x = self.pool4(x)
        
        # Depthwise separable conv block 4
        x = self.conv5_dw(x)
        x = F.relu(self.bn5(self.conv5_pw(x)))
        x = self.pool5(x)
        
        # Final conv block
        x = self.conv6_dw(x)
        x = F.relu(self.bn6(self.conv6_pw(x)))
        
        # Global average pooling and classification
        x = self.global_pool(x)
        x = x.view(x.size(0), -1)
        
        # FC layers with dropout
        x = self.dropout1(x)
        x = F.relu(self.fc1(x))
        x = self.dropout2(x)
        x = self.fc2(x)
                
        return x    


class MyClassifier():
    
    ''' Myclassifier wrapper for the best lightweight model. Do not change the class name. Do not change any of the existing function names.'''
    
    def __init__(self):
        self.class_labels = [
            'edible_1',
            'edible_2',
            'edible_3',
            'edible_4',
            'edible_5',
            'poisonous_1',
            'poisonous_2',
            'poisonous_3',
            'poisonous_4',
            'poisonous_5'
        ]
        
        # TODO you can define any additional attributes needed below

        # Intialize model and other attributes
        self.classifier = None
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.threshold = 0.101 # for binary classification calibration

        # Image preprocesing transforms
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225])
        ])
        
    def setup(self,f_load=True):
        ''' This function will initialise your model. 
            You will need to load the model architecture and load any saved weights file your model relies on.
        '''
        # TODO implement the model loading here
        
        # Initialize the model
        self.classifier = Classifier(f_load=f_load)
        self.classifier.to(self.device)

        if f_load:
            try:
                # Load pre-trained weights if available
                checkpoint = torch.load('task3_model_weights.pth', map_location=self.device)
                self.classifier.load_state_dict(checkpoint['model_state_dict'])
                self.threshold = checkpoint.get('threshold', 0.101)
                print("Model weights loaded successfully!")
            except FileNotFoundError:
                print("No pre-trained weights found. Model initialized with random weights.")
            except Exception as e:
                print(f"Error loading weights: {e}")

        self.classifier.eval()

        # Print model parameters count
        total_params = sum(p.numel() for p in self.classifier.parameters())
        print(f"Total model parameters: {total_params:,}")
        if total_params >= 2_000_000:
            print("WARNING: Model has more than 2M parameters!")

    def test_image(self, image):
        ''' This function will be given a PIL image, and should return the predicted class label for that image. 
            Currently the function is returning a random label.
                
        '''
        # TODO implement the image classification here
        if self.classifier is None:
            raise RuntimeError("Model not initialized. Call setup() first.")
        
        # Preprocess the image
        if isinstance(image, Image.Image):
            image_tensor = self.transform(image).unsqueeze(0).to(self.device)
        else:
            # If its already a tensor
            image_tensor = image.to(self.device)
            if len(image_tensor.shape) == 3:
                image_tensor = image_tensor.unsqueeze(0)

        # Make prediction
        with torch.no_grad():
            outputs = self.classifier(image_tensor)
            _, predicted = torch.max(outputs, 1)
            predicted_idx = predicted.item()

        return self.class_labels[predicted_idx]
    
    def test_image_calibrated(self, image):
        ''' This function will be given a PIL image, and should return True if the mushroom is poisonous and False otherwise.
        '''
        # TODO implement your calibrated classification here    
        if self.classifier is None:
            raise RuntimeError("Model not initialized. Call setup() first.")
        
        # Preprocess the image
        if isinstance(image, Image.Image):
            image_tensor = self.transform(image).unsqueeze(0).to(self.device)
        else:
            # If its already a tensor
            image_tensor = image.to(self.device)
            if len(image_tensor.shape) == 3:
                image_tensor = image_tensor.unsqueeze(0)

        # Make prediction
        with torch.no_grad():
            outputs = self.classifier(image_tensor)
            probabilities = F.softmax(outputs, dim=1)

            # Sum probabilities for poisonous classes (indices 5-9)
            poisonous_prob = torch.sum(probabilities[:, 5:], dim=1).item()

            # Return True if Poisonous probability > threshold
            is_poisonous = poisonous_prob > self.threshold
        
        return is_poisonous