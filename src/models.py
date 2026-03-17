import torch
import torch.nn as nn
import torchvision.models as models

class MultiModalFusionModel(nn.Module):
    def __init__(self, num_tabular_features, num_classes=2):
        super(MultiModalFusionModel, self).__init__()
        
        # 1. Image Branch (CNN)
        # Using ResNet18 for efficiency in this simulation
        self.cnn = models.resnet18(pretrained=True)
        # Freeze early layers
        for param in self.cnn.parameters():
            param.requires_grad = False
        
        # Replace the final FC layer with a feature extractor
        num_ftrs = self.cnn.fc.in_features
        self.cnn.fc = nn.Identity()
        
        # 2. Tabular Branch (MLP)
        self.mlp = nn.Sequential(
            nn.Linear(num_tabular_features, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 32),
            nn.ReLU()
        )
        
        # 3. Fusion Layer
        # Concatenate 512 (CNN) + 32 (MLP) features
        self.classifier = nn.Sequential(
            nn.Linear(num_ftrs + 32, 64),
            nn.ReLU(),
            nn.Linear(64, num_classes)
        )

    def forward(self, image, tabular_data):
        # Extract features from image
        img_features = self.cnn(image) # Shape: (batch, 512)
        
        # Extract features from tabular data
        tab_features = self.mlp(tabular_data) # Shape: (batch, 32)
        
        # Concatenate
        combined = torch.cat((img_features, tab_features), dim=1)
        
        # Final classification
        logits = self.classifier(combined)
        return logits

class ImageOnlyModel(nn.Module):
    """Fallback model for cases where tabular data is missing."""
    def __init__(self, num_classes=2):
        super(ImageOnlyModel, self).__init__()
        self.cnn = models.resnet18(pretrained=True)
        num_ftrs = self.cnn.fc.in_features
        self.cnn.fc = nn.Linear(num_ftrs, num_classes)

    def forward(self, x):
        return self.cnn(x)

if __name__ == "__main__":
    # Test individual components
    model = MultiModalFusionModel(num_tabular_features=10)
    test_img = torch.randn(1, 3, 224, 224)
    test_tab = torch.randn(1, 10)
    output = model(test_img, test_tab)
    print(f"Model output shape: {output.shape}")
    print("Multi-modal model initialized successfully.")
