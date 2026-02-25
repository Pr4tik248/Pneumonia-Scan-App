import torch
import torch.nn as nn
import numpy as np
from PIL import Image
from pathlib import Path

# Model Architecture (same as in train.py)
class PneumoniaCNN(nn.Module):
    """
    CNN for pneumonia detection from chest X-rays
    """
    def __init__(self, num_classes=2):
        super(PneumoniaCNN, self).__init__()
        
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Dropout(0.25),
            
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Dropout(0.25),
            
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Dropout(0.25),
            
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Dropout(0.25),
        )
        
        self.classifier = nn.Sequential(
            nn.Linear(256 * 8 * 8, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.6),
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.6),
            nn.Linear(256, num_classes)
        )
    
    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x
    
    def get_features(self, x):
        """Extract intermediate features for reliability layer"""
        x = self.features(x)
        x = x.view(x.size(0), -1)
        return x

# Initialize model
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = None

def load_model():
    """Load the trained pneumonia detection model"""
    global model
    
    model_path = Path("models/pneumonia_model.pth")
    
    if not model_path.exists():
        print("⚠️  Trained model not found. Using fallback prediction.")
        print("   Run: python train.py")
        return False
    
    model = PneumoniaCNN(num_classes=2)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model = model.to(device)
    model.eval()
    print("✓ Loaded trained pneumonia detection model")
    return True

def predict(image_path):
    """
    Predicts pneumonia using trained CNN.
    Returns probability of pneumonia and feature embedding.
    """
    global model
    
    # Load model on first call
    if model is None:
        model_loaded = load_model()
        if not model_loaded:
            # Fallback to dummy prediction if model not available
            return fallback_predict(image_path)
    
    # Load and preprocess image
    img = Image.open(image_path).convert("L").resize((128, 128))
    arr = np.array(img, dtype=np.float32) / 255.0
    
    # Convert to tensor
    img_tensor = torch.from_numpy(arr).unsqueeze(0).unsqueeze(0)  # [1, 1, 128, 128]
    img_tensor = img_tensor.to(device)
    
    with torch.no_grad():
        # Get features for reliability layer
        features = model.get_features(img_tensor)
        
        # Get prediction
        outputs = model(img_tensor)
        probs = torch.softmax(outputs, dim=1)
        
        # Probability of pneumonia (class 1)
        pneumonia_prob = float(probs[0, 1].cpu())
    
    # Extract features for OOD detection and normalize
    features_np = features[0].cpu().numpy()
    
    # Clip to reasonable range for ReLU-based network features
    features_np = np.clip(features_np, 0, 50)
    
    # Reduce to 50 features for consistency (take mean of groups if needed)
    if len(features_np) > 50:
        # Downsample by taking every nth feature
        features_np = features_np[::len(features_np)//50][:50]
    else:
        features_np = np.pad(features_np, (0, max(0, 50 - len(features_np))))
    
    return pneumonia_prob, features_np

def fallback_predict(image_path):
    """Fallback dummy prediction when trained model unavailable"""
    img = Image.open(image_path).convert("L").resize((128, 128))
    arr = np.array(img) / 255.0
    prob = float(arr.mean())
    features = arr.flatten()[:50]
    return prob, features
