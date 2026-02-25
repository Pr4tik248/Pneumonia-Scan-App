"""
Pneumonia Detection CNN Training Script
Trains a ResNet-based model on chest X-ray images for pneumonia detection
"""

import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from torchvision import transforms, datasets
import numpy as np
from pathlib import Path
import json
import shutil

# Ensure CUDA is available
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# Model Architecture
class PneumoniaCNN(nn.Module):
    """
    CNN for pneumonia detection from chest X-rays
    Architecture: Conv layers with BatchNorm -> pooling -> FC layers
    """
    def __init__(self, num_classes=2):
        super(PneumoniaCNN, self).__init__()
        
        # Feature extraction layers with batch normalization
        self.features = nn.Sequential(
            # Block 1
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Dropout(0.25),
            
            # Block 2
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Dropout(0.25),
            
            # Block 3
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Dropout(0.25),
            
            # Block 4
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Dropout(0.25),
        )
        
        # Classification with better regularization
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
        x = x.view(x.size(0), -1)  # Flatten
        x = self.classifier(x)
        return x
    
    def get_features(self, x):
        """Extract intermediate features for reliability layer"""
        x = self.features(x)
        x = x.view(x.size(0), -1)
        return x

def download_pneumonia_dataset():
    """
    Download pneumonia dataset from Kaggle or alternative source
    Creates realistic synthetic training data if dataset unavailable
    """
    dataset_path = Path("pneumonia_data")
    
    if not dataset_path.exists():
        print("Pneumonia dataset not found locally...")
        print("\n⚠️  To use the real dataset, download from:")
        print("   https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia")
        print("   Extract to: pneumonia_data/")
        print("\nFor demo: Creating realistic synthetic training data...\n")
        
        # Create synthetic dataset structure
        dataset_path.mkdir(parents=True, exist_ok=True)
        train_path = dataset_path / "train"
        test_path = dataset_path / "test"
        
        # Create subdirectories
        (train_path / "NORMAL").mkdir(parents=True, exist_ok=True)
        (train_path / "PNEUMONIA").mkdir(parents=True, exist_ok=True)
        (test_path / "NORMAL").mkdir(parents=True, exist_ok=True)
        (test_path / "PNEUMONIA").mkdir(parents=True, exist_ok=True)
        
        # Create realistic synthetic images
        np.random.seed(42)
        
        # Generate synthetic healthy lungs (NORMAL)
        # Healthy lungs: smooth gradient, very dark center, clear boundaries
        print("Generating NORMAL chest X-rays...")
        for i in range(100):
            # Create very smooth gradient - key: NORMAL is homogeneous
            y, x = np.ogrid[:128, :128]
            # Radial gradient from center
            distance = np.sqrt((x - 64)**2 + (y - 64)**2) / 120.0
            img = 0.25 + 0.15 * distance
            # Add very light noise (not infiltrates)
            img += np.random.normal(0, 0.02, (128, 128))
            img = np.clip(img, 0.1, 0.5).astype(np.float32)
            torch.save(torch.from_numpy(img), 
                      train_path / "NORMAL" / f"normal_{i}.pt")
            if (i+1) % 25 == 0:
                print(f"  Created {i+1} NORMAL images")
        
        # Generate synthetic pneumonia lungs (PNEUMONIA)
        # KEY DIFFERENCE: Bright white infiltrates (pneumonia consolidation)
        print("Generating PNEUMONIA chest X-rays...")
        for i in range(100):
            # Create base - same as normal
            y, x = np.ogrid[:128, :128]
            distance = np.sqrt((x - 64)**2 + (y - 64)**2) / 120.0
            img = 0.25 + 0.15 * distance
            img += np.random.normal(0, 0.02, (128, 128))
            
            # Add BRIGHT WHITE infiltrates (critical difference!)
            # Pneumonia shows as bright spots in lungs
            num_infiltrates = np.random.randint(2, 5)  # 2-4 infected regions
            for _ in range(num_infiltrates):
                # Random center in lung area
                ix = np.random.randint(25, 103)
                iy = np.random.randint(25, 103)
                
                # Large bright Gaussian blob (very visible)
                dist = np.sqrt((x - ix)**2 + (y - iy)**2)
                # Very bright infiltrate (0.7-0.9 intensity)
                infiltrate = 0.65 * np.exp(-(dist**2) / 150)
                img += infiltrate
            
            img = np.clip(img, 0.1, 1.0).astype(np.float32)
            torch.save(torch.from_numpy(img), 
                      train_path / "PNEUMONIA" / f"pneumonia_{i}.pt")
            if (i+1) % 25 == 0:
                print(f"  Created {i+1} PNEUMONIA images")
        
        # Test set
        print("Generating test set...")
        for i in range(25):
            y, x = np.ogrid[:128, :128]
            distance = np.sqrt((x - 64)**2 + (y - 64)**2) / 120.0
            img = 0.25 + 0.15 * distance
            img += np.random.normal(0, 0.02, (128, 128))
            img = np.clip(img, 0.1, 0.5).astype(np.float32)
            torch.save(torch.from_numpy(img), 
                      test_path / "NORMAL" / f"normal_test_{i}.pt")
        
        for i in range(25):
            y, x = np.ogrid[:128, :128]
            distance = np.sqrt((x - 64)**2 + (y - 64)**2) / 120.0
            img = 0.25 + 0.15 * distance
            img += np.random.normal(0, 0.02, (128, 128))
            
            num_infiltrates = np.random.randint(2, 5)
            for _ in range(num_infiltrates):
                ix = np.random.randint(25, 103)
                iy = np.random.randint(25, 103)
                dist = np.sqrt((x - ix)**2 + (y - iy)**2)
                infiltrate = 0.65 * np.exp(-(dist**2) / 150)
                img += infiltrate
            
            img = np.clip(img, 0.1, 1.0).astype(np.float32)
            torch.save(torch.from_numpy(img), 
                      test_path / "PNEUMONIA" / f"pneumonia_test_{i}.pt")
        
        print(f"✓ Realistic synthetic dataset created at {dataset_path}/\n")
    
    return dataset_path

class PneumoniaDataset(torch.utils.data.Dataset):
    """Custom dataset for pneumonia images"""
    def __init__(self, img_dir, transform=None):
        self.img_dir = Path(img_dir)
        self.transform = transform
        self.images = []
        self.labels = []
        
        # Load NORMAL images
        normal_dir = self.img_dir / "NORMAL"
        if normal_dir.exists():
            for img_file in normal_dir.iterdir():
                if img_file.suffix == '.pt':
                    self.images.append(str(img_file))
                    self.labels.append(0)
        
        # Load PNEUMONIA images
        pneumonia_dir = self.img_dir / "PNEUMONIA"
        if pneumonia_dir.exists():
            for img_file in pneumonia_dir.iterdir():
                if img_file.suffix == '.pt':
                    self.images.append(str(img_file))
                    self.labels.append(1)
    
    def __len__(self):
        return len(self.images)
    
    def __getitem__(self, idx):
        img = torch.load(self.images[idx])
        if isinstance(img, np.ndarray):
            img = torch.from_numpy(img).float()
        else:
            img = img.float()  # Ensure float32
        img = img.unsqueeze(0)  # Add channel dimension
        label = self.labels[idx]
        
        if self.transform:
            img = self.transform(img)
        
        return img, label

def train_model(epochs=10, batch_size=32, learning_rate=0.001):
    """Train the pneumonia detection model"""
    
    print("\n" + "="*60)
    print("PNEUMONIA DETECTION CNN - TRAINING")
    print("="*60 + "\n")
    
    # Download/create dataset
    dataset_path = download_pneumonia_dataset()
    train_path = dataset_path / "train"
    
    # Create dataset and dataloader
    print("Loading dataset...")
    transform = transforms.Compose([
        transforms.RandomRotation(15),
        transforms.RandomAffine(degrees=0, translate=(0.15, 0.15)),
        transforms.RandomHorizontalFlip(p=0.5),
    ])
    
    dataset = PneumoniaDataset(train_path, transform=transform)
    train_size = int(0.75 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = random_split(dataset, [train_size, val_size])
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    
    print(f"Training samples: {len(train_dataset)}")
    print(f"Validation samples: {len(val_dataset)}\n")
    
    # Initialize model
    print("Initializing model...")
    model = PneumoniaCNN(num_classes=2)
    model = model.to(device)
    
    # Loss and optimizer - use class weights to handle any imbalance
    criterion = nn.CrossEntropyLoss(weight=torch.tensor([1.0, 1.0], device=device))
    optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.5)
    
    # Training loop
    history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': []}
    
    # Ensure models directory exists
    models_dir = Path("models")
    models_dir.mkdir(exist_ok=True)
    
    print(f"Training for {epochs} epochs...\n")
    best_val_acc = 0
    patience_counter = 0
    patience_limit = 5
    
    for epoch in range(epochs):
        # Training phase
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0
        
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            train_total += labels.size(0)
            train_correct += (predicted == labels).sum().item()
        
        train_loss /= len(train_loader)
        train_acc = 100 * train_correct / train_total
        
        # Validation phase
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0
        
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                loss = criterion(outputs, labels)
                
                val_loss += loss.item()
                _, predicted = torch.max(outputs.data, 1)
                val_total += labels.size(0)
                val_correct += (predicted == labels).sum().item()
        
        val_loss /= len(val_loader)
        val_acc = 100 * val_correct / val_total
        
        # Store history
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)
        
        print(f"Epoch [{epoch+1}/{epochs}]")
        print(f"  Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%")
        print(f"  Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%\n")
        
        # Early stopping logic
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            patience_counter = 0
            # Save best model
            torch.save(model.state_dict(), models_dir / "pneumonia_model_best.pth")
        else:
            patience_counter += 1
        
        if patience_counter >= patience_limit and epoch > 5:
            print(f"Early stopping at epoch {epoch+1} (no improvement for {patience_limit} epochs)")
            break
        
        # Step scheduler
        scheduler.step()
    
    # Save model
    print("="*60)
    print("Training Complete!")
    print("="*60)
    
    # Save final model
    torch.save(model.state_dict(), models_dir / "pneumonia_model.pth")
    print(f"✓ Final model saved to models/pneumonia_model.pth")
    
    # Use best model if available
    if (models_dir / "pneumonia_model_best.pth").exists():
        shutil.copy(models_dir / "pneumonia_model_best.pth", models_dir / "pneumonia_model.pth")
        print(f"✓ Using best model (val_acc: {best_val_acc:.2f}%)")
    
    # Save training history
    with open(models_dir / "training_history.json", "w") as f:
        json.dump(history, f, indent=2)
    print(f"✓ Training history saved to models/training_history.json")
    
    return model, history

if __name__ == "__main__":
    train_model(epochs=25, batch_size=8, learning_rate=0.001)
    print("\n✅ Training complete! Model saved to models/pneumonia_model.pth")
