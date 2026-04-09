import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
from torchvision.models.segmentation import deeplabv3_mobilenet_v3_large
from sklearn.model_selection import train_test_split

# ----------------- Metrics -----------------
def calculate_iou_dice(pred, target, num_classes=2):
    """Calculates Intersection over Union (IoU) and Dice Score."""
    pred = pred.argmax(1) # Get class indices
    iou_list, dice_list = [], []
    
    for cls in range(1, num_classes): # Skip background (class 0)
        pred_inds = pred == cls
        target_inds = target == cls
        intersection = (pred_inds[target_inds]).long().sum().item()
        union = pred_inds.long().sum().item() + target_inds.long().sum().item() - intersection
        
        if union == 0:
            iou_list.append(float('nan'))
            dice_list.append(float('nan'))
        else:
            iou_list.append(intersection / union)
            dice_list.append((2.0 * intersection) / (pred_inds.long().sum().item() + target_inds.long().sum().item()))
            
    return np.nanmean(iou_list), np.nanmean(dice_list)

# ------------- Dataset Preparation -------------
class AerialDataset(Dataset):
    """Dummy dataset replacing Week 7 pixel mask code to simulate aerial footage."""
    def __init__(self, num_samples=100):
        self.num_samples = num_samples

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        # Simulate a 256x256 normalized aerial RGB image
        image = torch.rand(3, 256, 256)
        # Simulate a 256x256 binary mask (0=background, 1=house)
        mask = torch.randint(0, 2, (256, 256), dtype=torch.long)
        return image, mask

def train_model():
    print("Preparing Dataset...")
    # Using dummy data for demonstration; replace with actual image/mask loading paths
    full_dataset = AerialDataset(num_samples=200)
    
    # Train/Val/Test Split
    train_size = int(0.7 * len(full_dataset))
    val_size = int(0.15 * len(full_dataset))
    test_size = len(full_dataset) - train_size - val_size
    train_set, val_set, test_set = torch.utils.data.random_split(full_dataset, [train_size, val_size, test_size])

    train_loader = DataLoader(train_set, batch_size=8, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=8, shuffle=False)

    print("Loading Pretrained DeepLabV3 Model...")
    # Transfer learning: load pretrained DeepLabV3 and change classifier head to 2 classes
    model = deeplabv3_mobilenet_v3_large(pretrained=True)
    model.classifier[4] = nn.Conv2d(256, 2, kernel_size=(1, 1), stride=(1, 1))
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-4)

    print("Starting Training...")
    epochs = 3
    for epoch in range(epochs):
        model.train()
        train_loss = 0
        for images, masks in train_loader:
            images, masks = images.to(device), masks.to(device)
            optimizer.zero_grad()
            outputs = model(images)['out']
            loss = criterion(outputs, masks)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()

        # Validation phase
        model.eval()
        val_iou, val_dice = [], []
        with torch.no_grad():
            for images, masks in val_loader:
                images, masks = images.to(device), masks.to(device)
                outputs = model(images)['out']
                iou, dice = calculate_iou_dice(outputs, masks)
                val_iou.append(iou)
                val_dice.append(dice)

        print(f"Epoch {epoch+1}/{epochs} | Loss: {train_loss/len(train_loader):.4f} | "
              f"Val IoU: {np.nanmean(val_iou):.4f} | Val Dice: {np.nanmean(val_dice):.4f}")

    print("Saving Model...")
    torch.save(model.state_dict(), "segmentation_model.pth")
    print("Training Complete.")

if __name__ == "__main__":
    train_model()