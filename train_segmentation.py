import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
import matplotlib.pyplot as plt
from torchvision.models.segmentation import deeplabv3_mobilenet_v3_large
from torchvision import transforms
from huggingface_hub import snapshot_download
from PIL import Image
import random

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
class LocalSegmentationDataset(Dataset):
    """Loads images and masks directly from the downloaded folder structure."""
    def __init__(self, image_paths, mask_paths):
        self.image_paths = image_paths
        self.mask_paths = mask_paths
        
        self.image_transform = transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
        self.mask_transform = transforms.Compose([
            transforms.Resize((256, 256), interpolation=transforms.InterpolationMode.NEAREST),
            transforms.PILToTensor()
        ])

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        image = Image.open(self.image_paths[idx]).convert("RGB")
        mask = Image.open(self.mask_paths[idx]).convert("L") 

        image_tensor = self.image_transform(image)
        mask_tensor = self.mask_transform(mask).squeeze(0)
        mask_tensor = (mask_tensor > 0).long()

        return image_tensor, mask_tensor

def get_paired_paths(base_path, split="train"):
    """Finds and pairs satellite images with their corresponding masks."""
    image_dir = os.path.join(base_path, split, "images", "all")
    label_dir = os.path.join(base_path, split, "labels", "all")
    
    if not os.path.exists(image_dir):
        image_dir = os.path.join(base_path, split, "images")
        label_dir = os.path.join(base_path, split, "labels")
    
    image_paths = []
    mask_paths = []
    
    for root, _, files in os.walk(image_dir):
        for img_file in sorted(files):
            if not img_file.endswith(".png"): 
                continue
                
            img_path = os.path.join(root, img_file)
            relative_dir = os.path.relpath(root, image_dir)
            target_label_dir = os.path.join(label_dir, relative_dir)
            
            mask_file_exact = img_file
            mask_file_suffix = img_file.replace(".png", "_label.png")
            
            if os.path.exists(os.path.join(target_label_dir, mask_file_exact)):
                mask_paths.append(os.path.join(target_label_dir, mask_file_exact))
                image_paths.append(img_path)
            elif os.path.exists(os.path.join(target_label_dir, mask_file_suffix)):
                mask_paths.append(os.path.join(target_label_dir, mask_file_suffix))
                image_paths.append(img_path)
                
    return image_paths, mask_paths

def visualize_prediction(model, image_tensor, ground_truth_mask, device, filename="visual_result.png"):
    model.eval()
    with torch.no_grad():
        output = model(image_tensor.unsqueeze(0).to(device))['out'][0]
        prediction = output.argmax(0).byte().cpu().numpy()
    
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    img_display = image_tensor.permute(1, 2, 0).numpy()
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    img_display = std * img_display + mean
    img_display = np.clip(img_display, 0, 1)
    
    axes[0].imshow(img_display)
    axes[0].set_title("Original Aerial Image")
    axes[1].imshow(ground_truth_mask.numpy(), cmap='gray')
    axes[1].set_title("Ground Truth Mask")
    axes[2].imshow(prediction, cmap='gray')
    axes[2].set_title("Predicted Mask")
    
    plt.savefig(filename)
    plt.close()
    print(f"Saved visualization to {filename}")

def train_model():
    print("Downloading raw dataset files from Hugging Face...")
    dataset_path = snapshot_download(
        repo_id="raphaelattias/overfitteam-geneva-satellite-images", 
        repo_type="dataset"
    )
    
    print("Pairing images and masks...")
    train_images, train_masks = get_paired_paths(dataset_path, split="train")
    val_images, val_masks = get_paired_paths(dataset_path, split="val") 

    train_set = LocalSegmentationDataset(train_images, train_masks)
    val_set = LocalSegmentationDataset(val_images, val_masks)

    print(f"Dataset mapped: Found {len(train_set)} training samples and {len(val_set)} validation samples.")

    train_loader = DataLoader(train_set, batch_size=8, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=8, shuffle=False)

    print("Loading Pretrained DeepLabV3 Model...")
    model = deeplabv3_mobilenet_v3_large(weights='DEFAULT')
    model.classifier[4] = nn.Conv2d(256, 2, kernel_size=(1, 1), stride=(1, 1))
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-4)

    print(f"Starting Training on {device}...")
    epochs = 5 # Bumped to 5 for slightly better final test results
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

    # --- NEW: Test Set Evaluation & Visualization ---
    print("\n--- Starting Test Set Evaluation ---")
    test_images, test_masks = get_paired_paths(dataset_path, split="test")
    test_set = LocalSegmentationDataset(test_images, test_masks)
    test_loader = DataLoader(test_set, batch_size=8, shuffle=False)

    model.eval()
    test_iou, test_dice = [], []
    with torch.no_grad():
        for images, masks in test_loader:
            images, masks = images.to(device), masks.to(device)
            outputs = model(images)['out']
            iou, dice = calculate_iou_dice(outputs, masks)
            test_iou.append(iou)
            test_dice.append(dice)

    print(f"FINAL TEST SCORES -> IoU: {np.nanmean(test_iou):.4f} | Dice: {np.nanmean(test_dice):.4f}")

    print("\nGenerating visual predictions from the test set...")
    # Grab 3 random images to visualize
    indices = random.sample(range(len(test_set)), min(3, len(test_set)))
    for i, idx in enumerate(indices):
        img_tensor, mask_tensor = test_set[idx]
        visualize_prediction(model, img_tensor, mask_tensor, device, filename=f"test_prediction_{i+1}.png")

if __name__ == "__main__":
    train_model()