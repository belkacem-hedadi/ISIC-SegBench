import os
import torch
import numpy as np
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
from PIL import Image
import argparse
from tqdm import tqdm

from isic_dataset_isic2016 import ISIC2016Dataset
from isic_dataset_isic2017 import ISIC2017Dataset
from isic_dataset_isic2018 import ISIC2018Dataset
from models.AC_MambaSeg import AC_MambaSeg

DATASETS = {
    "isic2016": ISIC2016Dataset,
    "isic2017": ISIC2017Dataset,
    "isic2018": ISIC2018Dataset,
}

def load_model(checkpoint_path, device):
    """Load trained model from checkpoint"""
    model = AC_MambaSeg()
    
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    # If checkpoint was saved as Lightning module, extract the model state dict
    if 'state_dict' in checkpoint:
        # Remove 'model.' prefix if present
        state_dict = {}
        for k, v in checkpoint['state_dict'].items():
            if k.startswith('model.'):
                state_dict[k[6:]] = v
            else:
                state_dict[k] = v
        model.load_state_dict(state_dict)
    else:
        model.load_state_dict(checkpoint)
    
    model.to(device)
    model.eval()
    
    return model

def save_predictions(image, mask, prediction, save_dir, idx, threshold=0.5):
    """Save input image, ground truth mask, and prediction"""
    os.makedirs(save_dir, exist_ok=True)
    
    image_np = image.squeeze().permute(1, 2, 0).cpu().numpy()
    mask_np = mask.squeeze().cpu().numpy()
    pred_np = prediction.squeeze().cpu().numpy()
    
    pred_binary = (pred_np > threshold).astype(np.uint8)
    
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    axes[0].imshow(image_np)
    axes[0].set_title('Input Image')
    axes[0].axis('off')
    
    axes[1].imshow(mask_np, cmap='gray')
    axes[1].set_title('Ground Truth')
    axes[1].axis('off')
    
    axes[2].imshow(pred_binary, cmap='gray')
    axes[2].set_title('Prediction')
    axes[2].axis('off')
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, f'pred_{idx:04d}.png'), dpi=150, bbox_inches='tight')
    plt.close()
    
    # Also save prediction mask separately
    pred_img = Image.fromarray((pred_binary * 255).astype(np.uint8))
    pred_img.save(os.path.join(save_dir, f'pred_mask_{idx:04d}.png'))

def predict_on_test(model, test_loader, device, save_dir):
    """Run inference on test set"""
    model.eval()
    predictions = []
    
    with torch.no_grad():
        for idx, (images, masks) in enumerate(tqdm(test_loader, desc='Predicting')):
            images = images.to(device)
            
            outputs = model(images)
            
            # Apply sigmoid if not already applied in model
            if outputs.max() > 1 or outputs.min() < 0:
                outputs = torch.sigmoid(outputs)
            
            save_predictions(images[0], masks[0], outputs[0], save_dir, idx)
            
            predictions.append({
                'image': images.cpu(),
                'mask': masks.cpu(),
                'prediction': outputs.cpu()
            })
    
    return predictions

def calculate_metrics(model, test_loader, device):
    """Calculate metrics on test set"""
    from metrics import dice_score, iou_score, dice_tversky_loss
    
    model.eval()
    total_dice = 0
    total_iou = 0
    total_loss = 0
    
    with torch.no_grad():
        for images, masks in tqdm(test_loader, desc='Evaluating'):
            images = images.to(device)
            masks = masks.to(device)
            
            outputs = model(images)
            
            loss = dice_tversky_loss(outputs, masks)
            dice = dice_score(outputs, masks)
            iou = iou_score(outputs, masks)
            
            total_loss += loss.item()
            total_dice += dice.item()
            total_iou += iou.item()
    
    num_samples = len(test_loader)
    avg_loss = total_loss / num_samples
    avg_dice = total_dice / num_samples
    avg_iou = total_iou / num_samples
    
    print(f"\nTest Results:")
    print(f"Average Loss: {avg_loss:.4f}")
    print(f"Average Dice Score: {avg_dice:.4f}")
    print(f"Average IoU: {avg_iou:.4f}")
    
    return avg_loss, avg_dice, avg_iou

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', type=str, required=True, choices=sorted(DATASETS.keys()),
                       help='Which ISIC dataset to evaluate on')
    parser.add_argument('--data_path', type=str, default=None,
                       help='Path to dataset root (default: ./<dataset>, e.g. ./isic2016)')
    parser.add_argument('--checkpoint_path', type=str, required=True,
                       help='Path to trained model checkpoint')
    parser.add_argument('--save_dir', type=str, default=None,
                       help='Directory to save predictions (default: ./predictions_<dataset>)')
    parser.add_argument('--batch_size', type=int, default=1,
                       help='Batch size for inference')
    parser.add_argument('--num_workers', type=int, default=8,
                       help='Number of workers for data loading')
    parser.add_argument('--eval_only', action='store_true',
                       help='Only evaluate metrics without saving predictions')
    
    args = parser.parse_args()
    if args.data_path is None:
        args.data_path = f'./{args.dataset}'
    if args.save_dir is None:
        args.save_dir = f'./predictions_{args.dataset}'
    dataset_cls = DATASETS[args.dataset]
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    print("Loading model...")
    model = load_model(args.checkpoint_path, device)
    
    print("Creating test dataset...")
    test_dataset = dataset_cls(root_dir=args.data_path, split='test', transform=False)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, 
                           shuffle=False, num_workers=args.num_workers)
    
    print(f"Number of test samples: {len(test_dataset)}")
    
    if args.eval_only:
        calculate_metrics(model, test_loader, device)
    else:
        print(f"Saving predictions to: {args.save_dir}")
        predictions = predict_on_test(model, test_loader, device, args.save_dir)
        
        calculate_metrics(model, test_loader, device)

if __name__ == "__main__":
    main()
