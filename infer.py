"""Sliding-window inference on a full ultrasound image (void defects or chip areas)."""
import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image

from src.model import build_model

DEFAULT_THRESHOLD = {"void": 0.5, "chip_area": 0.3}


def load_model(model_path, device):
    model = build_model(encoder_weights=None)  # weights come from the checkpoint
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    return model.to(device)


def my_normalize(img, mean=0.5, std=0.5):
    # Replicates myNormalize for "isic17": normalize, then rescale to [0, 255]
    img_normalized = (img - mean) / std
    img_normalized = ((img_normalized - img_normalized.min()) /
                      (img_normalized.max() - img_normalized.min() + 1e-8)) * 255.0
    return img_normalized


def preprocess_patch(patch):
    patch_tensor = T.ToTensor()(np.array(patch))  # [3, H, W], [0, 1]
    return my_normalize(patch_tensor, mean=0.5, std=0.5)


def extract_patches(image, patch_size=256, stride=128):
    if image.mode != 'RGB':
        image = image.convert('RGB')

    width, height = image.size
    patches = []
    coordinates = []
    for y in range(0, height - patch_size + 1, stride):
        for x in range(0, width - patch_size + 1, stride):
            patches.append(image.crop((x, y, x + patch_size, y + patch_size)))
            coordinates.append((x, y))
    return patches, coordinates, width, height


def stitch_predictions(predictions, coordinates, img_width, img_height, patch_size=256):
    # Average overlapping regions
    output = np.zeros((img_height, img_width), dtype=np.float32)
    count = np.zeros((img_height, img_width), dtype=np.float32)
    for pred, (x, y) in zip(predictions, coordinates):
        output[y:y+patch_size, x:x+patch_size] += pred
        count[y:y+patch_size, x:x+patch_size] += 1
    return output / np.maximum(count, 1e-8)


def visualize_patch(patch, pred, output_dir, patch_idx, coordinates, threshold=0.5):
    patch_np = np.array(patch) / 255.0

    # Three-panel: input, binary, probabilities
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    axes[0].imshow(patch_np, interpolation='nearest')
    axes[0].set_title(f"Patch {patch_idx} Input (x={coordinates[0]}, y={coordinates[1]})")
    axes[0].axis('off')
    axes[1].imshow(pred > threshold, cmap='gray', interpolation='nearest')
    axes[1].set_title(f"Patch {patch_idx} Binary (thr={threshold})")
    axes[1].axis('off')
    im = axes[2].imshow(pred, cmap='viridis', vmin=0, vmax=1, interpolation='nearest')
    axes[2].set_title(f"Patch {patch_idx} Raw Probabilities")
    axes[2].axis('off')
    plt.colorbar(im, ax=axes[2], fraction=0.046, pad=0.04)
    plt.tight_layout()
    os.makedirs(output_dir, exist_ok=True)
    plt.savefig(os.path.join(output_dir, f"patch_{patch_idx}.png"), bbox_inches='tight', dpi=100)
    plt.close()

    # Overlay
    plt.figure(figsize=(8, 8))
    plt.imshow(patch_np, cmap="gray")
    plt.imshow(pred, cmap="jet", alpha=0.5)
    plt.title(f"Patch {patch_idx} Overlay (x={coordinates[0]}, y={coordinates[1]})")
    plt.axis("off")
    plt.savefig(os.path.join(output_dir, f"overlay_{patch_idx}.png"), bbox_inches='tight', dpi=100)
    plt.close()


def visualize_result(input_image, pred, output_dir, threshold=0.5):
    input_np = np.array(input_image.convert('RGB')) / 255.0

    # Three-panel: input, binary, probabilities
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    axes[0].imshow(input_np, interpolation='nearest')
    axes[0].set_title("Input Image")
    axes[0].axis('off')
    axes[1].imshow(pred > threshold, cmap='gray', interpolation='nearest')
    axes[1].set_title(f"Binary Prediction (thr={threshold})")
    axes[1].axis('off')
    im = axes[2].imshow(pred, cmap='viridis', vmin=0, vmax=1, interpolation='nearest')
    axes[2].set_title("Raw Probabilities")
    axes[2].axis('off')
    plt.colorbar(im, ax=axes[2], fraction=0.046, pad=0.04)
    plt.tight_layout()
    os.makedirs(output_dir, exist_ok=True)
    plt.savefig(os.path.join(output_dir, "sliding_window_visualization.png"), bbox_inches='tight', dpi=100)
    plt.close()

    # Overlay
    plt.figure(figsize=(8, 8))
    plt.imshow(input_np, cmap="gray")
    plt.imshow(pred, cmap="jet", alpha=0.5)
    plt.title("Final Prediction Overlay")
    plt.axis("off")
    plt.savefig(os.path.join(output_dir, "overlay_final.png"), bbox_inches='tight', dpi=100)
    plt.close()


def sliding_window_inference(image_path, model_path, output_dir, patch_size=256, stride=64,
                             threshold=0.5, save_patches=False):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = load_model(model_path, device)
    vis_dir = os.path.join(output_dir, "visualizations")

    image = Image.open(image_path)
    patches, coordinates, img_width, img_height = extract_patches(image, patch_size, stride)
    print(f"Input image {img_width}x{img_height}: {len(patches)} patches of {patch_size}x{patch_size}, stride {stride}")

    predictions = []
    for i, (patch, coord) in enumerate(zip(patches, coordinates)):
        input_batch = preprocess_patch(patch).unsqueeze(0).to(device)
        with torch.no_grad():
            pred = model(input_batch).squeeze().cpu().numpy()
        if save_patches:
            visualize_patch(patch, pred, os.path.join(vis_dir, "patches"), i, coord, threshold=threshold)
        predictions.append(pred)

    full_prediction = stitch_predictions(predictions, coordinates, img_width, img_height, patch_size)
    visualize_result(image, full_prediction, vis_dir, threshold=threshold)

    final_mask = (full_prediction > threshold).astype(np.uint8) * 255
    os.makedirs(output_dir, exist_ok=True)
    mask_path = os.path.join(output_dir, "mask.png")
    Image.fromarray(final_mask).save(mask_path)
    print(f"Saved mask to {mask_path} and visualizations to {vis_dir}")


def parse_args():
    parser = argparse.ArgumentParser(description="Sliding-window segmentation of a full image.")
    parser.add_argument("--task", required=True, choices=DEFAULT_THRESHOLD.keys())
    parser.add_argument("--image", required=True, help="path to the input image")
    parser.add_argument("--weights", required=True, help="path to a trained .pth checkpoint")
    parser.add_argument("--output-dir", help="default: outputs/<task>")
    parser.add_argument("--patch-size", type=int, default=256, help="must match the training patch size")
    parser.add_argument("--stride", type=int, default=64)
    parser.add_argument("--threshold", type=float, help="default: 0.5 for void, 0.3 for chip_area")
    parser.add_argument("--save-patches", action="store_true", help="also save per-patch visualizations")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    sliding_window_inference(
        args.image,
        args.weights,
        args.output_dir or os.path.join("outputs", args.task),
        patch_size=args.patch_size,
        stride=args.stride,
        threshold=args.threshold if args.threshold is not None else DEFAULT_THRESHOLD[args.task],
        save_patches=args.save_patches,
    )
