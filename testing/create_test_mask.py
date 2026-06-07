#!/usr/bin/env python3
"""
Script to create a simple test mask for inpainting
"""

from PIL import Image, ImageDraw
import numpy as np

def create_test_mask(image_path, mask_path, mask_size=128):
    """Create a simple square mask in the center of the image"""
    
    # Load image to get dimensions
    image = Image.open(image_path)
    width, height = image.size
    
    # Create blank mask
    mask = Image.new('RGB', (width, height), (0, 0, 0))
    draw = ImageDraw.Draw(mask)
    
    # Draw white square in center
    center_x = width // 2
    center_y = height // 2
    half_size = mask_size // 2
    
    # White square for inpainting area
    draw.rectangle(
        [center_x - half_size, center_y - half_size, 
         center_x + half_size, center_y + half_size],
        fill=(255, 255, 255)
    )
    
    # Save mask
    mask.save(mask_path)
    print(f"** Maschera creata: {mask_path}")
    print(f"** Dimensioni: {width}x{height}")
    print(f"** Area maschera: {mask_size}x{mask_size} pixel al centro")
    
    return mask_path

if __name__ == "__main__":
    import sys
    
    if len(sys.argv) != 3:
        print("Uso: python create_test_mask.py <image_path> <mask_path>")
        sys.exit(1)
    
    image_path = sys.argv[1]
    mask_path = sys.argv[2]
    
    create_test_mask(image_path, mask_path)
