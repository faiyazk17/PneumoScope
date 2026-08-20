import cv2
import numpy as np


def preprocess_image_and_mask(image, mask, size=(256, 256)):
    """
    Resize and normalize an image/mask pair.
    - image: chest x-ray (BGR)
    - mask: segmentation mask (grayscale)
    Returns float32 arrays: image [H,W,3] in [0,1], mask [H,W] in {0,1}
    """
    image = cv2.resize(image, size)
    mask = cv2.resize(mask, size, interpolation=cv2.INTER_NEAREST)

    image = image.astype(np.float32) / 255.0
    mask = (mask > 127).astype(np.float32)
    return image, mask
