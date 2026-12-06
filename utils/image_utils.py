import random

import numpy as np
from PIL import Image


def crop_img(image, base=64):
    """Center-crop an HxWxC image so that H and W are multiples of `base`."""
    h, w = image.shape[0], image.shape[1]
    crop_h, crop_w = h % base, w % base
    return image[crop_h // 2:h - crop_h + crop_h // 2, crop_w // 2:w - crop_w + crop_w // 2, :]


def data_augmentation(image, mode):
    """Apply one of the 8 dihedral transforms (mode 0 = identity)."""
    if mode == 0:
        out = np.asarray(image)
    elif mode == 1:  # flip up and down
        out = np.flipud(image)
    elif mode == 2:  # rotate 90
        out = np.rot90(image)
    elif mode == 3:  # rotate 90 + flip
        out = np.flipud(np.rot90(image))
    elif mode == 4:  # rotate 180
        out = np.rot90(image, k=2)
    elif mode == 5:  # rotate 180 + flip
        out = np.flipud(np.rot90(image, k=2))
    elif mode == 6:  # rotate 270
        out = np.rot90(image, k=3)
    elif mode == 7:  # rotate 270 + flip
        out = np.flipud(np.rot90(image, k=3))
    else:
        raise ValueError('Invalid choice of image transformation')
    return out


def random_augmentation(*args):
    """Apply the same random (non-identity) dihedral transform to all inputs."""
    flag_aug = random.randint(1, 7)
    return [data_augmentation(data, flag_aug).copy() for data in args]


def save_image_tensor(image_tensor, path):
    """Save the first image of a [B, C, H, W] tensor in [0, 1] as an 8-bit image."""
    img = image_tensor.detach().cpu().numpy()[0]
    img = np.clip(img * 255, 0, 255).astype(np.uint8).transpose(1, 2, 0)
    Image.fromarray(img).save(path)
