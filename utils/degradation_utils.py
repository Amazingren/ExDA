import random

import numpy as np


class Degradation(object):
    """On-the-fly synthetic degradations. Types 0/1/2: additive Gaussian noise with sigma 15/25/50."""

    sigmas = {0: 15, 1: 25, 2: 50}

    def __init__(self, args=None):
        self.args = args

    @staticmethod
    def _add_gaussian_noise(clean_patch, sigma):
        noise = np.random.randn(*clean_patch.shape)
        noisy_patch = np.clip(clean_patch + noise * sigma, 0, 255).astype(np.uint8)
        return noisy_patch, clean_patch

    def single_degrade(self, clean_patch, degrade_type=None):
        if degrade_type is None:
            degrade_type = random.randint(0, 2)
        degraded_patch, _ = self._add_gaussian_noise(clean_patch, sigma=self.sigmas[degrade_type])
        return degraded_patch
