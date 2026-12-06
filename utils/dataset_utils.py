import glob
import os
import random

import numpy as np
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms import Compose, RandomCrop, ToPILImage, ToTensor

from utils.degradation_utils import Degradation
from utils.image_utils import crop_img, random_augmentation

IMG_EXTENSIONS = ('*.png', '*.jpg', '*.jpeg', '*.PNG', '*.JPG', '*.JPEG')


def _random_crop_pair(img_1, img_2, patch_size):
    """Crop the same random patch from two aligned HxWxC images."""
    H, W = img_1.shape[:2]
    patch_size = min(patch_size, H, W)
    ind_H = random.randint(0, H - patch_size)
    ind_W = random.randint(0, W - patch_size)
    return (img_1[ind_H:ind_H + patch_size, ind_W:ind_W + patch_size],
            img_2[ind_H:ind_H + patch_size, ind_W:ind_W + patch_size])


# ---------------------------------------------------------------------------
# 3-/5-degradation all-in-one setting
# ---------------------------------------------------------------------------
class AllInOneTrainDataset(Dataset):
    """Training set for the 3-degradation (noise/rain/haze) and 5-degradation
    (+ GoPro blur, LOL low-light) settings.

    Gaussian noise (sigma 15/25/50) is synthesized on the fly from clean images;
    the other tasks use paired data. Each task is repeated to balance sampling.
    """

    de_dict = {'denoise_15': 0, 'denoise_25': 1, 'denoise_50': 2, 'derain': 3, 'dehaze': 4, 'deblur': 5,
               'enhance': 6}

    def __init__(self, args):
        super().__init__()
        self.args = args
        self.de_type = list(args.de_type)
        self.D = Degradation(args)

        self._init_ids()
        self._merge_ids()

        self.crop_transform = Compose([ToPILImage(), RandomCrop(args.patch_size)])
        self.toTensor = ToTensor()

    def _init_ids(self):
        if any(t in self.de_type for t in ('denoise_15', 'denoise_25', 'denoise_50')):
            self._init_clean_ids()
        if 'derain' in self.de_type:
            self._init_rs_ids()
        if 'dehaze' in self.de_type:
            self._init_hazy_ids()
        if 'deblur' in self.de_type:
            self._init_deblur_ids()
        if 'enhance' in self.de_type:
            self._init_enhance_ids()

        random.shuffle(self.de_type)

    def _init_clean_ids(self):
        ref_file = os.path.join(self.args.data_file_dir, "noisy/denoise.txt")
        temp_ids = [id_.strip() for id_ in open(ref_file)]
        name_list = os.listdir(self.args.denoise_dir)
        clean_ids = [os.path.join(self.args.denoise_dir, id_) for id_ in name_list if id_.strip() in temp_ids]

        for de_type, sigma in (('denoise_15', 0), ('denoise_25', 1), ('denoise_50', 2)):
            if de_type in self.de_type:
                ids = [{"clean_id": x, "de_type": sigma} for x in clean_ids] * 3
                random.shuffle(ids)
                setattr(self, f"s{de_type.split('_')[1]}_ids", ids)

        print(f"Total Denoise Ids : {len(clean_ids)}")

    def _init_hazy_ids(self):
        hazy = os.path.join(self.args.data_file_dir, "hazy/hazy_outside.txt")
        temp_ids = [os.path.join(self.args.dehaze_dir, id_.strip()) for id_ in open(hazy)]
        self.hazy_ids = [{"clean_id": x, "de_type": 4} for x in temp_ids]
        print(f"Total Hazy Ids : {len(self.hazy_ids)}")

    def _init_rs_ids(self):
        rs = os.path.join(self.args.data_file_dir, "rainy/rainTrain.txt")
        temp_ids = [os.path.join(self.args.derain_dir, id_.strip()) for id_ in open(rs)]
        self.rs_ids = [{"clean_id": x, "de_type": 3} for x in temp_ids] * 120
        print(f"Total Rainy Ids : {len(self.rs_ids)}")

    def _init_deblur_ids(self):
        image_list = os.listdir(os.path.join(self.args.gopro_dir, 'blur/'))
        self.deblur_ids = [{"clean_id": x, "de_type": 5} for x in image_list] * 5
        print(f"Total Blur Ids : {len(self.deblur_ids)}")

    def _init_enhance_ids(self):
        image_list = os.listdir(os.path.join(self.args.enhance_dir, 'low/'))
        self.enhance_ids = [{"clean_id": x, "de_type": 6} for x in image_list] * 20
        print(f"Total Enhance Ids : {len(self.enhance_ids)}")

    def _merge_ids(self):
        self.sample_ids = []
        if "denoise_15" in self.de_type:
            self.sample_ids += self.s15_ids
            self.sample_ids += self.s25_ids
            self.sample_ids += self.s50_ids
        if "derain" in self.de_type:
            self.sample_ids += self.rs_ids
        if "dehaze" in self.de_type:
            self.sample_ids += self.hazy_ids
        if "deblur" in self.de_type:
            self.sample_ids += self.deblur_ids
        if "enhance" in self.de_type:
            self.sample_ids += self.enhance_ids
        print(f"Total training samples : {len(self.sample_ids)}")

    @staticmethod
    def _get_gt_name(rainy_name):
        return rainy_name.split("rainy")[0] + 'gt/norain-' + rainy_name.split('rain-')[-1]

    @staticmethod
    def _get_nonhazy_name(hazy_name):
        dir_name = hazy_name.split("synthetic")[0] + 'original/'
        name = hazy_name.split('/')[-1].split('_')[0]
        suffix = '.' + hazy_name.split('.')[-1]
        return dir_name + name + suffix

    @staticmethod
    def _load(path):
        return crop_img(np.array(Image.open(path).convert('RGB')), base=16)

    def __getitem__(self, idx):
        sample = self.sample_ids[idx]
        de_id = sample["de_type"]

        if de_id < 3:
            # Gaussian denoising: crop a clean patch and add noise on the fly
            clean_id = sample["clean_id"]
            clean_patch = np.array(self.crop_transform(self._load(clean_id)))
            clean_name = clean_id.split("/")[-1].split('.')[0]
            clean_patch = random_augmentation(clean_patch)[0]
            degrad_patch = self.D.single_degrade(clean_patch, de_id)
        else:
            if de_id == 3:    # deraining (Rain100L training set)
                degrad_img = self._load(sample["clean_id"])
                clean_name = self._get_gt_name(sample["clean_id"])
                clean_img = self._load(clean_name)
            elif de_id == 4:  # dehazing (RESIDE / SOTS outdoor training set)
                degrad_img = self._load(sample["clean_id"])
                clean_name = self._get_nonhazy_name(sample["clean_id"])
                clean_img = self._load(clean_name)
            elif de_id == 5:  # deblurring (GoPro)
                degrad_img = self._load(os.path.join(self.args.gopro_dir, 'blur/', sample["clean_id"]))
                clean_img = self._load(os.path.join(self.args.gopro_dir, 'sharp/', sample["clean_id"]))
                clean_name = sample["clean_id"].replace("blur", "sharp")
            elif de_id == 6:  # low-light enhancement (LOL)
                degrad_img = self._load(os.path.join(self.args.enhance_dir, 'low/', sample["clean_id"]))
                clean_img = self._load(os.path.join(self.args.enhance_dir, 'gt/', sample["clean_id"]))
                clean_name = sample["clean_id"].replace("low", "gt")

            degrad_patch, clean_patch = random_augmentation(
                *_random_crop_pair(degrad_img, clean_img, self.args.patch_size))

        return [clean_name, de_id], self.toTensor(degrad_patch), self.toTensor(clean_patch)

    def __len__(self):
        return len(self.sample_ids)


class DenoiseTestDataset(Dataset):
    """Clean test images (e.g. BSD68) with Gaussian noise of a given sigma added on the fly."""

    def __init__(self, root):
        super().__init__()
        self.clean_ids = [os.path.join(root, id_) for id_ in os.listdir(root)]
        self.sigma = 15
        self.toTensor = ToTensor()

    def set_sigma(self, sigma):
        self.sigma = sigma

    def __getitem__(self, idx):
        clean_img = crop_img(np.array(Image.open(self.clean_ids[idx]).convert('RGB')), base=16)
        clean_name = self.clean_ids[idx].split("/")[-1].split('.')[0]

        noise = np.random.randn(*clean_img.shape)
        noisy_img = np.clip(clean_img + noise * self.sigma, 0, 255).astype(np.uint8)

        return [clean_name], self.toTensor(noisy_img), self.toTensor(clean_img)

    def __len__(self):
        return len(self.clean_ids)


class PairedTestDataset(Dataset):
    """Paired test set laid out as `<root>/input/*` and `<root>/target/*`.

    `task` selects how target file names are derived from input names
    (Rain100L, SOTS, GoPro and LOL use different naming conventions).
    """

    tasks = ('derain', 'dehaze', 'deblur', 'enhance')

    def __init__(self, root, task):
        super().__init__()
        assert task in self.tasks, f"Unknown task: {task}"
        self.task = task
        input_dir = os.path.join(root, 'input')
        self.ids = [os.path.join(input_dir, id_) for id_ in os.listdir(input_dir)]
        self.toTensor = ToTensor()

    def _get_gt_path(self, degraded_name):
        if self.task == 'derain':
            dir_name = degraded_name.split("input")[0] + 'target/'
            return dir_name + 'no' + degraded_name.split('/')[-1].split('_')[0]
        if self.task == 'dehaze':
            dir_name = degraded_name.split("input")[0] + 'target/'
            return dir_name + degraded_name.split('/')[-1].split('_')[0] + '.png'
        return degraded_name.replace("input", "target")

    def __getitem__(self, idx):
        degraded_path = self.ids[idx]
        clean_path = self._get_gt_path(degraded_path)

        degraded_img = crop_img(np.array(Image.open(degraded_path).convert('RGB')), base=16)
        clean_img = crop_img(np.array(Image.open(clean_path).convert('RGB')), base=16)
        degraded_name = degraded_path.split('/')[-1][:-4]

        return [degraded_name], self.toTensor(degraded_img), self.toTensor(clean_img)

    def __len__(self):
        return len(self.ids)


# ---------------------------------------------------------------------------
# CDD11: composited degradations (low-light, haze, rain, snow and combinations)
# ---------------------------------------------------------------------------
class CDD11Dataset(Dataset):
    """CDD11 laid out as `<root>/<split>/clear/*.png` and `<root>/<split>/<degradation>/*.png`.

    `subset` is 'all', 'single', 'double', 'triple' or one folder name such as 'low_haze_rain'.
    """

    SUBSETS = ('low', 'haze', 'rain', 'snow', 'low_haze', 'low_rain', 'low_snow', 'haze_rain', 'haze_snow',
               'low_haze_rain', 'low_haze_snow')

    def __init__(self, root, split="train", subset="all", patch_size=128):
        super().__init__()
        self.root = root
        self.split = split
        self.subset = subset
        self.patch_size = patch_size
        self.toTensor = ToTensor()
        self._init()

    def _init(self):
        self.clean = sorted(glob.glob(os.path.join(self.root, self.split, "clear", "*.png")))
        if len(self.clean) == 0:
            raise ValueError(f"No clean images found in {os.path.join(self.root, self.split, 'clear')}")

        self.degraded_dict = {}
        for folder in self._filter_degradation_folders():
            folder_name = os.path.basename(folder.strip('/'))
            degraded_images = sorted(glob.glob(os.path.join(folder, "*.png")))
            if len(degraded_images) == 0:
                raise ValueError(f"No images found in {folder}")
            if self.split == "train":
                degraded_images *= 6  # scale epoch length
            self.degraded_dict[folder_name] = degraded_images

    def _filter_degradation_folders(self):
        folders = sorted(glob.glob(os.path.join(self.root, self.split, "*/")))
        selected = []
        for folder in folders:
            name = os.path.basename(folder.strip('/'))
            if name == "clear":
                continue
            n = name.count('_') + 1
            if (self.subset == "all"
                    or (self.subset == "single" and n == 1)
                    or (self.subset == "double" and n == 2)
                    or (self.subset == "triple" and n == 3)
                    or name == self.subset):
                selected.append(folder)
        print(f"CDD11 [{self.split}/{self.subset}]: {[os.path.basename(f.strip('/')) for f in selected]}")
        return selected

    def __getitem__(self, index):
        if self.split == "train":
            degradation_type = random.choice(list(self.degraded_dict.keys()))
            degraded_image_path = random.choice(self.degraded_dict[degradation_type])
        else:
            degradation_type = self.subset
            degraded_image_path = self.degraded_dict[degradation_type][index]

        image_name = os.path.basename(degraded_image_path)
        clean_image_path = os.path.join(os.path.dirname(self.clean[0]), image_name)

        lr = np.array(Image.open(degraded_image_path).convert('RGB'))
        hr = np.array(Image.open(clean_image_path).convert('RGB'))
        if self.split == "train":
            lr, hr = random_augmentation(*_random_crop_pair(lr, hr, self.patch_size))

        return [clean_image_path, degradation_type], self.toTensor(lr), self.toTensor(hr)

    def __len__(self):
        return sum(len(images) for images in self.degraded_dict.values())


# ---------------------------------------------------------------------------
# WeatherBench: real-world haze / rain / snow
# ---------------------------------------------------------------------------
WEATHER_TYPES = ('rain', 'snow', 'haze')


def _list_images(directory):
    files = []
    for ext in IMG_EXTENSIONS:
        files.extend(glob.glob(os.path.join(directory, ext)))
    return sorted(files)


class WeatherBenchTrainDataset(Dataset):
    """WeatherBench laid out as `<root>/<weather>/train/{input,target}/*`."""

    def __init__(self, root, patch_size=128):
        super().__init__()
        self.patch_size = patch_size
        self.toTensor = ToTensor()

        self.degraded_dict = {}
        for weather in WEATHER_TYPES:
            image_files = _list_images(os.path.join(root, weather, 'train', 'input'))
            if len(image_files) == 0:
                print(f"Warning: no training images found for '{weather}', skipping")
                continue
            self.degraded_dict[weather] = image_files * 3  # scale epoch length
            print(f"Loaded {len(image_files)} {weather} training images")
        if not self.degraded_dict:
            raise ValueError(f"No WeatherBench training data found in {root}")

    def __getitem__(self, index):
        degradation_type = random.choice(list(self.degraded_dict.keys()))
        degraded_path = random.choice(self.degraded_dict[degradation_type])
        target_path = degraded_path.replace('/input/', '/target/')

        degraded_img = np.array(Image.open(degraded_path).convert('RGB'))
        target_img = np.array(Image.open(target_path).convert('RGB'))
        degraded_img, target_img = random_augmentation(*_random_crop_pair(degraded_img, target_img, self.patch_size))

        return [os.path.basename(degraded_path), degradation_type], self.toTensor(degraded_img), \
            self.toTensor(target_img)

    def __len__(self):
        return sum(len(images) for images in self.degraded_dict.values())


class WeatherBenchTestDataset(Dataset):
    """WeatherBench test split `<root>/<weather>/test/{input,target}/*` for one weather type."""

    def __init__(self, root, weather):
        super().__init__()
        self.toTensor = ToTensor()
        self.items = []
        for img_path in _list_images(os.path.join(root, weather, 'test', 'input')):
            target_path = img_path.replace('/input/', '/target/')
            if os.path.exists(target_path):
                self.items.append((img_path, target_path))

    def __getitem__(self, index):
        input_path, target_path = self.items[index]
        degraded_img = crop_img(np.array(Image.open(input_path).convert('RGB')), base=16)
        target_img = crop_img(np.array(Image.open(target_path).convert('RGB')), base=16)
        return [os.path.basename(input_path)], self.toTensor(degraded_img), self.toTensor(target_img)

    def __len__(self):
        return len(self.items)
