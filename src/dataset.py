import os

import numpy as np
from PIL import Image
from torch.utils.data import Dataset


class SegmentationDataset(Dataset):
    """Image/mask pairs laid out as <root_dir>/{train,valid}/{images,masks}."""

    def __init__(self, root_dir, config, train=True):
        if train:
            split = "train"
            self.transformer = config.train_transformer
        else:
            split = "valid"
            self.transformer = config.test_transformer

        img_dir = os.path.join(root_dir, split, "images")
        mask_dir = os.path.join(root_dir, split, "masks")

        images_list = sorted(os.listdir(img_dir))
        masks_list = sorted(os.listdir(mask_dir))
        self.data = []
        for i in range(len(images_list)):
            img_path = os.path.join(img_dir, images_list[i])
            mask_path = os.path.join(mask_dir, masks_list[i])
            self.data.append([img_path, mask_path])

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        img_path, msk_path = self.data[idx]
        img = np.array(Image.open(img_path).convert("RGB"))
        msk = np.expand_dims(np.array(Image.open(msk_path).convert("L")), axis=2)
        img, msk = self.transformer((img, msk))
        return img, msk


class VoidDefectsDataset(SegmentationDataset):
    pass


class ChipAreasDataset(SegmentationDataset):
    pass
