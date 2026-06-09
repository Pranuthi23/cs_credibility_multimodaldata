import os.path
import random

import torchvision.transforms as transforms
from PIL import Image,ImageFilter
from PIL import ImageFile
from torchvision.datasets.folder import make_dataset
import sys
from torch.utils.data import DataLoader
ImageFile.LOAD_TRUNCATED_IMAGES = True
import torch
import numpy as np
from collections import Counter
from torchvision.transforms import functional as F
import copy
import skimage as sk
from skimage import filters as sk_filters
from collections import Counter



class AlignedConcNoisyDataset:

    def __init__(self, FINE_SIZE,LOAD_SIZE,  data_dir=None, transforms=None, labeled=True, split="train",
                 noise_severity=None):
        self.transform = transforms
        self.data_dir = data_dir
        self.labeled = labeled
        self.LOAD_SIZE =LOAD_SIZE
        self.FINE_SIZE = FINE_SIZE
        self.split=split
        self.noise_severity = noise_severity
        self.classes, self.class_to_idx = find_classes(self.data_dir)
        self.int_to_class = dict(zip(range(len(self.classes)), self.classes))
        self.imgs = make_dataset(self.data_dir, self.class_to_idx, 'png')
        self.img_corr_cls = [0, 5, 7]
        self.depth_corr_cls = [2, 6, 9]

        self.swap = self.noise_severity
        
        print(f"Replacing {self.swap} of the {split} rgb samples belonging to {self.img_corr_cls} with that of {self.depth_corr_cls} respectively")
        print(f"Reaplcing {self.swap} of the {split} depth samples belonging to {self.depth_corr_cls} with that of {self.img_corr_cls} respectively")
        


    def __len__(self):
        return len(self.imgs)
    
    def __getitem__(self, index):
        if self.labeled:
            img_path, label = self.imgs[index]
        else:
            img_path = self.imgs[index]

        img_name = os.path.basename(img_path)
        AB_conc = Image.open(img_path).convert('RGB')

        # split RGB and Depth as A and B
        w, h = AB_conc.size
        w2 = int(w / 2)
        if w2 > self.FINE_SIZE:
            A = AB_conc.crop((0, 0, w2, h)).resize((self.LOAD_SIZE, self.LOAD_SIZE), Image.BICUBIC)
            B = AB_conc.crop((w2, 0, w, h)).resize((self.LOAD_SIZE, self.LOAD_SIZE), Image.BICUBIC)
        else:
            A = AB_conc.crop((0, 0, w2, h))
            B = AB_conc.crop((w2, 0, w, h))

        corr_modalities = [False, False]
        rgb_noise_mask = np.zeros((224, 224, 3), dtype=np.float32)
        depth_noise_mask = np.zeros((224, 224, 3), dtype=np.float32)
        sample_corr = ['none', 'none']
        if self.noise_severity:
            sample_corr = ['none', 'none']
            ar = np.array(np.array(self.imgs)[:, 1], dtype=np.int16)
            if label in self.img_corr_cls:
                corrupt_img = np.random.rand()
                if corrupt_img < self.swap:
                    tmp = np.array(A).copy()
                    corruption = np.random.choice(np.where(ar == self.depth_corr_cls[self.img_corr_cls.index(label)])[0])
                    donor, _ = self.imgs[corruption]
                    donor_img = Image.open(donor).convert('RGB')
                    w, h = donor_img.size
                    w2 = int(w / 2)
                    if w2 > self.FINE_SIZE:
                        A = donor_img.crop((0, 0, w2, h)).resize((self.LOAD_SIZE, self.LOAD_SIZE), Image.BICUBIC)
                    else:
                        A = donor_img.crop((0, 0, w2, h))
                    rgb_noise_mask = np.array(A) - tmp
                    depth_noise_mask = np.zeros((224, 224, 3), dtype=np.float32)
                    corr_modalities[0] = True
                    sample_corr[0] = 'replace'

            if label in self.depth_corr_cls:
                corrupt_depth = np.random.rand()
                if corrupt_depth < self.swap:
                    tmp = np.array(B).copy()
                    corruption = np.random.choice(np.where(ar == self.img_corr_cls[self.depth_corr_cls.index(label)])[0])
                    donor, _ = self.imgs[corruption]
                    donor_img = Image.open(donor).convert('RGB')
                    w, h = donor_img.size
                    w2 = int(w / 2)
                    if w2 > self.FINE_SIZE:
                        B = donor_img.crop((w2, 0, w, h)).resize((self.LOAD_SIZE, self.LOAD_SIZE), Image.BICUBIC)
                    else:
                        B = donor_img.crop((w2, 0, w, h))
                    depth_noise_mask = np.array(B) - tmp
                    rgb_noise_mask = np.zeros((224, 224, 3), dtype=np.float32)
                    corr_modalities[1] = True
                    sample_corr[1] = 'replace'

            
        rgb_noise_mask = Image.fromarray(rgb_noise_mask.astype(np.uint8))
        depth_noise_mask = Image.fromarray(depth_noise_mask.astype(np.uint8))

                

        
        sample = {'A': A, 'B': B, 'A_noise_mask' : rgb_noise_mask, 'B_noise_mask': depth_noise_mask}
        sample = self.transform(sample)



        if self.labeled:
            sample['label'] = label
        else:
            sample = {'A': A, 'B': B, 'img_name': img_name}

        return (sample['A'], sample['B'], sample['label']), (index, sample_corr, torch.tensor(corr_modalities)), (sample['A_noise_mask'], sample['B_noise_mask'])


class RandomCrop(transforms.RandomCrop):
    def __init__(self, size, padding=None, pad_if_needed=False, fill=0, padding_mode="constant"):
        super().__init__(size, padding, pad_if_needed, fill, padding_mode)

    def __call__(self, sample):
        A, B = sample['A'], sample['B']

        if self.padding and self.padding> 0:
            A = F.pad(A, self.padding)
            B = F.pad(B, self.padding)

        # pad the width if needed
        if self.pad_if_needed and A.size[0] < self.size[1]:
            A = F.pad(A, (int((1 + self.size[1] - A.size[0]) / 2), 0))
            B = F.pad(B, (int((1 + self.size[1] - B.size[0]) / 2), 0))
        # pad the height if needed
        if self.pad_if_needed and A.size[1] < self.size[0]:
            A = F.pad(A, (0, int((1 + self.size[0] - A.size[1]) / 2)))
            B = F.pad(B, (0, int((1 + self.size[0] - B.size[1]) / 2)))

        i, j, h, w = self.get_params(A, self.size)
        sample['A'] = F.crop(A, i, j, h, w)
        sample['B'] = F.crop(B, i, j, h, w)


        sample['A_noise_mask'] = F.crop(sample['A_noise_mask'], i, j, h, w)
        sample['B_noise_mask'] = F.crop(sample['B_noise_mask'], i, j, h, w)

        return sample


class RandomHorizontalFlip(transforms.RandomHorizontalFlip):

    def __call__(self, sample):
        A, B, A_noise_mask, B_noise_mask= sample['A'], sample['B'], sample['A_noise_mask'], sample['B_noise_mask']
        if random.random() > 0.5:
            A = F.hflip(A)
            B = F.hflip(B)
            A_noise_mask = F.hflip(A_noise_mask)
            B_noise_mask = F.hflip(B_noise_mask)


        sample['A'] = A
        sample['B'] = B
        sample['A_noise_mask'] = A_noise_mask
        sample['B_noise_mask'] = B_noise_mask
        return sample



class Resize(transforms.Resize):

    def __call__(self, sample):
        A, B = sample['A'], sample['B']
        h = self.size[0]
        w = self.size[1]

        sample['A'] = F.resize(A, (h, w))
        sample['B'] = F.resize(B, (h, w))
        sample['A_noise_mask'] = F.resize(sample['A_noise_mask'], (h, w))
        sample['B_noise_mask'] = F.resize(sample['B_noise_mask'], (h, w))

        return sample


class ToTensor(object):
    def __call__(self, sample):
        A, B = sample['A'], sample['B']

        sample['A'] = F.to_tensor(A)
        sample['B'] = F.to_tensor(B)
        sample['A_noise_mask'] = F.to_tensor(sample['A_noise_mask'])
        sample['B_noise_mask'] = F.to_tensor(sample['B_noise_mask'])

        return sample



class Normalize:
    def __init__(self):
        self.mean_rgb = self.mean_depth = [0.4951, 0.3601, 0.4587]
        self.std_rgb = self.std_depth = [0.1474, 0.1950, 0.1646]

    def __call__(self, sample):
        A, B = sample['A'], sample['B']
        sample['A'] = F.normalize(A, self.mean_rgb, self.std_rgb)
        sample['B'] = F.normalize(B, self.mean_depth, self.std_depth)
        return sample
    
class ToFloat:
    def __call__(self, sample):
        sample['A'] = sample['A'].float()
        sample['B'] = sample['B'].float()
        return sample
    

def find_classes(dir):
    """
    Finds the class folders in a dataset.

    Args:
        dir (string): Root directory path.

    Returns:
        tuple: (classes, class_to_idx) where classes are relative to (dir), and class_to_idx is a dictionary.

    Ensures:
        No class is a subdirectory of another.
    """
    if sys.version_info >= (3, 5):
        # Faster and available in Python 3.5 and above
        classes = [d.name for d in os.scandir(dir) if d.is_dir()]
    else:
        classes = [d for d in os.listdir(dir) if os.path.isdir(os.path.join(dir, d))]
    classes.sort()
    class_to_idx = {classes[i]: i for i in range(len(classes))}
    return classes, class_to_idx



def get_dataloader(data_dir,FINE_SIZE, LOAD_SIZE, batch_size=40, num_workers=8, train_shuffle=True, noise_severity=None, test_noise=0):
    train_transforms = transforms.Compose([
        Resize((LOAD_SIZE, LOAD_SIZE)),
        RandomCrop((FINE_SIZE, FINE_SIZE)),
        RandomHorizontalFlip(),
        ToTensor(),
        ToFloat(),
        Normalize()
    ])

    val_transforms = transforms.Compose([
        Resize((FINE_SIZE, FINE_SIZE)),
        ToTensor(),
        ToFloat(),
        Normalize()
    ])

    noise = 0.7 if noise_severity else 0

    
    test_noise = test_noise # Modify this to set test noise
    train_set = AlignedConcNoisyDataset(FINE_SIZE = FINE_SIZE, LOAD_SIZE = LOAD_SIZE, data_dir=os.path.join(data_dir, 'train'), 
                                                transforms= train_transforms, split='train', noise_severity=noise)
    val_set = AlignedConcNoisyDataset(FINE_SIZE = FINE_SIZE, LOAD_SIZE = LOAD_SIZE, data_dir=os.path.join(data_dir, 'val'), 
                                                transforms= train_transforms, split='val', noise_severity=noise)
    test_set = AlignedConcNoisyDataset(FINE_SIZE = FINE_SIZE, LOAD_SIZE = LOAD_SIZE, data_dir=os.path.join(data_dir, 'test'), 
                                                transforms= train_transforms, split='test', noise_severity=test_noise)
    
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=train_shuffle, num_workers=num_workers)
    
    test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    return train_loader, val_loader, test_loader


if __name__ == "__main__":
    train_loader, val_loader, test_loader = get_dataloader(data_dir="/nas1-nfs1/home/pxt220000/projects/datasets/nyud2/nyud2_trainvaltest", FINE_SIZE=224, LOAD_SIZE=256, noise_severity=None)
    image, depth = None, None
    for images, depths, labels in val_loader:
        image = images[0]
        depth = depths[0]
        label = labels[0]
        break