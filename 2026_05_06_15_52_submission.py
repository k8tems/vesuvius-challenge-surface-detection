# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.17.3
#   kernelspec:
#     display_name: vesuvius-2025
#     language: python
#     name: vesuvius-env
# ---

# %%
import random
import numpy as np
from pathlib import Path
import tifffile as tiff


# %%
def ls(x):
    print(list(Path(x).glob('*')))


# %%
COMPETITION_ROOT = 'dataset/competition'
TRAIN_VAL_SPLIT_RATIO = 0.8
BS = 16
NUM_WORKERS = 0
MODEL_NAME = "resnet18"
IN_CHANNELS = 1
N_CLASSES = 2
LR = 1e-3

# %%
competition_root = Path(COMPETITION_ROOT)
train_images_root = competition_root / 'train_images'
train_labels_root = competition_root / 'train_labels'

# %%
import albumentations as A
from albumentations.pytorch import ToTensorV2

# Standardize image using dataset mean/std
tfms = A.Compose([
    A.Normalize(
        normalization="image"
    ),
    ToTensorV2()
])

# %%
scan_ids = sorted(int(x.stem) for x in train_images_root.glob('*.tif'))
split = int(len(scan_ids) * TRAIN_VAL_SPLIT_RATIO)
train_scan_ids, valid_scan_ids = scan_ids[:split], scan_ids[split:]
len(train_scan_ids), len(valid_scan_ids), len(scan_ids)

# %% editable=true slideshow={"slide_type": ""}
import torch
from torch.utils.data import Dataset
from albumentations.core.composition import BaseCompose

class Simple2DDataset(Dataset):
    def __init__(self, scan_ids: list, images_root: Path, labels_root: Path, transform: BaseCompose):
        self.scan_ids = scan_ids
        self.transform = transform
        self.images_root = images_root
        self.labels_root = labels_root
    
    def __len__(self):
        return len(self.scan_ids)
        
    def __getitem__(self, idx):
        """
        Sample random frame from single tif scan
        """
        scan_id = self.scan_ids[idx]
        img_3d = tiff.imread(self.images_root / f'{scan_id}.tif')
        lbl_3d = tiff.imread(self.labels_root / f'{scan_id}.tif')
        
        # convert unlabeled(2) to 1
        lbl_3d[lbl_3d == 2] = 0
        
        z = random.randint(0, img_3d.shape[0]-1)
        img = img_3d[z]
        lbl = lbl_3d[z]

        # TODO: maskをlabelにリネームすると変換されなく、np.ndarrayのまま返される
        # キーはlabelになる
        out = self.transform(image=img, mask=lbl)
        out['scan_id'] = torch.tensor(scan_id)  # これはTensorにする必要がある？確か学習中にエラーが起こるよね
        return out

train_ds = Simple2DDataset(train_scan_ids, train_images_root, train_labels_root, tfms)
val_ds = Simple2DDataset(valid_scan_ids, train_images_root, train_labels_root, tfms)

test_idx = 30
data = train_ds[test_idx]
img, lbl = data['image'], data['mask']

assert(type(lbl) == torch.Tensor)
assert np.isclose(img.mean(), 0.0, atol=1e-6)
assert np.isclose(img.std(), 1.0, atol=1e-6)

assert len(train_ds) >= 100

import matplotlib.pyplot as plt
fig, axes = plt.subplots(ncols=2)
# suptitleは座標がズレて面倒臭い
# plt.suptitle(f'scan_id: {data["scan_id"]}')
print(f'scan_id: {data["scan_id"]}')
axes[0].imshow(img[0])  # img := 1x320x320
axes[1].imshow(lbl);

# %%
from torch.utils.data import DataLoader

train_dataloader = DataLoader(
    train_ds,
    batch_size=BS,
    shuffle=True,
    num_workers=NUM_WORKERS,
    drop_last=False,
)
val_dataloader = DataLoader(
    val_ds,
    batch_size=BS,
    shuffle=False,
    num_workers=NUM_WORKERS,
    drop_last=False,
)

batch = next(iter(train_dataloader))
batch["image"].shape, batch["mask"].shape

# %%
import segmentation_models_pytorch as smp

model = smp.Unet(
    encoder_name="resnet18",
    encoder_weights=None,
    in_channels=1,
    classes=2,
    activation=None,
)

# %%
X = img.float().unsqueeze(0)  # 1x1x320x320
logits = model(X)
logits.shape

# %%
import gc
import pytorch_lightning as pl
import torch.nn.functional as F


# %%
class PLModel(pl.LightningModule):
    def __init__(self, model_name, in_channels, n_classes, learning_rate):
        super().__init__()
        self.save_hyperparameters()
        
        self.backbone = smp.Unet(
            encoder_name=self.hparams.model_name,
            encoder_weights=None,
            in_channels=self.hparams.in_channels,
            classes=self.hparams.n_classes,
            activation=None,  # TODO
        )

    def forward(self, images):
        return self.backbone(images)

    def _step(self, batch, batch_idx):
        images = batch["image"].float()
        labels = batch["mask"].long()

        logits = self(images)
        loss = F.cross_entropy(logits, labels)

        # softmaxをしても値の大小に変化は無いのでいらない
        # ここではlogitsの最大値から予測値を出す
        preds = torch.argmax(logits, dim=1)
        acc = (preds == labels).float().mean()

        return preds, acc, loss
    
    def training_step(self, batch, batch_idx):
        preds, acc, loss = self._step(batch, batch_idx)
        self.log("train_loss", loss, on_step=True, on_epoch=True, prog_bar=True)
        self.log("train_acc", acc, on_step=True, on_epoch=True, prog_bar=True)
        return loss
        
    def validation_step(self, batch, batch_idx):
        preds, acc, loss = self._step(batch, batch_idx)
        self.log("val_loss", loss, on_step=False, on_epoch=True, prog_bar=True)
        self.log("val_acc", acc, on_step=False, on_epoch=True, prog_bar=True)
        return preds
        
    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(self.parameters(), lr=self.hparams.learning_rate)
        return {"optimizer": optimizer}

gc.collect()

pl_model = PLModel(
    model_name=MODEL_NAME, in_channels=IN_CHANNELS, 
    n_classes=N_CLASSES, learning_rate=LR)

num_params = sum(p.numel() for p in model.parameters())
print("model params:", f"{num_params/(1000**2):.2f} M")

if torch.cuda.is_available():
    torch.cuda.empty_cache()
    model.cuda()

# %%
batch = next(iter(train_dataloader))

# %%
pl_model.training_step(batch, 0)

# %%
pl_model.validation_step(batch, 0)
