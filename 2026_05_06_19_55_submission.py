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
#     display_name: Python 3
#     language: python
#     name: python3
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
# !ls -ls /kaggle/input/competitions/vesuvius-challenge-surface-detection

# %%
COMPETITION_ROOT = '/kaggle/input/competitions/vesuvius-challenge-surface-detection'
TRAIN_VAL_SPLIT_RATIO = 0.8
BS = 16
NUM_WORKERS = 0
MODEL_NAME = "resnet18"
IN_CHANNELS = 1
N_CLASSES = 2
LR = 1e-3
N_EPOCHS = 1
UNLABELED_TO_BACKGROUND = True

# %%
competition_root = Path(COMPETITION_ROOT)
train_images_root = competition_root / 'train_images'
train_labels_root = competition_root / 'train_labels'

# %% editable=true slideshow={"slide_type": ""}
import albumentations as A
from albumentations.pytorch import ToTensorV2

"""
# shape distribution of train_images
(320, 320, 320)    738
(256, 256, 256)     47
(384, 384, 384)      1

- 今回は320^2に画像をリサイズする
- 元々320^3の画像を同じサイズにリサイズした時、目視で変化が無いのを確認済み
- 256^3の画像は全部320にアップスケールされるので、ディテールの損失は多分無い
- 1件だけある384^3はダウンスケールされるけど我慢する、差が小さいし

[TODO]
テストデータのshapeの分布はどんな感じだろう？
random splitと仮定したら似たような分布で350^3が過半数といったところか
"""
tfms = A.Compose([
    A.Normalize(  # Standardize image using dataset mean/std
        normalization="image"
    ),
    A.Resize(height=320, width=320),
    ToTensorV2(),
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
    def __init__(self, scan_ids: list, images_root: Path, labels_root: Path, transform: BaseCompose, unlabeled_to_background: bool, fixed_z: int = -1):
        self.scan_ids = scan_ids
        self.transform = transform
        self.images_root = images_root
        self.labels_root = labels_root
        self.fixed_z = fixed_z
        self.unlabeled_to_background = unlabeled_to_background
    
    def __len__(self):
        return len(self.scan_ids)
        
    def __getitem__(self, idx):
        """
        Sample random frame from single tif scan
        """
        scan_id = self.scan_ids[idx]
        img_3d = tiff.imread(self.images_root / f'{scan_id}.tif')
        lbl_3d = tiff.imread(self.labels_root / f'{scan_id}.tif')
        
        # convert unlabeled(2) to 0
        if self.unlabeled_to_background:
            lbl_3d[lbl_3d == 2] = 0
        
        z = random.randint(0, img_3d.shape[0]-1) if self.fixed_z < 0 else self.fixed_z
        img = img_3d[z]
        lbl = lbl_3d[z]

        # TODO: maskをlabelにリネームすると変換されなく、np.ndarrayのまま返される
        # キーはlabelになる
        out = self.transform(image=img, mask=lbl)
        out['scan_id'] = torch.tensor(scan_id)  # これはTensorにする必要がある？確か学習中にエラーが起こるよね
        return out

train_ds = Simple2DDataset(train_scan_ids, train_images_root, train_labels_root, tfms, unlabeled_to_background=UNLABELED_TO_BACKGROUND)
val_ds = Simple2DDataset(valid_scan_ids, train_images_root, train_labels_root, tfms, unlabeled_to_background=UNLABELED_TO_BACKGROUND)

test_idx = 30
data = train_ds[test_idx]
img, lbl = data['image'], data['mask']

print('label types:', lbl.unique(), 'conversion flag:', UNLABELED_TO_BACKGROUND)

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

# %%
import gc
import torch.nn.functional as F
import segmentation_models_pytorch as smp
import pytorch_lightning as pl
from pytorch_lightning import Trainer


# %% editable=true slideshow={"slide_type": ""}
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

num_params = sum(p.numel() for p in pl_model.parameters())
print("model params:", f"{num_params/(1000**2):.2f} M")

if torch.cuda.is_available():
    torch.cuda.empty_cache()
    pl_model.cuda()
else:
    print('[WARNING] cuda is not available!')

# %%
trainer = Trainer(
    # logger=wandb_logger,
    # callbacks=[model_checkpoint, early_stopping],
    max_epochs=N_EPOCHS,
    accelerator='auto',
    devices='auto',
    # precision='16-mixed',  # Use mixed precision for faster training
    log_every_n_steps=10,
    enable_checkpointing=True,
    deterministic=True,
)
trainer.fit(pl_model, train_dataloader, val_dataloader)

# %%
# !pip show pytorch_lightning

# %%
# !pip show torch
