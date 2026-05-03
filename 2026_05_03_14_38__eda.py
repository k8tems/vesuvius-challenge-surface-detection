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
import sys; sys.executable

# %%
from pathlib import Path

competition_root = Path('dataset/competition')

# %%
list(competition_root.glob('*'))

# %%
scan_path = list((competition_root / 'train_labels').glob('*'))[0]
scan_path

# %%
import numpy as np
import tifffile as tiff
img = tiff.imread(scan_path)

# %%
np.unique(img)

# %% [markdown]
# [TODO] 0/1/2のマスクはどういう意味？

# %%
import matplotlib.pyplot as plt

values, counts = np.unique(img, return_counts=True)
counts =  counts / counts.sum()
plt.bar(values, counts)

# %%
import plotly.io as pio
pio.renderers.default = "notebook_connected"

# %%
import plotly.graph_objects as go
from skimage.measure import marching_cubes

def plot_mask(mask):
    # mask shape: (Z, Y, X)
    verts, faces, normals, values = marching_cubes(mask.astype(float), level=0.5)
    
    fig = go.Figure(data=[
        go.Mesh3d(
            x=verts[:, 2],  # X
            y=verts[:, 1],  # Y
            z=verts[:, 0],  # Z
            i=faces[:, 0],
            j=faces[:, 1],
            k=faces[:, 2],
            opacity=0.5
        )
    ])
    
    fig.update_layout(
        scene=dict(aspectmode="data"),
        width=800,
        height=800
    )
    
    fig.show()

plot_mask(img)

# %%
img.shape

# %%
plot_mask(np.vectorize({0: 0, 1: 0, 2: 1}.get)(img))

# %%
mapping = {0: 0, 1: 1, 2: 0}
plot_mask(np.vectorize(mapping.get)(img))

# %% [markdown]
# TODO：内側にある、背景のボクセルをどうやって可視化する？  
# 内側の定義？  
# for each frame; for each row, get smallest and largest `[1,2]`.  
# label all 0 inbetween as something else and visualize  

# %%
import matplotlib.pyplot as plt
import numpy as np

def top_view(mask, mode="max"):
    # mask shape: (Z, Y, X)

    if mode == "max":
        img2d = mask.max(axis=0)      # any voxel occupied along Z
    elif mode == "sum":
        img2d = mask.sum(axis=0)      # thickness / density along Z
    elif mode == "mean":
        img2d = mask.mean(axis=0)
    else:
        raise ValueError("mode must be 'max', 'sum', or 'mean'")

    plt.figure(figsize=(8, 8))
    plt.imshow(img2d, cmap="gray", origin="lower")
    plt.axis("off")
    plt.show()

# top_view(np.vectorize({0: 0, 1: 1, 2: 0}.get)(img), mode="mean")
top_view(img, mode="mean")

# %%
# 実行する度に日付のディレクトリが新しく作成されるので、
# こういうのは別のセルで実行するべき
topview_root = Path(f'eda/{datetime.now().strftime("%Y-%m-%d-%H-%M-%S")}__topview')
topview_root.mkdir(exist_ok=True)

# %%
import numpy as np
from PIL import Image
from datetime import datetime

def get_top_view(mask):
    img2d = mask.mean(axis=0)
    img_norm = (img2d - img2d.min()) / (img2d.max() - img2d.min())
    img_uint8 = (img_norm * 255).astype(np.uint8)
    return Image.fromarray(img_uint8)

for scan_path in tqdm(list((competition_root / 'train_labels').glob('*'))):
    img = tiff.imread(scan_path)
    img = get_top_view(img)
    img.save(topview_root / f'{scan_path.stem}.png')

# %%
dim_0_center_root = Path(f'eda/{datetime.now().strftime("%Y-%m-%d-%H-%M-%S")}__dim_0_center')
dim_0_center_root.mkdir(exist_ok=True)

# %%
for scan_path in tqdm(list((competition_root / 'train_labels').glob('*'))):
    img = tiff.imread(scan_path)
    img = img[img.shape[0]//2]
    # map labels [0,1,2] -> [0,127,255]
    img = (img * (255 // img.max())).astype('uint8')
    Image.fromarray(img).save(dim_0_center_root / f'{scan_path.stem}.png')

# %% [markdown]
# ### まとめてラベルの分布とサイズを取得

# %%
from tqdm import tqdm

# %%
distribs = []
shapes = []

files = list((competition_root / 'train_labels').glob('*'))
for f_name in tqdm(files):
    img = tiff.imread(f_name)
    values, counts = np.unique(img, return_counts=True)
    distribs.append(counts)
    shapes.append(img.shape)

distribs[:2], shapes[:2]

# %%
import pandas as pd

# %%
# TODO: z y x(depth height width)は正直怪しいけど一旦はこのままにしておく
X = np.concat([distribs, shapes], axis=1)
y = 'label_0 label_1 label_2 shape_0 shape_1 shape_2'.split(' ')
label_meta_df = pd.DataFrame(X, columns=y)
label_meta_df.head(2)

# %%
label_meta_df.describe()

# %%
label_meta_df.to_csv('label_meta.csv', index=False)

# %%
label_meta_df.sum(axis=0)['label_0 label_1 label_2'.split(' ')].plot(kind='bar')

# %% [markdown]
# ### 学習画像の可視化

# %%
f_name = list((competition_root / 'train_images').glob('*'))[0]
f_name

# %%
img = tiff.imread(f_name)
np.unique(img)

# %%
import plotly.graph_objects as go
import numpy as np

resample = 10  # 値が低すぎるとクラッシュする
vol = img[::resample, ::resample, ::resample]

Z, Y, X = np.mgrid[
    0:vol.shape[0],
    0:vol.shape[1],
    0:vol.shape[2]
]

fig = go.Figure(data=go.Volume(
    x=X.flatten(),
    y=Y.flatten(),
    z=Z.flatten(),
    value=vol.flatten(),
    opacity=0.1,
    surface_count=15,
))

fig.update_layout(scene=dict(aspectmode='data'))
fig.show()
