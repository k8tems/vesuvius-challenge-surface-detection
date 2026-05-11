# Vesuvius Challenge - Surface Detection

## 概要

このリポジトリは、Kaggle の **Vesuvius Challenge - Surface Detection** に取り組むための実験用プロジェクト。

本コンペでは、3D CT スキャンされたパピルス片のボリュームデータから、巻物内部に存在する表面構造を検出することを目的とする。単純な2D画像分類ではなく、3Dボリューム内の薄い層状構造を正確に分離・復元する必要がある。

## データセット概要

データセットには、複数の3D TIFFボリュームが含まれる。各ボリュームは `(D, H, W)` の形状を持ち、各スライスはCT画像の断面に対応する。

主なデータは以下の通り。

- `train_images/`: 学習用の3D CT画像
- `train_labels/`: 各ボクセルに対応するラベル
- `test_images/`: 推論対象の3D CT画像
- 提出物: 各 `test_images` に対応する予測ラベルボリューム

入力サイズはサンプルごとに異なる場合があるため、前処理・推論後のリサイズ・提出時の形状確認が重要。

## 重要な注意点

**KAGGLE_SUBMISSION_2D.IPYNB は Kaggle の versioning system と同期されている notebook なので、絶対に編集しないこと。**
該当NBの変更はkaggleのnotebook環境で直接行う。
