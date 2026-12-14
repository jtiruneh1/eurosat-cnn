# EuroSAT land use and land cover classification with a CNN from scratch

A PyTorch CNN, trained without pretrained weights, that classifies Sentinel-2
image patches into 10 land use and land cover classes.

## Dataset
[EuroSAT](https://github.com/phelber/eurosat) (RGB version): 27,000 labelled
64x64 patches at 10 m resolution. It downloads automatically into `data/`
on the first run.

Classes: AnnualCrop, Forest, HerbaceousVegetation, Highway, Industrial,
Pasture, PermanentCrop, Residential, River, SeaLake.

## Setup (Windows PowerShell)
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Usage
```powershell
python model.py                                  # check the model builds
python train.py --epochs 2 --subset 0.1          # quick trial
python train.py --epochs 30                      # full training
python evaluate.py                               # test metrics and confusion matrix
python predict.py data\eurosat\2750\Forest\Forest_1.jpg
```

`predict.py` accepts any image, including ones used in training, so use it as a
demo and not as a measure of accuracy.

## Method
- 4 convolution blocks, global average pooling, dropout, linear classifier
- Stratified 70/15/15 split with a fixed seed
- Flips and 90-degree rotations for augmentation
- AdamW with a one-cycle learning rate schedule

## Results
Evaluated on the held-out test set (4,050 images) after 30 epochs.

| Metric | Value |
|---|---|
| Test accuracy | 98.15% |
| Macro F1 | 0.9806 |
| Cohen's kappa | 0.9794 |
| Best validation accuracy | 98.20% |

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| AnnualCrop | 0.9544 | 0.9778 | 0.9660 | 450 |
| Forest | 0.9934 | 0.9978 | 0.9956 | 450 |
| HerbaceousVegetation | 0.9736 | 0.9822 | 0.9779 | 450 |
| Highway | 0.9736 | 0.9840 | 0.9788 | 375 |
| Industrial | 0.9893 | 0.9840 | 0.9866 | 375 |
| Pasture | 0.9666 | 0.9633 | 0.9649 | 300 |
| PermanentCrop | 0.9755 | 0.9573 | 0.9664 | 375 |
| Residential | 0.9956 | 0.9956 | 0.9956 | 450 |
| River | 0.9918 | 0.9627 | 0.9770 | 375 |
| SeaLake | 0.9978 | 0.9978 | 0.9978 | 450 |

![Training curves](outputs/training_curves.png)

![Confusion matrix](outputs/confusion_matrix.png)

## Limitations
- The split is random, so neighbouring patches can fall in both train and test.
  Accuracy may be optimistic for new regions.
- The images are from Europe. Performance over Ethiopian landscapes is untested.
- Only RGB bands are used.

## Citation
Helber, P., Bischke, B., Dengel, A., and Borth, D. (2019). EuroSAT: A novel
dataset and deep learning benchmark for land use and land cover classification.
IEEE JSTARS, 12(7), 2217-2226.
