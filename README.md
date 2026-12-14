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
Add your numbers from `outputs/test_report.txt` after full training.

## Limitations
- The split is random, so neighbouring patches can fall in both train and test.
  Accuracy may be optimistic for new regions.
- The images are from Europe. Performance over Ethiopian landscapes is untested.
- Only RGB bands are used.

## Citation
Helber, P., Bischke, B., Dengel, A., and Borth, D. (2019). EuroSAT: A novel
dataset and deep learning benchmark for land use and land cover classification.
IEEE JSTARS, 12(7), 2217-2226.
