# HAM10000 Skin Lesion Classification (ConvNeXt-Tiny, 5-Fold)

Deep Learning final project, BSCS, Lahore Garrison University (LGU)
**Student:** M. Moiz Amjad | **Roll No:** Sp-2023/BSCS/112 | **Section:** B
**Instructor:** Ms. Maria Tariq

## Overview
Classification of dermatoscopic images from the HAM10000 dataset into 7 lesion
classes using ConvNeXt-Tiny with lesion-disjoint 5-fold cross-validation.
Two models are compared: a **reference** (baseline) model and a **multitask**
model. Results use a published split (9013 development / 1002 test images).

## Dataset
HAM10000: https://dataverse.harvard.edu/dataset.xhtml?persistentId=doi:10.7910/DVN/DBW86T
(Images are not included in this repo because of size and licensing.)

## Repository Contents
| File | Description |
|---|---|
| `01_training_5fold.ipynb` | Trains all 5 folds (0 to 4) for both models |
| `02_results_analysis.ipynb` | Computes metrics and statistical tests from saved predictions |
| `fold{0-4}_reference.csv`, `fold{0-4}_multitask.csv` | Saved test predictions per fold |
| `hist_fold{0-4}_*.csv` | Training history (loss/accuracy per epoch) per fold |
| `folds.csv` | Fold assignment of each sample |
| `requirements.txt` | Python dependencies |

## How to Run
1. `pip install -r requirements.txt`
2. Download HAM10000 and set the data path in `01_training_5fold.ipynb`
   (or use Google Colab / Kaggle).
3. Run `01_training_5fold.ipynb` to train and generate predictions.
4. Run `02_results_analysis.ipynb` to reproduce the results tables.
   (The saved prediction CSVs let you skip step 3.)

## Results (fold mean, test set)
| Metric | Value |
|---|---|
| Image-level accuracy | 87.76% |
| Lesion-level accuracy | 90.71% |
| Balanced accuracy | 77.87% |
| Melanoma recall (image level) | 63.05% |

Multitask vs. reference: +0.42 percentage points accuracy
(95% CI 0.05 to 0.78, McNemar p = 0.0288).

## Environment
Python 3.x, PyTorch, trained on [Google Colab / Kaggle GPU].
