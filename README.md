[README.md](https://github.com/user-attachments/files/28690516/README.md)
# Galaxy Morphology Classification

A machine learning project that classifies galaxies into morphological types using two complementary approaches: a Convolutional Neural Network (CNN) trained on galaxy images, and a Random Forest classifier trained on tabular metadata — with a final combined model that fuses both.

---

## Overview

This project uses data from the **Galaxy Zoo** citizen science surveys to build and compare three classifiers:

| Model | Input | Accuracy |
|---|---|---|
| CNN | Galaxy images (64×64 px) | ~85% |
| Random Forest | Morphology fraction metadata | ~100% |
| Combined CNN + Metadata | Images + metadata features | ~97% |

---

## Datasets

### Galaxy Zoo 1 — `GalaxyZoo1_DR_table2.csv`
Used for image-based classification. Galaxies are labeled into four classes based on vote fractions:

| Label | Condition |
|---|---|
| `elliptical` | `P_EL >= 0.8` |
| `spiral` | `P_CW + P_ACW >= 0.8` |
| `irregular` | `P_CS >= 0.8` |
| `uncertain` | None of the above |

### Galaxy Zoo 2 — `gz2_hart16.csv`
Used for the Random Forest classifier. Galaxies are labeled into three classes:

| Label | Condition |
|---|---|
| `smooth` | `t01_smooth_fraction >= 0.8` |
| `featured` | `t01_features_or_disk_fraction >= 0.8` |
| `uncertain` | Neither |

---

## Project Structure

```
├── GalaxyZoo1_DR_table2.csv      # Galaxy Zoo 1 metadata
├── gz2_hart16.csv                # Galaxy Zoo 2 metadata
├── galaxy_images/
│   ├── elliptical/               # Downloaded SDSS image cutouts
│   ├── spiral/
│   ├── irregular/
│   └── uncertain/
└── cnn_and_random_forest.ipynb   # Main notebook
```

---

## Pipeline

### 1. Image Download
Galaxy images are fetched from the [SDSS SkyServer](http://skyserver.sdss.org) cutout service (64×64 px JPEG) using each galaxy's RA/DEC coordinates. Up to 1,500 images are downloaded across the labeled classes.

### 2. CNN — Image Classifier
A Sequential CNN built with TensorFlow/Keras:
- Two Conv2D + MaxPooling blocks (32 → 64 filters)
- Flatten → Dense(128) → Dense(4, softmax)
- Trained with Adam optimizer, categorical cross-entropy loss
- Data augmented with horizontal flips and random rotation (±20°)

### 3. Random Forest — Metadata Classifier
An `sklearn` Random Forest trained on 9 morphology fraction columns from the Galaxy Zoo 2 dataset:
- 80/20 train/test split
- 100 estimators
- Evaluated with accuracy score and confusion matrix

### 4. Combined Model (CNN + Metadata)
A dual-input Keras `Model` that fuses image features and tabular metadata:
- **Image branch:** CNN layers producing a flattened feature vector
- **Metadata branch:** Two Dense layers (32 → 16)
- Both branches concatenated → Dense(64) → Dense(num_classes, softmax)
- Trained end-to-end with sparse categorical cross-entropy

An alternative architecture using a pretrained **ResNet50** backbone (ImageNet weights) is also defined in the notebook for transfer learning.

---

## Results

Per-class performance from the combined model on the GZ1 test set:

| Class | Precision | Recall | F1-Score |
|---|---|---|---|
| Elliptical | 1.00 | 1.00 | 1.00 |
| Irregular | 0.94 | 0.93 | 0.93 |
| Spiral | 0.87 | 0.88 | 0.87 |

---

## Requirements

```bash
pip install tensorflow scikit-learn pandas numpy pillow requests matplotlib
```

Python 3.8+ is recommended.

---

## Usage

1. Place `GalaxyZoo1_DR_table2.csv` and `gz2_hart16.csv` in the project directory (or update file paths in the notebook).
2. Run the image download cells to populate `galaxy_images/` — this may take several minutes.
3. Run each model section in order: CNN → Random Forest → Combined.
4. Evaluation plots (accuracy comparison bar chart, per-class precision/recall/F1) are generated at the end.

---

## Data Sources

- [Galaxy Zoo 1](https://www.zooniverse.org/projects/zookeeper/galaxy-zoo/) — Lintott et al. (2008, 2011)
- [Galaxy Zoo 2](https://data.galaxyzoo.org/) — Willett et al. (2013), Hart et al. (2016)
- [SDSS SkyServer](http://skyserver.sdss.org) — image cutout service
