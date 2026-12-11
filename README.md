# Mammography Lesion Classification

A four-class breast lesion classification project built with **PyTorch** and the **CBIS-DDSM** mammography dataset. The project compares transfer-learning architectures and evaluates their performance using patient-level data splitting, explainability techniques, and statistical analysis.

> **Research and educational project only.** This repository is not a medical device and must not be used for diagnosis, screening, treatment decisions, or any other clinical purpose.

## Overview

The objective is to classify cropped mammography lesion images into four categories by combining lesion type (mass or calcification) with pathology (benign or malignant).

The project compares three convolutional neural network configurations under a shared data preparation and evaluation pipeline:

- **DenseNet121** — ImageNet-pretrained baseline.
- **EfficientNetB0** — ImageNet-pretrained efficient architecture.
- **DenseNet121 + CBAM** — DenseNet121 enhanced with Convolutional Block Attention Module (channel and spatial attention).

The central experimental question is whether integrating CBAM into DenseNet121 provides a measurable benefit over the baseline model.

## Classification Classes

| Label | Class |
|---:|---|
| 0 | Benign Mass |
| 1 | Malignant Mass |
| 2 | Benign Calcification |
| 3 | Malignant Calcification |

The label mapping is defined centrally in `src/data/labels.py`. The CBIS-DDSM pathology value `BENIGN_WITHOUT_CALLBACK` is mapped to the benign category.

## Dataset

This project uses the **Curated Breast Imaging Subset of the Digital Database for Screening Mammography (CBIS-DDSM)**.

The repository expects the JPEG dataset files and metadata CSVs to be available locally. The raw dataset is not distributed with this repository. Obtain it from an authorized source and review its terms of use before working with it.

Configure the dataset location in `config.yaml`:

```yaml
paths:
  raw_root: ~/Datasets/cbis-ddsm
```

The manifest-building pipeline uses the dataset metadata to associate lesion images with pathology labels and patient/case identifiers. It also records excluded records for traceability.

## Methodology

### Data preparation

- Inspect dataset metadata and image records.
- Build a manifest containing image paths, patient identifiers, case identifiers, lesion types, pathology, and class labels.
- Identify eligible cropped lesion images and exclude unsuitable records.
- Resize images to the configured input resolution (224 × 224 in the baseline configuration).
- Normalize inputs for ImageNet-pretrained models.
- Apply controlled augmentation to the training split only: horizontal flipping, small rotations, translation, and scaling.

### Patient-level data splitting

The configured split ratios are:

| Split | Ratio |
|---|---:|
| Training | 70% |
| Validation | 15% |
| Test | 15% |

Splitting is group-aware and stratified. Images belonging to the same patient are kept in a single split to reduce patient-level data leakage. The split validation checks patient overlap and class-distribution deviations.

The generated split is saved to `data/splits.csv` and reused across model runs for a consistent comparison.

### Model training

The baseline configuration uses:

- PyTorch and Torchvision
- ImageNet-pretrained weights
- Adam optimizer
- Initial learning rate: `1e-4`
- Batch size: `32`
- Training range: 30–50 epochs
- Early stopping and checkpointing
- Three random seeds: 42, 43, and 44

Class weights are calculated from the training partition only. Model definitions are centralized in `src/models/factory.py`, while the CBAM implementation is in `src/models/cbam.py`.

### Evaluation

The evaluation pipeline includes:

- Accuracy
- Per-class precision, recall, and F1-score
- Macro and weighted metrics
- Confusion matrices (raw counts and normalized)
- ROC curves and one-vs-rest AUC
- Training history visualizations
- Hierarchical accuracy for lesion type and pathology
- Model complexity and inference-time measurements
- Bootstrap confidence intervals
- Paired model comparisons using McNemar's test
- Soft-voting ensemble analysis
- PCA and t-SNE feature-space visualizations
- Grad-CAM explanations and CBAM spatial attention maps
- Misclassification gallery

Predictions are saved to CSV files so that downstream analyses can be reproduced without rerunning inference.

## Explainability and Analysis

The project includes two complementary visualization approaches:

- **Grad-CAM:** highlights image regions that contribute to a model's prediction.
- **CBAM spatial attention maps:** visualize spatial attention produced by the attention module in the DenseNet121 + CBAM model.

These visualizations are intended for model inspection and research analysis. They do not establish clinical validity or explain a prediction in a medically conclusive way.

## Repository Structure

```text
.
├── config.yaml
├── requirements.txt
├── data/
│   ├── exclusions.csv
│   ├── manifest.csv
│   └── splits.csv
├── docs/
│   └── design/
├── outputs/
│   ├── figures/
│   ├── predictions/
│   ├── runs/
│   └── tables/
├── scripts/
│   ├── analyze_extras.py
│   ├── build_manifest.py
│   ├── evaluate_all.py
│   ├── explain.py
│   ├── make_split.py
│   ├── preprocess.py
│   ├── run_all.sh
│   └── train.py
├── src/
│   ├── data/
│   ├── models/
│   ├── complexity.py
│   ├── config.py
│   ├── evaluate.py
│   ├── explain.py
│   ├── stats.py
│   ├── train.py
│   └── viz*.py
└── tests/
```

## Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/mirackeser/mammography-lesion-classification.git
cd mammography-lesion-classification
```

### 2. Create and activate a virtual environment

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 3. Prepare the dataset

Download and extract the CBIS-DDSM JPEG dataset and its metadata CSV files using the dataset provider's instructions. Set `paths.raw_root` in `config.yaml` to the extracted dataset directory.

### 4. Build the data manifest

```bash
python scripts/build_manifest.py
```

This generates the manifest, exclusion report, and class-count table.

### 5. Create patient-level splits

```bash
python scripts/make_split.py
```

The script writes the split file and validates patient separation and class-distribution tolerances.

### 6. Preprocess the images

```bash
python scripts/preprocess.py
```

The preprocessed image cache is written to the directory configured by `paths.processed_dir`.

### 7. Train a model

For example:

```bash
python scripts/train.py --model densenet121 --seed 42
```

Available model identifiers:

- `densenet121`
- `efficientnet_b0`
- `densenet121_cbam`

To run a short smoke test with a limited number of samples:

```bash
python scripts/train.py --model densenet121_cbam --seed 42 --max-epochs 2 --min-epochs 1 --limit 64 --out outputs/smoke
```

### 8. Run the configured training matrix

The shell script runs the three models across seeds 42, 43, and 44, skipping runs that already have a completion record:

```bash
bash scripts/run_all.sh
```

The script activates `.venv`; create the environment and install dependencies before running it.

### 9. Evaluate completed runs

```bash
python scripts/evaluate_all.py
python scripts/analyze_extras.py
```

Evaluation expects all configured model/seed runs to be complete. The scripts write prediction files, metric tables, statistical analysis, and figures under `outputs/`.

### 10. Run tests

```bash
pytest
```

## Configuration

Most experiment settings are managed in `config.yaml`, including:

- Raw dataset and output paths
- Image size and number of classes
- Split ratios and split seed
- Data augmentation parameters
- Training hyperparameters and random seeds
- Model selection
- CBAM parameters

Use a separate configuration file when conducting a distinct experiment rather than silently changing the settings associated with an existing run.

## Results and Artifacts

The repository includes generated experiment artifacts under `outputs/`, including:

- Per-run training histories and configuration snapshots
- Test predictions
- Confusion matrices
- Macro-metric and per-class F1 comparisons
- ROC/AUC visualizations
- Grad-CAM and CBAM attention visualizations
- PCA/t-SNE embeddings
- Error galleries
- Statistical and model-complexity tables

The reported results should be interpreted together with the corresponding run configuration, seed, split, and evaluation protocol. No architecture should be described as superior unless the recorded experiments support that conclusion.

## Reproducibility Notes

- Patient identifiers are used to prevent the same patient's records from crossing data splits.
- The same saved split is reused across model comparisons.
- Class weights are derived from training data only.
- Validation data is used for training-time decisions; the test set is reserved for final evaluation.
- Multiple seeds are used to examine variability.
- Run configurations, histories, predictions, and evaluation artifacts are saved for inspection.

Exact reproducibility may vary across hardware, operating systems, and accelerator backends.

## Limitations and Ethical Considerations

- CBIS-DDSM is a curated research dataset and may not represent the full diversity of real-world screening populations, devices, institutions, or clinical workflows.
- The task is classification of cropped lesion images; it is not full-mammogram lesion detection, segmentation, or clinical diagnosis.
- Dataset labels and metadata may contain limitations or inconsistencies.
- Attention maps and Grad-CAM visualizations are qualitative inspection tools, not proof that a model uses clinically meaningful evidence.
- Performance on this dataset does not establish generalization to external hospitals or patient populations.
- This project is for educational and research purposes only and is not intended for clinical use.

## Acknowledgements

- The CBIS-DDSM dataset creators and maintainers.
- The PyTorch and Torchvision communities.
- The authors of DenseNet, EfficientNet, and the Convolutional Block Attention Module (CBAM).

## License

No license is currently specified in this repository. Unless a license is added, the repository's source code is not explicitly granted open-source reuse permissions. Dataset access and usage are subject to the dataset provider's terms.
