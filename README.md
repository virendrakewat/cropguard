# CropGuard

AI-based early detection and advisory system for crop diseases (tomato and potato leaves).

**Status:** in development (minor project, B.Tech CSE AI/ML). Results will be added after training and evaluation.

## Goal

Classify a leaf photo into 13 classes (10 tomato, 3 potato) using transfer learning (MobileNetV2) and show treatment advice in Hindi and English through a Streamlit app.

## Dataset

- Source: PlantVillage dataset (Kaggle: `abdallahalidev/plantvillage-dataset`), `color` images only.
- 13 classes selected: Tomato (10) and Potato (3).
- 20,312 images found. All were readable. 14 exact duplicate files were removed, leaving 20,298 images.
- Stratified split with seed 42: train 14,208, validation 3,045, test 3,045.
- Original dataset files are never modified.

## Repository structure

| Path | Purpose |
| --- | --- |
| `notebooks/01_python_basics.ipynb` | Python, NumPy and image basics |
| `notebooks/02_data_prep.ipynb` | Dataset exploration, integrity check, split |
| `src/cropguard/` | Reusable code: `config.py`, `data.py`, `plotting.py` |
| `requirements.txt` | Python package versions used in Colab |

More notebooks (baseline CNN, MobileNetV2, evaluation) and the Streamlit app will be added.

## Results so far

Baseline CNN trained from scratch (111,437 parameters, 15 epochs, no augmentation).

| Model | Validation accuracy | Validation macro F1 |
|---|---|---|
| Baseline CNN | 0.9100 | 0.8786 |
| Baseline CNN + augmentation (15 epochs) | 0.8414 | 0.8027 |
| Baseline CNN + augmentation (early stopped at 22 epochs) | 0.9002 | 0.8688 |

Baseline CNN on the held-out test set (3045 images, evaluated once): accuracy 0.9130, macro F1 0.8936, weighted F1 0.9128.

Main baseline weakness: tomato blight and bacterial spot images are sometimes predicted as Potato Late_blight (59 test images).

Augmentation did not give a measurable gain on the lab-style validation set. These results are from single training runs, and run-to-run variation of up to about 1 point was observed, so small differences should not be over-interpreted. Transfer learning (MobileNetV2) is the next step.

## Known limitations

- PlantVillage images are taken in lab conditions (one leaf, plain background). Accuracy on real field photos is expected to be lower and will be tested separately.
- Only exact duplicates were removed. Near-duplicate photos of the same leaf may still exist.
- Some classes are small (for example, Potato healthy has 23 test images), so their per-class results are less reliable.

## Author

Virendra Kewat, B.Tech CSE (AI/ML), Oriental Institute of Science and Technology, Bhopal.
