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

## Known limitations

- PlantVillage images are taken in lab conditions (one leaf, plain background). Accuracy on real field photos is expected to be lower and will be tested separately.
- Only exact duplicates were removed. Near-duplicate photos of the same leaf may still exist.
- Some classes are small (for example, Potato healthy has 23 test images), so their per-class results are less reliable.

## Author

Virendra Kewat, B.Tech CSE (AI/ML), Oriental Institute of Science and Technology, Bhopal.
