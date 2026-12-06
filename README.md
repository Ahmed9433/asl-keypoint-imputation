# Missing Keypoint Imputation for Sign Language Recognition

Code for the paper **"Evaluating Missing Keypoint Imputation Methods for Lightweight Sign Language Recognition Under Partial Occlusion"** (`paper/Research_Paper.pdf`).

We study what happens when some hand landmarks are missing (for example, a hand partly hidden from the camera) in keypoint-based American Sign Language (ASL) recognition. We hide 20% of the keypoint coordinates, fill them in with four imputation methods, and measure how well a Random Forest still recognizes the signs.

## What we did

1. **Dataset:** the ASL-HG dataset (36 classes: digits 0-9 and letters A-Z, 10 volunteers). We use 100 images per class (about 10 per volunteer, spread evenly), giving 3,600 samples.
2. **Keypoint extraction:** MediaPipe `HandLandmarker` gives 21 landmarks with x, y, z each (63 features per image).
3. **Simulated occlusion:** each coordinate is set to missing (NaN) with 20% probability (seed 42).
4. **Imputation:** Mean, Median, KNN (k=5, distance-weighted) and Iterative (MICE-style). Imputers are fitted on training data only.
5. **Normalization:** after imputation, the wrist is moved to the origin and each hand is scaled by palm length (wrist to middle-finger base).
6. **Classification:** Random Forest, 150 trees.
7. **Evaluation:**
   - stratified 80/20 split (accuracy, macro-F1, reconstruction error MAE/RMSE on the hidden values),
   - 5-fold cross-validation (train vs. validation, to check over/underfitting),
   - leave-one-person-out (train on 9 volunteers, test on the 10th).

## Results

**80/20 split** (720 test images)

| Data | Accuracy (%) | Macro-F1 |
|---|---|---|
| Original (clean) | 100.00 | 1.000 |
| Mean | 89.17 | 0.891 |
| Median | 87.92 | 0.879 |
| KNN | 100.00 | 1.000 |
| Iterative | 98.61 | 0.986 |

**Reconstruction error on hidden values**

| Method | MAE | RMSE |
|---|---|---|
| Mean | 0.07311 | 0.09881 |
| Median | 0.07276 | 0.09964 |
| KNN | 0.00740 | 0.01169 |
| Iterative | 0.00719 | 0.01748 |

**Overfitting check**

| Data | 5-fold validation (%) | Train-validation gap | Leave-one-person-out (%) |
|---|---|---|---|
| Original | 99.72 | 0.28 | 78.42 |
| Mean | 87.42 | 12.58 | 66.39 |
| Median | 88.28 | 11.72 | 66.75 |
| KNN | 99.64 | 0.36 | 73.39 |
| Iterative | 98.86 | 1.14 | 76.19 |

**Main findings**

- KNN and Iterative imputation reconstruct the hidden coordinates about 10 times more accurately than Mean and Median, and give much higher recognition accuracy.
- There is no sign of underfitting. Training accuracy is 100% (normal for Random Forest).
- Accuracy drops sharply on **unseen people** (about 22 points on clean data). The model still overfits to the signers it was trained on, so results on a random split overstate how well it works for a new user.
- Wrist-centred normalization improved unseen-person accuracy by about 7-12 points.

Confusion matrices and learning curves are in `figures/`.

## Limitations

- Only 10 volunteers.
- Coordinates are hidden independently; real occlusion usually hides whole points or fingers.
- Inference speed of the imputers was not measured.
- Static images only.

## How to run

The notebook was written for **Google Colab** and already contains its outputs.

1. Download the ASL-HG dataset from [Mendeley Data](https://data.mendeley.com/datasets/j4y5w2c8w9/1) and put the zip in `MyDrive/slr_project/` (or change `ZIP_GLOB` and the related paths in the **Configuration** cell).
2. Open `asl_keypoint_imputation.ipynb` in Colab and choose **Runtime > Run all**. The cross-validation and leave-one-person-out cells can take several minutes.

To run it locally instead, install `requirements.txt`, remove the Google Drive cells and adjust the paths. The dataset is not included in this repository.

## Repository contents

```
asl_keypoint_imputation.ipynb   full pipeline with outputs
figures/                        confusion matrices and learning curves
paper/Research_Paper.pdf        the paper
requirements.txt
```
