README – Glaucoma Progression Prediction from RNFLT Maps (GDP500)

1. PROJECT OVERVIEW
-------------------
This project implements Problem 3 from the GDP500 assignment:

    "Glaucoma Progression Prediction using Retinal Nerve Fiber Layer Thickness (RNFLT) Map"

Goal:
- Detect future glaucoma progression from baseline RNFLT maps.

Key features:
- Uses the GDP500 dataset (RNFLT maps and metadata).
- Trains and evaluates three benchmark deep learning models:
    1. EfficientNetB0
    2. ResNet50
    3. DenseNet121
- Computes overall performance metrics and subgroup (race) performance to support fairness analysis.

Main script / notebook:
- Glaucoma_pred_final.ipynb
- (If exported as a .py file, it’s the “FINAL OPTIMIZED Glaucoma RNFLT Analysis” script.)


2. DATASET
----------
Dataset name: GDP500

Required files (placed in /content when running in Google Colab):
- Glaucoma_data.zip
    - Contains RNFLT maps stored as .npz files.
    - Each .npz has an array called "rnflt".
- Glaucoma_data_summary.csv
    - Tabular metadata for all samples.

Important columns in CSV:
- filename       : Name of the .npz file (RNFLT map).
- progression_md : Label (0 = non-progressor, 1 = progressor).
- race           : Subgroup attribute (e.g., White, Black or African American, Asian).

During loading:
- The script maps `filename` to the full npz path and creates a `filepath` column.
- Samples with missing files are automatically dropped.
- Labels are converted to numeric form and stored in `label_num` (0/1).


3. ENVIRONMENT & DEPENDENCIES
------------------------------
Tested environment:
- Python 3.x
- TensorFlow 2.19 (Keras built-in)
- Google Colab GPU runtime (recommended for speed)

Python packages:
- numpy
- pandas
- matplotlib
- seaborn
- scikit-learn
- tensorflow
- (optional) jupyter / notebook if running locally.

The script also enables mixed-precision if supported by the GPU to speed up training.


4. MODELING APPROACH
---------------------
Input:
- RNFLT map loaded from each .npz file.
- Resized to IMG_SIZE x IMG_SIZE (e.g., 224x224 or 160x160 depending on version).
- Single-channel RNFLT map is replicated to 3 channels to be compatible with ImageNet backbones.
- Values clipped and normalized (e.g., [0, 250] scaled to [0, 1]).

Data pipeline:
- Stratified train/validation/test split (default 80/20 then 80/20 of train for val).
- tf.data pipeline for efficient loading and batching.
- Optional data augmentation (random flips, etc.) for training only.

Backbone models (benchmark methods):
- EfficientNetB0
- ResNet50
- DenseNet121

Head architecture (typical):
- Base CNN (ImageNet-pretrained, include_top=False, pooling=avg or GlobalAveragePooling2D)
- Dropout layer(s)
- Dense layer(s)
- Final Dense(1, activation="sigmoid") for binary classification.

Training:
- Loss: binary cross-entropy or focal loss (depending on version of the script).
- Optimizer: Adam.
- Metrics: accuracy and AUC.
- Class weights are computed from the label distribution to address class imbalance.
- Early stopping is used based on validation AUC to prevent overfitting.
- Some versions of the script have two phases (top-layer training then fine-tuning); faster versions train only the head while keeping the backbone frozen.

Evaluation metrics:
- Overall:
    - AUC
    - Sensitivity (recall for progressors)
    - Specificity (true negative rate)
    - Accuracy
    - Precision
    - F1-score
    - Optimal threshold chosen via Youden’s J statistic (tpr – fpr).
- Subgroup performance:
    - AUC (and optionally Sensitivity/Specificity) computed separately for each race group
      (Asian, Black or African American, White, etc.) to support fairness analysis.

Visualization (color-blind friendly in the newer script):
- Training curves (loss and AUC vs epochs).
- ROC curves for each model.
- Confusion matrices (heatmaps).
- Bar plots comparing AUC, Sensitivity, and Specificity across models.
- All plots use high-contrast, color-blind-friendly palettes and bolder edges for clarity.


5. HOW TO RUN (GOOGLE COLAB)
-----------------------------
1. Open Google Colab.
2. Upload the following to the Colab environment:
   - Glaucoma_data.zip
   - Glaucoma_data_summary.csv
   - Glaucoma_pred_final.ipynb (this notebook).
3. Make sure the files are all in the /content directory (default Colab working directory).
4. In Colab:
   - Change runtime to: Runtime → Change runtime type → GPU.
5. Open Glaucoma_pred_final.ipynb.
6. Run all cells (Runtime → Run all).
7. The script will:
   - Load and validate the data.
   - Create train/validation/test splits.
   - Build and train EfficientNetB0, ResNet50, and DenseNet121.
   - Print training logs and evaluation metrics.
   - Display figures for training curves, ROC curves, confusion matrices, and metric summaries.


6. OUTPUTS
----------
Console output:
- Dataset statistics (class distribution, split sizes).
- Class weights used during training.
- Per-model training logs (loss, AUC, accuracy).
- Per-model final metrics:
    - AUC, Sensitivity, Specificity, Accuracy, Precision, F1-score, Optimal threshold.
- Subgroup AUCs (Asian, Black or African American, White, etc.).
- Summary comparison table of all models.

Figures (shown inline in the notebook):
- Training Loss vs Epochs and AUC vs Epochs for each model.
- ROC curve for each model; one combined ROC plot for all models.
- Confusion matrix heatmap for each model.
- Bar plots comparing overall AUC and Sensitivity vs Specificity across models.

These can be exported from Colab (File → Print / Save as PDF or right-click → Save image) for inclusion in reports or presentations.


7. NOTES / TIPS
---------------
- If training is too slow, you can:
    - Reduce the number of epochs (EPOCHS) in the script.
    - Use smaller IMG_SIZE (e.g., 160 instead of 224).
    - Keep backbones frozen (no fine-tuning) for speed.
- For final “report-quality” runs, you can slightly increase epochs or unfreeze some of the deeper layers to improve performance, as long as runtime remains acceptable.
- Make sure the label distribution is still reasonable after any filtering; very few positive cases can make the metrics unstable.

End of README.
