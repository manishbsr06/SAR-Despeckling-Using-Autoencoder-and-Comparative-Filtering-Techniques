SAR DESPECKLING MATLAB PROJECT - IMPLEMENTATION PACKAGE
======================================================

REQUIREMENTS
- MATLAB R2024b or newer recommended
- Image Processing Toolbox
- Deep Learning Toolbox
- GPU is optional; trainingOptions uses ExecutionEnvironment='auto'

DATASET FOLDER LAYOUT
SAR_Despeckling_MATLAB_Complete/
  Dataset/
    Noisy/
    GTruth/
    Noisy_val/
    GTruth_val/
  MATLAB_Code/
  Results/
  Trained_Model/

Put the four extracted TIFF folders directly inside Dataset. If your files
are inside an extra folder such as Dataset/Main folder, edit datasetRoot in
MATLAB_Code/sar_config.m to point to that extra folder.

HOW TO RUN
1. Open MATLAB.
2. Set Current Folder to SAR_Despeckling_MATLAB_Complete/MATLAB_Code.
3. Open sar_config.m and set cfg.datasetRoot if needed.
4. Run these scripts IN ORDER:
   01_validate_dataset.m
   02_statistics_analysis.m
   03_roi_enl_analysis.m
   04_traditional_filters.m
   05_train_cnn_autoencoder.m
   06_evaluate_cnn.m
   07_compare_methods.m

IMPORTANT
- Script 01 matches images by exact filename. It deliberately does not guess
  pairings by sorted order. If names differ, inspect the names before changing
  the pairing logic.
- The GTruth folders contain multitemporal averaged references, not perfect
  noise-free ground truth.
- The CNN is a supervised image-to-image baseline using MSE regression loss.
  It is autoencoder-inspired, not claimed to be an exact reproduction of every
  training detail in the cited IEEE paper.
- The Lee, Kuan and Frost code in script 04 is a simplified baseline
  implementation for learning and comparison. It is not a certified or exact
  implementation of refined Lee, operational Frost, or FANS.
- ENL must be measured on a genuinely homogeneous ROI. Higher ENL alone does
  not prove better despeckling because over-smoothing can increase ENL.
- PSNR/SSIM/MSE compare to the supplied reference. They do not prove absolute
  physical truth because the reference is itself an averaged SAR image.
- First test scripts 01-04 before starting CNN training. Training on 512x512
  images may be slow and memory intensive. If MATLAB reports out-of-memory,
  reduce miniBatchSize in script 05 from 2 to 1; if still insufficient, we
  will adapt the network or use smaller aligned patches.

EXPECTED OUTPUTS
Results/Statistics/dataset_manifest.csv (manifest is stored one level above)
Results/Statistics/training_patch_statistics.csv
Results/Statistics/sample_histograms.png
Results/Statistics/roi_enl_results.csv
Results/Traditional_Filters/...
Results/CNN/Predictions/...
Results/CNN/cnn_validation_metrics.csv
Results/Comparisons/all_validation_metrics.csv
Results/Comparisons/method_summary.csv
Trained_Model/sar_autoencoder_mse.mat
