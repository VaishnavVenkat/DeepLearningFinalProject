# Short presentation outline

1. **Question and dataset.** How does β regularization affect bottle defect detection versus a deterministic autoencoder? Show the official MVTec AD bottle split and saved normal-only development subsets.
2. **Controlled method.** Explain the shared encoder/decoder, 32-dimensional latent space, four β settings, identical seeds and splits, KL warm-up, and validation checkpoint rule.
3. **Scoring and evaluation.** Show channel-mean squared error maps, top-1% and whole-image scores, separate normal-calibration thresholds, and untouched official test set.
4. **Results.** Fill in image AUROC/AP, thresholded rates, per-defect recall, seed means and standard deviations, image-bootstrap intervals, and secondary pixel metrics **only after the 12 final runs finish**. Report all settings, including any that underperform.
5. **Demo and limits.** Compare originals, reconstructions, and fixed-scale heatmaps. Discuss the small normal training set, full-image resizing, and pixel metrics as secondary evidence.

## AI-assistance disclosure template

“AI assistance was used to help draft and review project code, documentation, and presentation materials. We inspected the generated work, ran the verification described in the README, and take responsibility for the final methodology, results, and conclusions. [Add any course-required tool names, dates, or disclosure details.]”
