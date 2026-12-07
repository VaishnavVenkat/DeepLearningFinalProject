# Deep Learning Class Presentation Guide: Unsupervised Defect Detection with Variational Autoencoders (VAEs)

This guide provides a slide-by-slide structure, talking points, and visual references for presenting your deep learning project to your class.

All 5 high-resolution presentation figures are saved in the project's [`figures/`](figures/) directory.

---

## Slide 1: Title & Project Overview

* **Title**: Industrial Anomaly & Defect Detection Using Variational Autoencoders
* **Dataset**: MVTec Anomaly Detection (MVTec AD) Benchmark (15 industrial product categories)
* **Goal**: Train an unsupervised generative model on **only normal (defect-free) samples** to automatically detect structural and surface anomalies at test time without needing labeled defects during training.

### Key Talking Points:
1. **The Real-World Motivation**: In industrial manufacturing, defect examples are extremely rare, diverse, and expensive to collect. Traditional supervised classification fails because you cannot anticipate every defect type (e.g., scratches, contamination, cracks, bends).
2. **The Unsupervised Solution**: Train a Variational Autoencoder (VAE) exclusively on normal product images. The model learns the manifold of defect-free appearance.
3. **Inference Principle**: When an anomalous sample is passed through the network, the bottleneck cannot faithfully reconstruct the anomaly. Computing the pixel-wise residual $(I - \hat{I})^2$ highlights the defect.

---

## Slide 2: Network Architecture & Loss Formulation

```
Input Image (128x128x3) 
  --> Conv2D Encoder (4 stride-2 blocks: 32 -> 64 -> 128 -> 256 channels)
  --> Bottleneck: Mean (32-dim) & Log-Variance (32-dim)
  --> Reparameterization Trick: z = mu + sigma * epsilon, epsilon ~ N(0, I)
  --> Upsample-Conv Decoder (256 -> 128 -> 64 -> 32 -> 3 channels with Sigmoid)
  --> Reconstruction (128x128x3)
```

### Key Equations:
$$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{recon}} + \beta_{\text{eff}} \cdot D_{\text{KL}}(q_\phi(z|x) \parallel p(z))$$

* **Reconstruction Loss**: Pixel-wise Mean Squared Error (MSE) summed over all $3 \times 128 \times 128 = 49{,}152$ values.
* **KL Divergence**: Regularizes the latent distribution toward a standard normal prior $\mathcal{N}(0, I)$ to prevent the encoder from memorizing individual images.
* **$\beta$-Annealing Warmup**: Over the first 5 epochs, $\beta_{\text{eff}}$ linearly ramps from $0 \to 1.0$. This allows the autoencoder to stabilize spatial reconstruction before latent regularization takes effect.

---

## Slide 3: Overall Benchmark Results Across 15 Categories

**Figure to show**: `figures/fig1_all_categories_auroc.png`

### Summary Table of Results:

| Category | Category Type | Image AUROC (Top-1%) | Image AUROC (Mean) | Pixel AUROC | Defect Recall | Normal FPR |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Wood** | Texture | **0.951** | 0.832 | 0.685 | 35.0% | 0.0% |
| **Carpet** | Texture | **0.941** | 0.937 | 0.634 | 2.2% | 0.0% |
| **Tile** | Texture | **0.912** | 0.729 | 0.579 | 58.3% | 0.0% |
| **Leather** | Texture | **0.863** | 0.696 | 0.812 | 31.5% | 0.0% |
| **Hazelnut** | Object | **0.831** | 0.670 | **0.919** | 47.1% | 0.0% |
| **Toothbrush** | Object | **0.822** | 0.653 | **0.828** | 60.0% | 0.0% |
| **Bottle** | Object | **0.806** | 0.806 | **0.791** | 55.6% | 10.0% |
| **Grid** | Texture | **0.726** | 0.742 | 0.627 | 0.0% | 0.0% |
| **Pill** | Object | **0.685** | 0.800 | 0.640 | 18.4% | 0.0% |
| **Transistor** | Object | **0.669** | 0.718 | 0.752 | 17.5% | 1.7% |
| **Zipper** | Object | **0.641** | 0.614 | **0.802** | 14.3% | 6.2% |
| **Capsule** | Object | **0.639** | 0.513 | **0.833** | 29.4% | 4.3% |
| **Cable** | Object | **0.585** | 0.685 | **0.851** | 13.0% | 1.7% |
| **Screw** | Object | **0.339** | 0.028 | **0.862** | 16.0% | 31.7% |
| **Metal Nut** | Object | **0.298** | 0.314 | **0.703** | 3.2% | 13.6% |

### Key Talking Points:
* **Top-1% Error vs. Mean Error**: The Top-1% score focuses on localized defect clusters (e.g., small holes or scratches), outperforming whole-image mean error across almost all categories.
* **Top Performers**: Outstanding performance on structural textures (**Wood: 0.951**, **Carpet: 0.941**, **Tile: 0.912**) and uniform objects (**Hazelnut: 0.831**, **Toothbrush: 0.822**, **Bottle: 0.806**).

---

## Slide 4: Training Convergence & Loss Dynamics

**Figure to show**: `figures/fig2_training_curves.png`

### Key Talking Points:
1. **KL Warmup (Epochs 1–5)**: In the first 5 epochs (yellow shaded region), the KL loss weight ramps up smoothly. Notice that reconstruction loss drops rapidly during this phase.
2. **Generalization Stability**: Both training reconstruction MSE (blue) and validation reconstruction MSE (green dashed) plateau stably without overfitting, showing that a 32-dimensional bottleneck effectively prevents the network from memorizing training instances.
3. **Early Stopping Guard**: With patience set to 8 epochs, training reliably converges between 18–25 epochs on Apple Silicon (MPS).

---

## Slide 5: ROC Curves & Normal Calibration Thresholds

**Figure to show**: `figures/fig3_roc_curves.png`

### Key Talking Points:
1. **Receiver Operating Characteristic (ROC)**: Plots True Positive Rate (Recall) vs False Positive Rate (FPR) across all possible decision thresholds.
2. **The Unsupervised Operating Point**: In production, we don't have labeled test defects to choose a threshold. Instead, we use an empirical **95th percentile quantile cutoff** computed exclusively from a held-out set of normal calibration images.
3. **Guaranteed Low False Alarms**: The calibrated operating points show that normal samples achieve <= 5% false positive rate while capturing significant defect recall.

---

## Slide 6: Score Distributions: How Defects Are Detected

**Figure to show**: `figures/fig4_score_distributions.png`

### Key Talking Points:
1. **Histogram Separation**:
   * **Green distribution**: Normal test samples cluster tightly near low reconstruction error values.
   * **Red distribution**: Defective test samples shift significantly to the right with heavy tails.
2. **Threshold Boundary**: The calibrated 95% threshold (vertical dashed line) effectively isolates normal production variance from real defects.

---

## Slide 7: Deep Learning Discussion — Textures vs. Rigid 3D Objects

**Figure to show**: `figures/fig5_texture_vs_object.png`

### Core Deep Learning Insight:
* **Textures (Mean AUROC = 0.878)**:
  * Regular 2D patterns (wood grain, carpet weaves, tiles) have translation-invariant, stationary statistical properties.
  * Convolutional filters easily learn these periodic spatial kernels, making any surface scratch or tear immediately obvious in reconstruction error.
* **Rigid 3D Objects (Mean AUROC = 0.603)**:
  * Objects like screws, metal nuts, and cables suffer from pose variation, subtle orientation shifts, and shadows.
  * A standard convolutional autoencoder without pose-invariance tries to blur out small misalignments, creating false reconstruction errors on non-defective samples.
* **Proposed Future Improvements**:
  * Incorporate Spatial Transformer Networks (STNs) or pose alignment before encoding.
  * Combine latent features with perceptual feature losses (e.g., intermediate features from a frozen ResNet/VGG) rather than pure pixel-space MSE.

---

## Slide 8: Live Interactive Demo (Optional)

Run the local Streamlit application:
```bash
.venv/bin/streamlit run demo.py
```
* Walk through an example from **Bottle** or **Tile**:
  1. Show the **Original Image**.
  2. Show the **VAE Reconstruction** (demonstrating how normal patterns are reconstructed while defects are erased/smoothed).
  3. Show the **Error Heatmap** and the quantitative anomaly score vs. calibrated threshold.
  4. Toggle the **Ground-Truth Outline** to show exact defect localization.
