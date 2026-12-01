# Project Explanation: Simple Study Guide

This guide explains the entire machine learning pipeline in plain English so you can understand every step and confidently present your final-year project.

---

## 1. Why Unsupervised Anomaly Detection?

In a real factory, 99.9% of products coming off the assembly line are **normal (good)**, and defects can look completely different every time (a crack, a scratch, a stain, a missing piece).

- **Traditional Supervised Learning** needs thousands of labeled examples of *every possible defect*. If a new defect type appears, the model fails.
- **Unsupervised Anomaly Detection (our approach)** only needs **normal images** during training. The model memorizes what "normal" looks like. Anything that looks different from normal is flagged as an **anomaly**.

---

## 2. Step-by-Step Pipeline (Input Image → Defect Localization)

### Step 1: Preprocessing
- We load an image (e.g., a 900×900 bottle photo) and convert it to **RGB**.
- We resize it to **224×224** pixels and normalize the pixel values using the standard **ImageNet mean and standard deviation** so the pretrained neural network sees colors in the exact scale it expects.
- Ground-truth masks (used only for testing/evaluation) are resized using **nearest-neighbor interpolation** so mask values stay strictly `0` (normal) or `1` (defect) without blurry edges.

### Step 2: Pretrained ResNet18 (Transfer Learning)
- **ResNet18** is a Convolutional Neural Network (CNN) already trained on over 1 million ImageNet images.
- We **freeze** ResNet18 (we do *not* retrain it) and use it purely as a **feature extractor** inside `torch.no_grad()`.
- Instead of taking the final classification output ("cat" or "dog"), we tap into two middle layers:
  - **`layer2`**: Outputs a `28×28` grid with `128` features per location (fine textures and edges).
  - **`layer3`**: Outputs a `14×14` grid with `256` features per location (larger shapes and structures).

### Step 3: Patch Embeddings
- We upsample `layer3` from `14×14` to `28×28` and concatenate it with `layer2`.
- Now every cell in the `28×28` grid (`784` cells total) has a **384-dimensional vector** describing that small local region ("patch") of the image.
- Think of this as splitting the bottle image into a 28×28 checkerboard, where each square has a rich 384-number fingerprint.

### Step 4: Building the Normal Memory Bank
- During "training", we pass all **209 normal bottle images** (`train/good`) through ResNet18.
- That produces `209 × 784 = 163,856` normal patch fingerprints.
- Storing and searching 163,856 vectors for every test image would be slow, so we use **Coreset Sampling** (greedy k-center selection) to pick the **10% most diverse, representative patches** (`16,386` patches).
- This compact **Memory Bank** is saved to `models/bottle_patchcore.pt` (~25 MB).

### Step 5: Nearest-Neighbor Search & Anomaly Scoring
- When a new test image arrives, we extract its `784` patch fingerprints.
- For each patch, we find the **closest matching normal patch** in the Memory Bank (using Euclidean distance).
- **Key intuition**:
  - If the patch is normal, there is a very similar patch in the Memory Bank → **small distance**.
  - If the patch contains a crack or contamination, nothing in the normal Memory Bank looks like it → **large distance**.
- The **highest patch distance** in the image becomes the **Image-Level Anomaly Score**.

### Step 6: Threshold Calibration & Defect Localization
- How do we decide if a score is "too high"? We hold out 15% of normal training images as a validation check, score them, and set the **threshold** at the 99th percentile of normal scores (e.g., `1.3544`).
- To show **where** the defect is:
  1. We take the `28×28` grid of patch distances.
  2. We upsample it smoothly back to `224×224` (and original `900×900` if needed) and apply a **Gaussian blur** to remove grid blockiness.
  3. We colorize it into an **Anomaly Heatmap** (blue = normal, red/orange = high anomaly) and overlay it on the original image.
  4. Any pixel above the threshold becomes white (`255`) in the **Predicted Defect Mask**.

---

## 3. Image-Level vs. Pixel-Level Metrics

- **Image-Level Metrics** ask: *"Did we correctly classify the whole bottle as Normal or Defective?"*
  - **Image AUROC (1.0000 on bottle)**: Measures ranking quality across all possible thresholds. `1.0` means every defective bottle scored higher than every normal bottle.
  - **Confusion Matrix (`[[19, 1], [0, 63]]`)**: Out of 83 test bottles, 19/20 normal bottles and 63/63 defective bottles were classified correctly.
- **Pixel-Level Metrics** ask: *"Did the heatmap highlight the exact defective pixels?"*
  - **Pixel AUROC (0.9816 on bottle)**: Compares our continuous anomaly heatmap against the human-annotated ground-truth masks across all pixels.
