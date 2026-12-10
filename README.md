# Can Synthetic Data Replace Real Data?

A comprehensive generative AI benchmarking project for evaluating whether synthetic images can effectively supplement or replace real training data.

The project investigates synthetic image generation, image quality, diversity, distribution fidelity, downstream classification performance, data efficiency, and robustness using multiple generative architectures and controlled experiments. 

It demonstrates an end-to-end experimental framework combining generative modelling, deep learning, statistical evaluation, and synthetic data analysis.

### For the output zip file, visit my Kaggle Notebook.

---

## Kaggle Notebook and Write-Up

The original notebook is available on [Kaggle](https://www.kaggle.com/code/utkarshjain76/can-synthetic-data-replace-real-data).

The notebook is designed to run on Kaggle and Google Colab with GPU acceleration. It includes configurable execution profiles for smoke testing, exploratory experiments, and larger benchmark runs.

The experiments use CIFAR-10 as the primary dataset and Fashion-MNIST as a secondary evaluation domain.
 
Read out the full interesting mathematical logic behind the above notebook on [Kaggle](https://kaggle.com/writeups/utkarshjain76/can-synthetic-data-replace-real-data)

---

## Project Overview

This project investigates whether artificially generated images can improve machine learning performance while preserving the diversity and characteristics of real-world data.

Synthetic data offers potential advantages when real data collection is expensive, privacy-sensitive, or difficult for rare classes. However, visual realism does not necessarily translate into better downstream model performance.

The primary research question is:

> **Can synthetic images improve learning on unseen real images without sacrificing diversity, representation, or robustness?**

The project evaluates multiple generative models and compares real-only, synthetic-only, and hybrid training strategies under controlled experimental conditions.

---

## Features

- Conditional Variational Autoencoder (VAE)
- Deep Convolutional GAN (DCGAN)
- Denoising Diffusion Probabilistic Model (DDPM)
- Conditional synthetic image generation
- Real vs Synthetic data comparison
- Synthetic data augmentation
- Synthetic-only model training
- Dataset imbalance and class balancing
- Synthetic data quality evaluation
- Diversity and distribution analysis
- Synthetic data quantity experiments
- Diffusion sampling analysis
- Latent-space visualization
- Memorization and duplicate inspection
- Feature distribution comparison
- Downstream classification evaluation
- Model robustness testing
- Statistical significance analysis
- Automated benchmark reports and visualizations

---

## Datasets

The project uses two image classification datasets:

### CIFAR-10

CIFAR-10 is the primary dataset and contains 60,000 RGB images across 10 classes.

- 50,000 training images
- 10,000 test images
- 10 image classes
- Image resolution: 32 × 32

### Fashion-MNIST

Fashion-MNIST is used as a secondary evaluation domain to investigate whether experimental observations extend beyond natural images.

- 60,000 training images
- 10,000 test images
- 10 clothing categories
- Original grayscale images resized to 32 × 32 and replicated across three channels

Both datasets use stratified training and validation partitions. Official test images are kept separate from generator training and model selection.

---

## Generative Models

The benchmark evaluates three conditional generative architectures.

### Conditional Variational Autoencoder (VAE)

Learns a latent representation of the training images and generates new samples by decoding latent vectors conditioned on class labels.

### Deep Convolutional Generative Adversarial Network (DCGAN)

Uses generator and discriminator networks trained adversarially to generate synthetic images resembling the real training distribution.

### Denoising Diffusion Probabilistic Model (DDPM)

Learns to predict noise added to training images and generates new images through iterative denoising using a deterministic DDIM-style sampling procedure.

All three architectures are implemented within the notebook without requiring large pretrained generative-model checkpoints.

---

## Experimental Workflow

```text
Real Image Datasets
        │
        ▼
Dataset Selection & Preprocessing
        │
        ▼
Exploratory Data Analysis
        │
        ▼
Generative Model Training
        │
        ├── Conditional VAE
        ├── DCGAN
        └── DDPM
        │
        ▼
Synthetic Image Generation
        │
        ▼
Synthetic Data Evaluation
        │
        ├── Image Quality
        ├── Diversity
        ├── Distribution Fidelity
        └── Memorization Analysis
        │
        ▼
Downstream Classifier Training
        │
        ├── Real-only
        ├── Synthetic-only
        ├── Real + Synthetic
        └── Conventional Augmentation
        │
        ▼
Performance & Robustness Evaluation
        │
        ▼
Statistical Analysis
        │
        ▼
Benchmark Results & Research Findings
```

---

## Experiments

The notebook investigates multiple research dimensions through controlled experiments.

### Synthetic Data Augmentation

Compares real-only training, conventional augmentation, synthetic-only training, and combinations of real and synthetic images.

### Synthetic Data Quantity

Investigates how different synthetic-to-real data ratios influence downstream performance using fixed-real and fixed-total dataset configurations.

### Class Imbalance

Examines whether class-conditional generation can improve minority-class representation and classification performance compared with oversampling and conventional augmentation.

### Image Quality and Diversity

Evaluates synthetic image quality and diversity using feature-based distribution metrics, including Fréchet Feature Distance (FFD) and polynomial Maximum Mean Discrepancy (MMD).

### Diffusion Sampling Analysis

Studies the relationship between diffusion denoising steps, generation latency, memory consumption, distribution distance, and downstream performance.

### Latent-Space Analysis

Investigates VAE latent representations through image reconstruction, within-class interpolation, and Principal Component Analysis (PCA).

### Downstream Performance and Robustness

Evaluates classifier performance on clean and synthetically corrupted images to investigate whether synthetic augmentation improves robustness.

### Real vs Synthetic Feature Distributions

Uses a shared PCA projection to visualize the relationship between real and generated feature distributions.

### Memorization and Duplicate Inspection

Investigates potential synthetic-data memorization through exact image hashes and nearest-neighbour comparisons against real training images.

### Synthetic Sample Selection

Compares random, confidence-based, diversity-based, and combined filtering strategies for selecting synthetic training samples.

---

## Evaluation Metrics

The project evaluates synthetic data across multiple dimensions.

### Image Quality and Distribution

- Fréchet Feature Distance (FFD)
- Polynomial Maximum Mean Discrepancy (MMD)
- Structural Similarity Index (SSIM) for paired reconstructions

### Diversity and Representation

- Feature-space nearest-neighbour distances
- PCA-based feature distribution analysis
- Class-conditional representation analysis
- Duplicate and memorization inspection

### Downstream Performance

- Accuracy
- F1-score
- Balanced Accuracy
- Per-class Recall
- Confusion Matrix

### Computational Efficiency

- Generator training time
- Synthetic image generation time
- Peak GPU memory consumption
- Diffusion sampling latency

### Statistical Evaluation

- Paired bootstrap confidence intervals
- Exact McNemar test
- Performance variation across classifier seeds

**Note:** FFD and polynomial MMD are domain-specific feature-space measures and should not be interpreted as standard Inception FID or KID scores.

---

## Installation

Clone the repository:

```bash
git clone https://github.com/<your_username>/synthetic-data-benchmark.git
```

Navigate to the project:

```bash
cd synthetic-data-benchmark
```

Install the required dependencies:

```bash
pip install numpy pandas matplotlib torch torchvision scikit-learn scipy tqdm
```

---

## Running the Project

Open the notebook using Jupyter:

```bash
jupyter notebook
```

Alternatively, upload the notebook to Google Colab or Kaggle.

### Execution Profiles

The notebook provides three execution profiles:

- `smoke`: Small-scale execution for checking the experimental pipeline.
- `pilot`: Default exploratory configuration.
- `full`: Larger sample sizes, additional training updates, and multiple classifier seeds.

GPU acceleration is recommended for meaningful experimental runs. CPU execution automatically switches to smoke-test settings.

Internet access is required when downloading datasets unless the datasets are already available locally.

---

## Output

The experiments generate:

- Synthetic image samples and visual galleries
- Trained generative-model checkpoints
- Generator training-loss records
- Image quality and diversity metrics
- Downstream classification results
- Synthetic data ratio comparisons
- Robustness evaluation results
- Per-class performance metrics
- Statistical comparison reports
- PCA and latent-space visualizations
- Memorization and nearest-neighbour analysis
- Consolidated benchmark leaderboard
- Environment and experiment configuration records

The generated artifacts are stored in the `synthetic_benchmark` output directory.

---

## Technologies Used

- Python
- PyTorch
- Torchvision
- NumPy
- Pandas
- Scikit-learn
- SciPy
- Matplotlib
- Jupyter Notebook
- CIFAR-10
- Fashion-MNIST

---

## Limitations

- The generative architectures are relatively small and may be undertrained.
- Generator training is not independently replicated across multiple seeds.
- Feature-based image quality metrics depend on the reference encoder.
- Nearest-neighbour similarity and exact hashing cannot conclusively establish the absence of memorization.
- The secondary Fashion-MNIST experiment does not repeat every analysis.
- The robustness perturbations are controlled experiments, not the official CIFAR-10-C benchmark.
- Larger-scale experiments require substantial computational resources.

The results should therefore be interpreted as exploratory findings rather than definitive evidence that synthetic data can replace real-world datasets.

---

## Future Improvements

- Integrate pretrained diffusion architectures.
- Evaluate higher-resolution image generation.
- Introduce LPIPS and standard Inception-based FID/KID evaluation.
- Investigate larger and more diverse datasets.
- Perform independent generator training repetitions.
- Explore advanced conditioning mechanisms.
- Integrate privacy-preserving synthetic data generation.
- Investigate synthetic data quality under distribution shifts.
- Evaluate additional data selection and augmentation strategies.
- Extend the benchmark to additional image domains.

---

## References

- [CIFAR-10 Dataset](https://www.cs.toronto.edu/~kriz/cifar.html)
- [Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist)
- [Auto-Encoding Variational Bayes](https://arxiv.org/abs/1312.6114)
- [Generative Adversarial Networks](https://arxiv.org/abs/1406.2661)
- [Deep Convolutional GANs](https://arxiv.org/abs/1511.06434)
- [Denoising Diffusion Probabilistic Models](https://arxiv.org/abs/2006.11239)
- [Denoising Diffusion Implicit Models](https://arxiv.org/abs/2010.02502)
- [Fréchet Inception Distance](https://arxiv.org/abs/1706.08500)
- [Kernel Inception Distance](https://arxiv.org/abs/1801.01401)
- [LPIPS: Learned Perceptual Image Patch Similarity](https://arxiv.org/abs/1801.03924)

---

## License

This project is intended for educational, research, and experimentation purposes.

Dataset redistribution and model checkpoint sharing should follow the applicable dataset and software licensing terms.

---

I am open to collaborations, suggestions, and recommendations for extending this research project.
