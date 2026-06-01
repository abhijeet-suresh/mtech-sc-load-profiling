# Load Profiling with Deep Clustering & K-medoids

**MTech Semester 2 | Scientific Computing (SC) Project**  
**Based on**: Eskandarnia et al., "An embedded deep-clustering-based load profiling framework" (2022)  
**Key Modification**: K-medoids initialization instead of K-means

---

## Overview

This project implements a deep-clustering-based load profiling framework for smart meter data. Given daily energy consumption time series from multiple households, the system learns compact latent representations using a **Variational Autoencoder (VAE)**, then clusters households into distinct consumption profiles using **Improved Deep Embedded Clustering (IDEC)** with **K-medoids initialization**.

The primary contribution relative to the paper is replacing K-means with K-medoids for cluster initialization — making cluster centers interpretable as actual household consumption patterns rather than abstract centroids.

---

## Dataset

**UK REFIT Smart Meter Dataset**  
- 20 households (19 after outlier filtering)
- 322 days × 10 features per day = **3,220 time points per household**
- Daily aggregated electricity consumption (kWh)
- Data not included in repo (stored on Google Drive for Colab use)

One sample cleaned file is included for reference:
- `House_8_daily_cleaned.csv` — preprocessed daily data for Household 8

---

## Pipeline

The implementation follows a 9-block pipeline:

```
Block 1: Data Loading & Aggregation      (20 UK REFIT household CSVs)
Block 2: Outlier Removal                 (IQR method)
Block 3: Normalisation                   (StandardScaler)
Block 4: VAE Pretraining                 (Encoder-Decoder, latent_dim=3, 500 epochs)
Block 5: K-medoids Initialisation        (Optimal k via Silhouette Index, k=2..7)
Block 6: IDEC Training                   (Joint reconstruction + clustering loss, 200 epochs)
Block 7: Optimal Cluster Selection       (Elbow + SI evaluation)
Block 8: Load Profile Construction       (Per-cluster average consumption curves)
Block 9: Visualisation & Evaluation      (t-SNE, load curves, SI comparison)
```

### Architecture

```
Input (19 × 3220)
    ↓
Encoder: [3220 → 64 → latent_dim=3]
    ↓
Latent Space (19 × 3)
    ↓  ← K-medoids initialisation
    ↓
IDEC Joint Training
  Loss = 0.1 × MSE_reconstruction + 0.9 × KL_clustering
    ↓
Cluster Assignments + Load Profiles
```

**VAE total parameters**: 416,090  
**Text encoder**: PyTorch, trained on CPU / Google Colab GPU

---

## Results

### VAE Pretraining

| Epoch | Loss   |
|-------|--------|
| 0     | 1.1343 |
| 100   | 0.5768 |
| 200   | 0.3857 |
| 300   | 0.2833 |
| 400   | 0.2408 |
| **500 (final)** | **0.2408** |

### Clustering Results

**Optimal clusters**: k = 2

| Metric | Value |
|--------|-------|
| Initial SI — K-medoids only | 0.3479 |
| **Final SI — after IDEC** | **0.4051** |
| Improvement | +16.4% |
| SI in original space | 0.0080 |

**Cluster distribution**:

| Cluster | Households | % |
|---------|-----------|---|
| Cluster 0 | 11 | 57.9% |
| Cluster 1 | 8  | 42.1% |

**Load profile statistics (normalised)**:

| Cluster | Mean (kWh) | Std (kWh) | Min    | Max    |
|---------|-----------|-----------|--------|--------|
| 0       | 0.0243    | 0.3243    | -0.984 | 1.411  |
| 1       | 0.0253    | 0.3865    | -1.069 | 2.937  |

### K-medoids vs K-means Comparison

| Aspect | K-means | K-medoids (this project) |
|--------|---------|--------------------------|
| Cluster centres | Abstract mean vector | Actual household pattern |
| Robustness to outliers | Low | High |
| Interpretability | Low | High |
| Small dataset stability | Moderate | Better |

---

## Repository Structure

```
SC/
├── SC_VAE_OG_PIMP.ipynb            # Most recent full implementation (Mar 29, best outputs)
├── SC_VAE_actual_OG.ipynb          # Apr 2 version
├── SC_VAE_CLEANED.ipynb            # Clean structured implementation
├── SC_VAE_OG.ipynb                 # March 25 version
├── SC_VAE.ipynb                    # Original full notebook (Feb 23)
├── SC_VAE_OG.ipynb - Colab.pdf     # Colab PDF export
├── SC_VAE_OG1234.ipynb - Colab.pdf # Colab PDF export
├── SC_VAE_OG_2apr.pdf              # April PDF export
│
├── files/
│   ├── SC_VAE_Kmedoids_Complete.ipynb   # Complete integration notebook
│   ├── load_profiling_complete.py       # Standalone Python module (1100+ lines)
│   ├── IMPLEMENTATION_GUIDE.md          # Full pipeline documentation
│   ├── PROJECT_SUMMARY.md              # Executive summary & expected results
│   └── QUICK_REFERENCE.md              # Hyperparameters & quick-start
│
├── House_8_daily_cleaned.csv       # Sample preprocessed household data
├── base_paper.pdf                  # Reference: Eskandarnia et al. (2022)
├── loss_functions_formulas.pdf     # Mathematical reference
├── rev1.drawio.png                 # Architecture / review diagram
├── REVIEW1.drawio                  # Editable diagram source
└── Scientific First Review.txt    # First review notes & structure
```

**Not in repo (on Google Drive):**
- Full UK REFIT dataset (20 household CSVs)
- Outlier-removed and normalised versions

---

## Setup & Requirements

### Google Colab (recommended)
The notebooks are designed for Google Colab with data on Google Drive. Mount your Drive and update the `input_path` variable to point to your UK REFIT household CSVs.

### Local Setup
```bash
pip install torch torchvision
pip install numpy pandas scikit-learn matplotlib seaborn
pip install kmedoids scikit-learn-extra
pip install torchinfo
```

---

## How to Run

### Recommended entry point

Open **`SC_VAE_OG_PIMP.ipynb`** in Google Colab — this is the most complete version with all outputs.

### Using the standalone module

```python
from files.load_profiling_complete import run_complete_pipeline
import pandas as pd

results = run_complete_pipeline(
    X=X,                      # (19, 3220) preprocessed data
    timestamps=timestamps,
    latent_dim=3,
    clustering_mode='IDEC',
    pretrain_epochs=500,
    cluster_epochs=200,
    k_range=range(2, 7),
    lambda_recon=0.1
)
```

### Notebook guide

| Notebook | Purpose |
|----------|---------|
| `SC_VAE_OG_PIMP.ipynb` | Full pipeline, latest results, all visualizations |
| `SC_VAE_CLEANED.ipynb` | Clean structured version with markdown explanations |
| `files/SC_VAE_Kmedoids_Complete.ipynb` | Integration notebook with modular block structure |
| `SC_VAE_actual_OG.ipynb` | April 2 iteration |

---

## Key Findings

- **K-medoids + IDEC achieves SI = 0.4051**, a +16.4% improvement over K-medoids initialization alone (0.3479).
- **Optimal k = 2** for the 19-household REFIT subset — a binary split into moderate vs. high-variability consumers.
- **Latent space SI (0.4051) >> original space SI (0.0080)** — confirms that the VAE's latent space captures meaningful structure the raw time series doesn't express directly.
- **K-medoids advantage**: For small datasets (n=19), using actual medoid households as cluster centres avoids the instability of K-means centroids and makes results directly interpretable.
- VAE converges well with a simple 3-neuron bottleneck (loss 1.13 → 0.24), showing the consumption patterns are compressible into 3 dimensions.

---

## References

- Eskandarnia, E., Al-Ammal, H. M., & Ктеба, E. (2022). *An embedded deep-clustering-based load profiling framework*. Sustainable Cities and Society.
- UK REFIT Smart Meter Dataset: Murray et al. (2015)
