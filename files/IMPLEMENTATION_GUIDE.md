# Enhanced Load Profiling Framework - Implementation Guide
## Using K-medoids for Deep Clustering

---

## 📋 Overview

This implementation extends your existing VAE-based load profiling work with:
- **K-medoids** clustering (instead of K-means) for more robust initialization
- **IDEC** (Improved Deep Embedded Clustering) for joint optimization
- Complete pipeline from raw data to final load profiles

---

## 🔄 Pipeline Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│  BLOCKS 1-4: YOUR EXISTING WORK ✅                               │
│  - Data Preprocessing                                           │
│  - VAE Architecture (Encoder-Decoder)                           │
│  - Pretraining (500 epochs)                                     │
│  - Latent Space Extraction (shape: 19 × 3)                      │
└─────────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────────┐
│  BLOCK 5: K-MEDOIDS INITIALIZATION 🆕                            │
│  - Try k = 2 to 7 clusters                                      │
│  - Calculate Silhouette Index for each k                       │
│  - Use elbow method to find optimal k                          │
│  - Initialize cluster centers (medoids, not means!)            │
└─────────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────────┐
│  BLOCK 6: DEEP EMBEDDED CLUSTERING (IDEC) 🆕                     │
│  - Initialize DEC layer with K-medoids centers                 │
│  - Joint optimization:                                          │
│    • Loss = λ·Reconstruction + (1-λ)·Clustering                 │
│    • λ = 0.1 for IDEC (paper recommendation)                    │
│  - Train for 200-600 epochs (fewer for small datasets)         │
│  - Update target distribution every 50 epochs                  │
└─────────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────────┐
│  BLOCK 7-9: EVALUATION & LOAD PROFILES 🆕                        │
│  - Extract final cluster assignments                           │
│  - Calculate Silhouette Index (latent + original space)        │
│  - Construct cluster-wise average load profiles                │
│  - Visualize and compare load curves                           │
└─────────────────────────────────────────────────────────────────┘
```

---

## 🔧 Key Differences: K-medoids vs K-means

| Aspect | K-means | K-medoids (Our Choice) |
|--------|---------|------------------------|
| **Center Type** | Mean of points | Actual data point (medoid) |
| **Robustness** | Sensitive to outliers | Robust to outliers |
| **Distance Metric** | Euclidean only | Any distance metric |
| **Interpretability** | Abstract centroid | Real household pattern |
| **Computational Cost** | O(n·k·i) | O(n²·k·i) |

**Why K-medoids for load profiling?**
1. ✅ Medoids are actual household patterns (interpretable)
2. ✅ More robust to anomalous consumption data
3. ✅ Better for smart meter data with irregular patterns

---

## 📊 Expected Results (Based on Paper)

### Dataset: London Smart Meter (5562 households)
| Method | Silhouette Index | Notes |
|--------|------------------|-------|
| K-means | 0.084 | Classical baseline |
| Hierarchical | 0.464 | Better separation |
| **DEC** | **0.593** | Deep clustering (K-means init) |
| **IDEC** | **0.634** | With reconstruction |
| **DynAE** | **0.634** | Best (feature drift control) |

### Your Dataset: UK REFIT (19 households)
- Expected optimal k: 3-5 clusters
- Expected SI improvement: 0.3 → 0.6+ after IDEC
- Small dataset → use fewer epochs (200 vs 600)

---

## 🚀 Quick Start Guide

### Step 1: Install Required Packages
```bash
pip install scikit-learn-extra  # For K-medoids
pip install torch torchinfo
```

### Step 2: Load Your Existing VAE Results
```python
# You already have from your notebook:
# - X: preprocessed data (19, 3220)
# - X_tensor: torch tensor version
# - vae: trained VAE model
# - latent_vectors: encoded representations (19, 3)
```

### Step 3: Run K-medoids Initialization
```python
from sklearn_extra.cluster import KMedoids
from sklearn.metrics import silhouette_score

# Find optimal k
silhouette_scores = {}
for k in range(2, 8):
    kmedoids = KMedoids(n_clusters=k, random_state=42, 
                       method='pam', init='k-medoids++')
    labels = kmedoids.fit_predict(latent_vectors)
    si = silhouette_score(latent_vectors, labels)
    silhouette_scores[k] = si
    print(f"k={k}: SI={si:.4f}")

# Select optimal k (highest SI or elbow point)
optimal_k = max(silhouette_scores, key=silhouette_scores.get)
```

### Step 4: Build IDEC Model
```python
class DeepClusteringLayer(nn.Module):
    def __init__(self, n_clusters, latent_dim, alpha=1.0):
        super().__init__()
        self.cluster_centers = nn.Parameter(
            torch.zeros(n_clusters, latent_dim)
        )
    
    def soft_assignment(self, z):
        # Student's t-distribution
        distances = torch.sum(
            (z.unsqueeze(1) - self.cluster_centers) ** 2, dim=2
        )
        q = 1.0 / (1.0 + distances / self.alpha)
        q = q ** ((self.alpha + 1.0) / 2.0)
        return q / torch.sum(q, dim=1, keepdim=True)
```

### Step 5: Train IDEC
```python
# Initialize with K-medoids centers
kmedoids = KMedoids(n_clusters=optimal_k, random_state=42)
kmedoids.fit(latent_vectors)
clustering_layer.cluster_centers.data = torch.tensor(
    kmedoids.cluster_centers_
)

# Define loss: L = 0.1·MSE + 0.9·KL
def idec_loss(x, x_recon, q, p):
    L_r = nn.MSELoss()(x_recon, x)
    L_c = nn.KLDivLoss(reduction='batchmean')(q.log(), p)
    return 0.1 * L_r + 0.9 * L_c

# Train (200 epochs for small dataset)
optimizer = optim.SGD(model.parameters(), lr=0.001, momentum=0.9)
for epoch in range(200):
    # ... training loop
```

### Step 6: Extract Load Profiles
```python
# Get final clusters
labels = torch.argmax(q, dim=1).numpy()

# Calculate cluster-wise averages
load_profiles = {}
for k in range(optimal_k):
    cluster_data = X[labels == k]
    load_profiles[k] = np.mean(cluster_data, axis=0)
```

---

## 📈 Hyperparameters (From Paper)

### Pretraining (Autoencoder)
- **Learning rate**: 0.0005 (paper found better than 0.001)
- **Optimizer**: Adam
- **Epochs**: 100-500 (100 for small datasets)
- **Batch size**: 256 (or full batch for <100 samples)

### Clustering (IDEC)
- **Learning rate**: 0.001
- **Optimizer**: SGD with momentum=0.9
- **Epochs**: 200-600 (200 for small, 600 for large)
- **Lambda (λ)**: 
  - DEC: 0 (no reconstruction)
  - IDEC: 0.1 (small reconstruction weight)
  - DynAE: dynamic schedule
- **Update interval**: 50-140 epochs (update target distribution)
- **Alpha (α)**: 1.0 (Student's t-distribution parameter)

---

## 🎯 Evaluation Metrics

### 1. Silhouette Index
```python
from sklearn.metrics import silhouette_score

# In latent space
si_latent = silhouette_score(z_numpy, labels)

# In original space
si_original = silhouette_score(X, labels)
```

**Interpretation:**
- SI ∈ [-1, 1]
- SI > 0.5: Good separation
- SI > 0.7: Strong separation
- SI < 0: Poor clustering

### 2. Load Curve Quality (Visual Inspection)
✅ **Good load profiles:**
- Distinct patterns between clusters
- Smooth curves (not noisy)
- Interpretable consumption behaviors

❌ **Poor load profiles:**
- Overlapping curves
- Random/noisy patterns
- No clear behavioral differences

### 3. Cluster Validity
- **Balanced distribution**: No cluster < 5% of data
- **Stable assignments**: Consistent across runs
- **Interpretable patterns**: Real-world meaning

---

## 🐛 Common Issues & Solutions

### Issue 1: Poor Silhouette Index
**Symptoms:** SI < 0.3
**Solutions:**
1. Increase latent dimension (try 10, 50, 100)
2. Pretrain autoencoder longer (500 epochs)
3. Try different k values
4. Check data normalization

### Issue 2: Collapsed Clusters
**Symptoms:** All points in 1-2 clusters
**Solutions:**
1. Reduce lambda (more weight on clustering)
2. Update target distribution more frequently
3. Initialize with better K-medoids results
4. Check for numerical instabilities

### Issue 3: Noisy Load Profiles
**Symptoms:** Irregular, spiky load curves
**Solutions:**
1. Smooth input data (moving average)
2. Remove outlier households
3. Increase number of households per cluster
4. Resample to daily/weekly averages

### Issue 4: Training Instability
**Symptoms:** Loss oscillates wildly
**Solutions:**
1. Lower learning rate (0.0005 instead of 0.001)
2. Use gradient clipping
3. Reduce batch size
4. Add weight decay (L2 regularization)

---

## 📚 Code Organization

```
project/
├── data_preprocessing.py      # Blocks 1-2
├── vae_model.py              # Block 3-4 (your existing work)
├── kmedoids_init.py          # Block 5
├── idec_clustering.py        # Block 6
├── load_profile_builder.py   # Block 7-8
├── evaluation.py             # Block 9
├── visualization.py          # Plotting utilities
└── main_pipeline.py          # Complete workflow
```

---

## 🔬 Experimental Variations to Try

1. **Different Latent Dimensions**
   - Try: 3, 10, 50, 100
   - Trade-off: compression vs information retention

2. **Clustering Algorithms**
   - K-medoids (PAM) ✅ (your implementation)
   - K-medoids (Clara) for large datasets
   - Hierarchical K-medoids

3. **Loss Weights**
   - DEC: λ = 0 (clustering only)
   - IDEC: λ = 0.1 (balanced)
   - Custom: λ = 0.3 (more reconstruction)

4. **Architecture Variants**
   - Deeper: [input, 2000, 1000, 500, 365, 100]
   - Shallower: [input, 500, 100, 50]
   - Your VAE: [input, 64, 3] (current)

---

## 📖 References

1. **Base Paper:**
   Eskandarnia et al. (2022). "An embedded deep-clustering-based load profiling framework." 
   Sustainable Cities and Society, 78, 103618.

2. **DEC:**
   Xie et al. (2016). "Unsupervised deep embedding for clustering analysis." ICML.

3. **IDEC:**
   Guo et al. (2017). "Improved deep embedded clustering with local structure preservation." IJCAI.

4. **K-medoids:**
   Kaufman & Rousseeuw (1990). "Finding Groups in Data: An Introduction to Cluster Analysis."

---

## ✅ Validation Checklist

Before submitting your project:

- [ ] Data preprocessing complete (normalization, missing values)
- [ ] VAE successfully pretrained (loss converges)
- [ ] Latent representations extracted (shape: n_households × latent_dim)
- [ ] K-medoids tested for k=2 to 7
- [ ] Silhouette Index calculated for each k
- [ ] Optimal k selected using elbow method
- [ ] IDEC model initialized with K-medoids centers
- [ ] Training loss decreases (both reconstruction + clustering)
- [ ] Final Silhouette Index > 0.5
- [ ] Load profiles visually distinct
- [ ] Cluster distribution balanced (no cluster <5%)
- [ ] All figures labeled and interpretable
- [ ] Code documented and organized

---

## 🎓 Project Deliverables

1. **Jupyter Notebook** (provided: `SC_VAE_Kmedoids_Complete.ipynb`)
   - All code cells with outputs
   - Visualizations embedded
   - Markdown explanations

2. **Python Module** (provided: `load_profiling_complete.py`)
   - Reusable classes and functions
   - Complete pipeline implementation

3. **Results Summary**
   - Optimal k value
   - Silhouette Index (before/after IDEC)
   - Load profile visualizations
   - Cluster distributions

4. **Comparison with Paper**
   - Your results vs paper's benchmarks
   - Discussion of differences (dataset size, etc.)

---

## 🚀 Next Steps

1. **Run the notebook** with your actual data
2. **Tune hyperparameters** if results are poor
3. **Compare with classical methods** (optional):
   - Plain K-medoids (no deep learning)
   - Hierarchical clustering
   - GMM
4. **Analyze load profiles** for real-world insights
5. **Document findings** in project report

---

**Good luck with your Scientific Computing project! 🎉**
