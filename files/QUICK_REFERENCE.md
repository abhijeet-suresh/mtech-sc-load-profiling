# Load Profiling K-medoids Quick Reference

## 📋 At a Glance

```
YOUR WORK (Blocks 1-4) ✅          NEW IMPLEMENTATION (Blocks 5-9) 🆕
━━━━━━━━━━━━━━━━━━━━━━━          ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Data: 19 households                Block 5: K-medoids Init
Time: 3,220 points                 ├─ Test k=2 to 7
VAE: [3220→64→3→64→3220]          ├─ Calculate SI for each k
Latent: (19, 3)                    └─ Select optimal k (elbow)
Loss: 0.25 (converged)             
                                   Block 6: IDEC Training
                                   ├─ Joint optimization
                                   ├─ Loss = 0.1·MSE + 0.9·KL
                                   └─ Train 200 epochs
                                   
                                   Block 7-9: Evaluation
                                   ├─ Extract clusters
                                   ├─ Build load profiles
                                   └─ Visualize results
```

## 🎯 Critical Hyperparameters

| Stage | Parameter | Value | Why |
|-------|-----------|-------|-----|
| VAE Pretrain | Learning rate | 0.0005 | Paper found better convergence |
| VAE Pretrain | Epochs | 100-500 | Your 500 is good ✓ |
| K-medoids | Method | PAM | Robust initialization |
| K-medoids | Init | k-medoids++ | Smart seeding |
| IDEC | Learning rate | 0.001 | Paper recommendation |
| IDEC | Optimizer | SGD+momentum | Better than Adam for clustering |
| IDEC | Lambda (λ) | 0.1 | IDEC standard |
| IDEC | Epochs | 200 | Small dataset (600 for large) |
| IDEC | Update interval | 50 | Target dist refresh rate |

## 🚀 Running the Code

### Minimal Example (3 lines)
```python
from load_profiling_complete import run_complete_pipeline
results = run_complete_pipeline(X, timestamps, latent_dim=3)
print(f"Optimal k: {results['framework'].best_k}")
```

### With Your VAE (Integration)
```python
# 1. Use your existing latent vectors
from sklearn_extra.cluster import KMedoids

# 2. Find optimal k
kmedoids = KMedoids(n_clusters=4, random_state=42)
labels = kmedoids.fit_predict(latent_vectors)

# 3. Initialize IDEC
idec_model.clustering_layer.cluster_centers.data = torch.tensor(
    kmedoids.cluster_centers_
)

# 4. Train
# ... see notebook for full loop
```

## 📊 Expected Output

### Console Output
```
======================================================================
STAGE 2: FINDING OPTIMAL NUMBER OF CLUSTERS
======================================================================
k= 2 | Silhouette Index: 0.6243
k= 3 | Silhouette Index: 0.6343  ← Maximum
k= 4 | Silhouette Index: 0.5821
k= 5 | Silhouette Index: 0.5321

✓ Optimal number of clusters: k = 3
  Silhouette Index: 0.6343
======================================================================
```

### Load Profiles (Visual)
```
Cluster 0: Low Consumption
  │ ∙∙∙∙∙∙∙∙∙∙∙∙∙∙∙∙∙∙∙∙∙∙∙∙∙∙∙∙∙∙
  
Cluster 1: Medium with Peaks
  │     ∙∙∙∙∙∙           ∙∙∙∙∙∙
  │  ∙∙∙      ∙∙∙     ∙∙∙      ∙∙∙
  
Cluster 2: High Constant
  │ ∙∙∙∙∙∙∙∙∙∙∙∙∙∙∙∙∙∙∙∙∙∙∙∙∙∙∙∙∙∙
```

## 🐛 Common Errors & Fixes

| Error | Cause | Fix |
|-------|-------|-----|
| `ValueError: n_clusters=5 is > n_samples=19` | k too large | Use k ≤ 7 for your data |
| `RuntimeError: CUDA out of memory` | GPU memory | Use CPU: `X_tensor.cpu()` |
| `ImportError: sklearn_extra` | Package missing | `pip install scikit-learn-extra` |
| SI < 0.3 | Poor separation | Increase latent_dim or epochs |
| All in one cluster | Collapsed | Reduce lambda to 0.05 |

## 📈 Interpreting Results

### Silhouette Index (SI)
- **> 0.7**: Excellent separation
- **0.5-0.7**: Good separation ← Your target
- **0.3-0.5**: Moderate separation
- **< 0.3**: Poor separation

### Cluster Distribution
✅ Good: Each cluster 10-50% of data
⚠️ Okay: Some clusters 5-60%
❌ Bad: One cluster >80% (collapsed)

### Load Curves
✅ Good: Distinct patterns, smooth curves
⚠️ Okay: Some overlap, minor noise
❌ Bad: All curves identical or very noisy

## 🔢 Key Formulas

### Soft Assignment (Student's t)
```
q_ij = (1 + ||z_i - μ_j||²)^(-1)
     ───────────────────────────
          Σ_j'(1 + ||z_i - μ_j'||²)^(-1)
```

### Target Distribution
```
p_ij = q_ij²/Σ_i q_ij
     ─────────────────
       Σ_j'(q_ij'²/Σ_i q_ij')
```

### IDEC Loss
```
L = 0.1 × MSE(X, X_recon) + 0.9 × KL(P||Q)
```

## 🎯 Success Metrics

| Metric | Target | Your Result |
|--------|--------|-------------|
| Optimal k | 3-5 | ___ |
| Final SI | > 0.5 | ___ |
| SI Improvement | > +0.2 | ___ |
| Training time | < 5 min | ___ |
| Clusters balanced | Yes | ___ |
| Curves distinct | Yes | ___ |

## 📁 File Checklist

- [ ] `PROJECT_SUMMARY.md` - This summary
- [ ] `IMPLEMENTATION_GUIDE.md` - Full documentation
- [ ] `SC_VAE_Kmedoids_Complete.ipynb` - Runnable notebook
- [ ] `load_profiling_complete.py` - Complete implementation
- [ ] Your existing notebook with VAE
- [ ] Your preprocessed data files

## 🏁 Final Steps

1. **Upload notebook** to Google Colab
2. **Run Block 5** (K-medoids) → Get optimal k
3. **Run Block 6** (IDEC) → Train 200 epochs
4. **Run Block 7-9** (Evaluation) → Get results
5. **Save visualizations** → For report
6. **Document findings** → Write report

---

**Time estimate:** 10-15 minutes to run complete pipeline

**Expected SI improvement:** 0.4 → 0.6+ (50% better than K-means!)
