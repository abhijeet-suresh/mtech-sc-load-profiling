"""
Enhanced Load Profiling Framework with Deep Clustering
Using K-medoids for initialization (instead of K-means)

This implementation follows the paper's methodology with modifications
to use K-medoids throughout the clustering pipeline.
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score
from sklearn_extra.cluster import KMedoids  # For K-medoids
import seaborn as sns
from typing import Tuple, List, Dict
import warnings
warnings.filterwarnings('ignore')


# ============================================================================
# PART 1: AUTOENCODER ARCHITECTURE (You already have this - VAE)
# ============================================================================

class Autoencoder(nn.Module):
    """
    Deep Autoencoder for dimensionality reduction
    Architecture based on paper recommendations
    """
    def __init__(self, input_dim: int, latent_dim: int = 100):
        super(Autoencoder, self).__init__()
        
        # Encoder: [input_dim -> 2000 -> 1000 -> 500 -> 365 -> latent_dim]
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 2000),
            nn.ReLU(),
            nn.Linear(2000, 1000),
            nn.ReLU(),
            nn.Linear(1000, 500),
            nn.ReLU(),
            nn.Linear(500, 365),
            nn.ReLU(),
            nn.Linear(365, latent_dim),
        )
        
        # Decoder: [latent_dim -> 365 -> 500 -> 1000 -> 2000 -> input_dim]
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 365),
            nn.ReLU(),
            nn.Linear(365, 500),
            nn.ReLU(),
            nn.Linear(500, 1000),
            nn.ReLU(),
            nn.Linear(1000, 2000),
            nn.ReLU(),
            nn.Linear(2000, input_dim),
        )
    
    def encode(self, x):
        return self.encoder(x)
    
    def decode(self, z):
        return self.decoder(z)
    
    def forward(self, x):
        z = self.encode(x)
        reconstructed = self.decode(z)
        return reconstructed, z


# ============================================================================
# PART 2: DEEP EMBEDDED CLUSTERING (DEC/IDEC/DynAE)
# ============================================================================

class DeepEmbeddedClustering(nn.Module):
    """
    Deep Embedded Clustering with K-medoids initialization
    Implements: DEC, IDEC, and DynAE variants
    """
    def __init__(self, autoencoder: Autoencoder, n_clusters: int, 
                 alpha: float = 1.0, clustering_mode: str = 'IDEC'):
        super(DeepEmbeddedClustering, self).__init__()
        
        self.autoencoder = autoencoder
        self.n_clusters = n_clusters
        self.alpha = alpha  # Degrees of freedom for Student's t-distribution
        self.clustering_mode = clustering_mode  # 'DEC', 'IDEC', or 'DynAE'
        
        # Cluster centers (initialized with K-medoids)
        latent_dim = list(autoencoder.encoder.modules())[-2].out_features
        self.cluster_centers = nn.Parameter(torch.zeros(n_clusters, latent_dim))
        
    def initialize_cluster_centers(self, X: torch.Tensor):
        """
        Initialize cluster centers using K-medoids (not K-means)
        This is a key difference from the standard DEC implementation
        """
        print("Initializing cluster centers with K-medoids...")
        
        # Get latent representations
        with torch.no_grad():
            z = self.autoencoder.encode(X)
        
        # Convert to numpy for K-medoids
        z_numpy = z.cpu().numpy()
        
        # Use K-medoids for initialization
        kmedoids = KMedoids(n_clusters=self.n_clusters, random_state=42, 
                           method='pam', init='k-medoids++', max_iter=300)
        kmedoids.fit(z_numpy)
        
        # Set cluster centers
        self.cluster_centers.data = torch.tensor(
            kmedoids.cluster_centers_, 
            dtype=torch.float32
        )
        
        print(f"✓ Initialized {self.n_clusters} cluster centers using K-medoids")
        return kmedoids.labels_
    
    def soft_assignment(self, z: torch.Tensor) -> torch.Tensor:
        """
        Compute soft cluster assignments using Student's t-distribution
        q_ij = (1 + ||z_i - μ_j||²/α)^(-(α+1)/2) / Σ_j'(...)
        """
        # Compute squared distances: ||z_i - μ_j||²
        distances = torch.sum((z.unsqueeze(1) - self.cluster_centers) ** 2, dim=2)
        
        # Student's t-distribution kernel
        q = 1.0 / (1.0 + distances / self.alpha)
        q = q ** ((self.alpha + 1.0) / 2.0)
        
        # Normalize to get probabilities
        q = q / torch.sum(q, dim=1, keepdim=True)
        
        return q
    
    def target_distribution(self, q: torch.Tensor) -> torch.Tensor:
        """
        Compute auxiliary target distribution P
        p_ij = q_ij²/Σ_i q_ij / Σ_j'(q_ij'²/Σ_i q_ij')
        """
        weight = q ** 2 / torch.sum(q, dim=0, keepdim=True)
        p = weight / torch.sum(weight, dim=1, keepdim=True)
        return p
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Forward pass: reconstruction + soft assignments
        """
        reconstructed, z = self.autoencoder(x)
        q = self.soft_assignment(z)
        return reconstructed, z, q


# ============================================================================
# PART 3: LOSS FUNCTIONS
# ============================================================================

def reconstruction_loss(x: torch.Tensor, x_recon: torch.Tensor) -> torch.Tensor:
    """L_r: Mean Squared Error for reconstruction"""
    return nn.MSELoss()(x_recon, x)


def clustering_loss(q: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
    """L_c: KL divergence between Q and P"""
    return nn.KLDivLoss(reduction='batchmean')(q.log(), p)


def combined_loss(x: torch.Tensor, x_recon: torch.Tensor, 
                  q: torch.Tensor, p: torch.Tensor, 
                  lambda_recon: float = 0.1) -> Tuple[torch.Tensor, dict]:
    """
    Combined loss: L = λ·L_r + (1-λ)·L_c
    
    Args:
        lambda_recon: Balance coefficient
            - DEC: λ = 0 (only clustering)
            - IDEC: λ = 0.1 (small reconstruction)
            - DynAE: λ varies dynamically
    """
    L_r = reconstruction_loss(x, x_recon)
    L_c = clustering_loss(q, p)
    L_total = lambda_recon * L_r + (1 - lambda_recon) * L_c
    
    losses = {
        'total': L_total.item(),
        'reconstruction': L_r.item(),
        'clustering': L_c.item()
    }
    
    return L_total, losses


# ============================================================================
# PART 4: TRAINING PIPELINE
# ============================================================================

class LoadProfilingFramework:
    """
    Complete load profiling framework with deep clustering
    """
    def __init__(self, input_dim: int, latent_dim: int = 100, 
                 clustering_mode: str = 'IDEC'):
        self.input_dim = input_dim
        self.latent_dim = latent_dim
        self.clustering_mode = clustering_mode
        
        # Initialize autoencoder
        self.autoencoder = Autoencoder(input_dim, latent_dim)
        
        # Will be initialized after determining optimal k
        self.dec_model = None
        self.best_k = None
        
        # Training history
        self.history = {
            'pretrain_loss': [],
            'cluster_loss': [],
            'silhouette_scores': []
        }
    
    def pretrain_autoencoder(self, X: np.ndarray, epochs: int = 100, 
                            lr: float = 0.0005, batch_size: int = 256):
        """
        Stage 1: Pretrain autoencoder for dimensionality reduction
        Paper recommends: lr=0.0005 (better than 0.001)
        """
        print("=" * 70)
        print("STAGE 1: PRETRAINING AUTOENCODER")
        print("=" * 70)
        
        X_tensor = torch.tensor(X, dtype=torch.float32)
        optimizer = optim.Adam(self.autoencoder.parameters(), lr=lr)
        
        self.autoencoder.train()
        for epoch in range(epochs):
            # Mini-batch training
            indices = torch.randperm(X_tensor.size(0))
            epoch_loss = 0.0
            n_batches = 0
            
            for i in range(0, X_tensor.size(0), batch_size):
                batch_indices = indices[i:i+batch_size]
                batch_X = X_tensor[batch_indices]
                
                optimizer.zero_grad()
                reconstructed, _ = self.autoencoder(batch_X)
                loss = reconstruction_loss(batch_X, reconstructed)
                loss.backward()
                optimizer.step()
                
                epoch_loss += loss.item()
                n_batches += 1
            
            avg_loss = epoch_loss / n_batches
            self.history['pretrain_loss'].append(avg_loss)
            
            if epoch % 20 == 0 or epoch == epochs - 1:
                print(f"Epoch {epoch:3d}/{epochs} | Loss: {avg_loss:.6f}")
        
        print("✓ Autoencoder pretraining complete\n")
    
    def find_optimal_clusters(self, X: np.ndarray, k_range: range = range(2, 11)) -> int:
        """
        Stage 2: Find optimal number of clusters using Silhouette Index
        Uses K-medoids for initialization at each k
        """
        print("=" * 70)
        print("STAGE 2: FINDING OPTIMAL NUMBER OF CLUSTERS")
        print("=" * 70)
        
        X_tensor = torch.tensor(X, dtype=torch.float32)
        
        # Get latent representations
        self.autoencoder.eval()
        with torch.no_grad():
            z = self.autoencoder.encode(X_tensor).cpu().numpy()
        
        silhouette_scores = {}
        
        for k in k_range:
            # Use K-medoids for clustering
            kmedoids = KMedoids(n_clusters=k, random_state=42, 
                               method='pam', init='k-medoids++')
            labels = kmedoids.fit_predict(z)
            
            # Calculate Silhouette Index
            score = silhouette_score(z, labels)
            silhouette_scores[k] = score
            
            print(f"k={k:2d} | Silhouette Index: {score:.4f}")
        
        # Find optimal k using elbow method
        self.best_k = self._find_elbow(silhouette_scores)
        print(f"\n✓ Optimal number of clusters: k = {self.best_k}")
        print(f"  Silhouette Index: {silhouette_scores[self.best_k]:.4f}\n")
        
        self.history['silhouette_scores'] = silhouette_scores
        return self.best_k
    
    def _find_elbow(self, scores: dict) -> int:
        """
        Find elbow point in Silhouette Index curve
        """
        k_values = list(scores.keys())
        si_values = list(scores.values())
        
        # Simple approach: find maximum
        max_idx = np.argmax(si_values)
        
        # Check for plateau (elbow)
        if max_idx > 0 and max_idx < len(si_values) - 1:
            # If the difference is small, prefer smaller k
            if si_values[max_idx] - si_values[max_idx - 1] < 0.05:
                return k_values[max_idx - 1]
        
        return k_values[max_idx]
    
    def train_deep_clustering(self, X: np.ndarray, n_clusters: int = None,
                             epochs: int = 600, lr: float = 0.001, 
                             batch_size: int = 256, lambda_recon: float = 0.1,
                             update_interval: int = 140):
        """
        Stage 3: Deep embedded clustering with K-medoids initialization
        Paper recommends: lr=0.001, momentum=0.9, ~600 epochs
        """
        if n_clusters is None:
            n_clusters = self.best_k
        
        print("=" * 70)
        print(f"STAGE 3: DEEP EMBEDDED CLUSTERING ({self.clustering_mode})")
        print("=" * 70)
        print(f"Number of clusters: {n_clusters}")
        print(f"Lambda (reconstruction weight): {lambda_recon}")
        print(f"Epochs: {epochs}")
        print("=" * 70)
        
        # Initialize DEC model with K-medoids
        self.dec_model = DeepEmbeddedClustering(
            self.autoencoder, n_clusters, 
            clustering_mode=self.clustering_mode
        )
        
        X_tensor = torch.tensor(X, dtype=torch.float32)
        
        # Initialize cluster centers with K-medoids
        initial_labels = self.dec_model.initialize_cluster_centers(X_tensor)
        
        # Optimizer (SGD with momentum as in paper)
        optimizer = optim.SGD(self.dec_model.parameters(), lr=lr, momentum=0.9)
        
        # Training loop
        self.dec_model.train()
        for epoch in range(epochs):
            # Update target distribution periodically
            if epoch % update_interval == 0:
                with torch.no_grad():
                    _, _, q = self.dec_model(X_tensor)
                    p = self.dec_model.target_distribution(q)
            
            # Mini-batch training
            indices = torch.randperm(X_tensor.size(0))
            epoch_loss_total = 0.0
            epoch_loss_recon = 0.0
            epoch_loss_cluster = 0.0
            n_batches = 0
            
            for i in range(0, X_tensor.size(0), batch_size):
                batch_indices = indices[i:i+batch_size]
                batch_X = X_tensor[batch_indices]
                batch_p = p[batch_indices]
                
                optimizer.zero_grad()
                
                # Forward pass
                reconstructed, z, q = self.dec_model(batch_X)
                
                # Compute loss
                loss, loss_dict = combined_loss(
                    batch_X, reconstructed, q, batch_p, lambda_recon
                )
                
                # Backward pass
                loss.backward()
                optimizer.step()
                
                epoch_loss_total += loss_dict['total']
                epoch_loss_recon += loss_dict['reconstruction']
                epoch_loss_cluster += loss_dict['clustering']
                n_batches += 1
            
            # Average losses
            avg_total = epoch_loss_total / n_batches
            avg_recon = epoch_loss_recon / n_batches
            avg_cluster = epoch_loss_cluster / n_batches
            
            self.history['cluster_loss'].append({
                'epoch': epoch,
                'total': avg_total,
                'reconstruction': avg_recon,
                'clustering': avg_cluster
            })
            
            # Print progress
            if epoch % 50 == 0 or epoch == epochs - 1:
                print(f"Epoch {epoch:3d}/{epochs} | "
                      f"Total: {avg_total:.4f} | "
                      f"Recon: {avg_recon:.4f} | "
                      f"Cluster: {avg_cluster:.4f}")
        
        print("\n✓ Deep clustering training complete\n")
    
    def get_cluster_assignments(self, X: np.ndarray) -> np.ndarray:
        """
        Get final cluster assignments
        """
        X_tensor = torch.tensor(X, dtype=torch.float32)
        
        self.dec_model.eval()
        with torch.no_grad():
            _, _, q = self.dec_model(X_tensor)
            labels = torch.argmax(q, dim=1).cpu().numpy()
        
        return labels
    
    def get_latent_representations(self, X: np.ndarray) -> np.ndarray:
        """
        Get latent space representations
        """
        X_tensor = torch.tensor(X, dtype=torch.float32)
        
        self.autoencoder.eval()
        with torch.no_grad():
            z = self.autoencoder.encode(X_tensor).cpu().numpy()
        
        return z


# ============================================================================
# PART 5: LOAD PROFILE CONSTRUCTION & EVALUATION
# ============================================================================

def construct_load_profiles(X: np.ndarray, labels: np.ndarray, 
                           timestamps: pd.DatetimeIndex) -> pd.DataFrame:
    """
    Construct load profiles for each cluster
    Algorithm 1, steps 15-28
    """
    print("=" * 70)
    print("STAGE 4: CONSTRUCTING LOAD PROFILES")
    print("=" * 70)
    
    n_clusters = len(np.unique(labels))
    load_profiles = {}
    
    for k in range(n_clusters):
        # Get all houses in cluster k
        cluster_mask = labels == k
        cluster_data = X[cluster_mask]
        
        # Calculate mean consumption at each timestamp
        mean_profile = np.mean(cluster_data, axis=0)
        
        load_profiles[f'Cluster_{k}'] = mean_profile
        
        print(f"Cluster {k}: {np.sum(cluster_mask)} households")
    
    # Create DataFrame
    df_profiles = pd.DataFrame(load_profiles, index=timestamps)
    
    print(f"\n✓ Load profiles constructed for {n_clusters} clusters\n")
    return df_profiles


def evaluate_load_profiles(X: np.ndarray, labels: np.ndarray, 
                          z: np.ndarray = None) -> dict:
    """
    Evaluate clustering quality
    """
    print("=" * 70)
    print("STAGE 5: EVALUATION")
    print("=" * 70)
    
    results = {}
    
    # Silhouette Index (in original space)
    si_original = silhouette_score(X, labels)
    results['silhouette_original'] = si_original
    print(f"Silhouette Index (original space): {si_original:.4f}")
    
    # Silhouette Index (in latent space)
    if z is not None:
        si_latent = silhouette_score(z, labels)
        results['silhouette_latent'] = si_latent
        print(f"Silhouette Index (latent space):   {si_latent:.4f}")
    
    # Cluster sizes
    unique, counts = np.unique(labels, return_counts=True)
    results['cluster_sizes'] = dict(zip(unique, counts))
    print("\nCluster Distribution:")
    for cluster, count in zip(unique, counts):
        print(f"  Cluster {cluster}: {count:3d} households ({count/len(labels)*100:.1f}%)")
    
    print("\n" + "=" * 70 + "\n")
    return results


# ============================================================================
# PART 6: VISUALIZATION
# ============================================================================

def plot_training_history(history: dict, save_path: str = None):
    """
    Plot training loss curves
    """
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    # Pretraining loss
    axes[0].plot(history['pretrain_loss'], linewidth=2)
    axes[0].set_xlabel('Epoch', fontsize=12)
    axes[0].set_ylabel('Reconstruction Loss', fontsize=12)
    axes[0].set_title('Autoencoder Pretraining', fontsize=14, fontweight='bold')
    axes[0].grid(True, alpha=0.3)
    
    # Clustering loss components
    if history['cluster_loss']:
        cluster_history = pd.DataFrame(history['cluster_loss'])
        axes[1].plot(cluster_history['epoch'], cluster_history['total'], 
                    label='Total Loss', linewidth=2)
        axes[1].plot(cluster_history['epoch'], cluster_history['reconstruction'], 
                    label='Reconstruction', linewidth=2, alpha=0.7)
        axes[1].plot(cluster_history['epoch'], cluster_history['clustering'], 
                    label='Clustering', linewidth=2, alpha=0.7)
        axes[1].set_xlabel('Epoch', fontsize=12)
        axes[1].set_ylabel('Loss', fontsize=12)
        axes[1].set_title('Deep Clustering Training', fontsize=14, fontweight='bold')
        axes[1].legend(fontsize=10)
        axes[1].grid(True, alpha=0.3)
    
    # Silhouette scores
    if history['silhouette_scores']:
        k_values = list(history['silhouette_scores'].keys())
        si_values = list(history['silhouette_scores'].values())
        axes[2].plot(k_values, si_values, marker='o', linewidth=2, markersize=8)
        axes[2].set_xlabel('Number of Clusters (k)', fontsize=12)
        axes[2].set_ylabel('Silhouette Index', fontsize=12)
        axes[2].set_title('Optimal Cluster Selection', fontsize=14, fontweight='bold')
        axes[2].grid(True, alpha=0.3)
        axes[2].set_xticks(k_values)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ Training history saved to {save_path}")
    
    return fig


def plot_load_profiles(df_profiles: pd.DataFrame, resample: str = 'D', 
                      save_path: str = None):
    """
    Visualize load profiles for each cluster
    """
    # Resample to daily averages
    df_daily = df_profiles.resample(resample).mean()
    
    # Create figure
    n_clusters = df_profiles.shape[1]
    colors = plt.cm.Set2(np.linspace(0, 1, n_clusters))
    
    fig, ax = plt.subplots(figsize=(16, 8))
    
    for i, column in enumerate(df_daily.columns):
        ax.plot(df_daily.index, df_daily[column], 
               label=column, linewidth=2, color=colors[i], alpha=0.8)
    
    ax.set_xlabel('Date', fontsize=14)
    ax.set_ylabel('Energy Consumption (kWh)', fontsize=14)
    ax.set_title('Load Profiles by Cluster', fontsize=16, fontweight='bold')
    ax.legend(fontsize=12, loc='upper right')
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ Load profiles saved to {save_path}")
    
    return fig


# ============================================================================
# PART 7: COMPLETE PIPELINE
# ============================================================================

def run_complete_pipeline(X: np.ndarray, timestamps: pd.DatetimeIndex,
                         latent_dim: int = 100, 
                         clustering_mode: str = 'IDEC',
                         pretrain_epochs: int = 100,
                         cluster_epochs: int = 600,
                         k_range: range = range(2, 11),
                         lambda_recon: float = 0.1) -> dict:
    """
    Run complete load profiling pipeline
    
    Returns:
        dict containing:
            - framework: LoadProfilingFramework object
            - labels: cluster assignments
            - load_profiles: DataFrame with load profiles
            - evaluation: evaluation metrics
    """
    print("\n" + "=" * 70)
    print("ENHANCED LOAD PROFILING FRAMEWORK WITH K-MEDOIDS")
    print("=" * 70)
    print(f"Dataset shape: {X.shape}")
    print(f"Clustering mode: {clustering_mode}")
    print(f"Latent dimension: {latent_dim}")
    print("=" * 70 + "\n")
    
    # Initialize framework
    framework = LoadProfilingFramework(
        input_dim=X.shape[1],
        latent_dim=latent_dim,
        clustering_mode=clustering_mode
    )
    
    # Stage 1: Pretrain autoencoder
    framework.pretrain_autoencoder(X, epochs=pretrain_epochs, lr=0.0005)
    
    # Stage 2: Find optimal k
    optimal_k = framework.find_optimal_clusters(X, k_range=k_range)
    
    # Stage 3: Deep clustering with K-medoids
    framework.train_deep_clustering(
        X, n_clusters=optimal_k, 
        epochs=cluster_epochs, 
        lr=0.001,
        lambda_recon=lambda_recon
    )
    
    # Stage 4: Get cluster assignments
    labels = framework.get_cluster_assignments(X)
    z = framework.get_latent_representations(X)
    
    # Stage 5: Construct load profiles
    load_profiles = construct_load_profiles(X, labels, timestamps)
    
    # Stage 6: Evaluate
    evaluation = evaluate_load_profiles(X, labels, z)
    
    return {
        'framework': framework,
        'labels': labels,
        'latent_representations': z,
        'load_profiles': load_profiles,
        'evaluation': evaluation
    }


# ============================================================================
# EXAMPLE USAGE
# ============================================================================

if __name__ == "__main__":
    """
    Example usage with synthetic data
    Replace with your actual preprocessed data
    """
    
    # Example: Create synthetic smart meter data
    n_households = 100
    n_timestamps = 365 * 48  # 1 year, half-hourly readings
    
    # Generate synthetic consumption patterns
    np.random.seed(42)
    X_synthetic = np.random.randn(n_households, n_timestamps) * 0.5 + 5
    X_synthetic = np.abs(X_synthetic)  # Ensure positive values
    
    # Create timestamps
    timestamps = pd.date_range('2023-01-01', periods=n_timestamps, freq='30T')
    
    # Run pipeline
    results = run_complete_pipeline(
        X=X_synthetic,
        timestamps=timestamps,
        latent_dim=100,
        clustering_mode='IDEC',
        pretrain_epochs=50,  # Reduced for demo
        cluster_epochs=100,  # Reduced for demo
        k_range=range(2, 6),
        lambda_recon=0.1
    )
    
    # Plot results
    fig1 = plot_training_history(results['framework'].history)
    fig2 = plot_load_profiles(results['load_profiles'])
    plt.show()
    
    print("\n" + "=" * 70)
    print("PIPELINE COMPLETE")
    print("=" * 70)
    print(f"Final number of clusters: {results['framework'].best_k}")
    print(f"Silhouette Index: {results['evaluation']['silhouette_latent']:.4f}")
    print("=" * 70)
