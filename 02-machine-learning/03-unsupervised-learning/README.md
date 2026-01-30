<div align="center">

![KBN](https://img.shields.io/badge/🧠_KBN-AI%2FML_Engineer-blue?style=for-the-badge&labelColor=black)
![ML](https://img.shields.io/badge/Machine_Learning-Expert-green?style=flat-square)
![DL](https://img.shields.io/badge/Deep_Learning-PyTorch%20|%20TensorFlow-red?style=flat-square)
![GenAI](https://img.shields.io/badge/GenAI-LLMs%20|%20RAG-purple?style=flat-square)

**Kelavath Balaji Naik** · AI/ML Engineer

</div>

---

# Unsupervised Learning

> **Author:** Kelavath Balaji Naik

<div align="center">

![Unsupervised](https://img.shields.io/badge/Module-Unsupervised%20Learning-blue)
![Level](https://img.shields.io/badge/Level-Intermediate-yellow)
![Time](https://img.shields.io/badge/Time-1%20week-blue)

**Discover patterns in unlabeled data**

</div>

---

## 📚 Learning Objectives

By the end of this module, you will:
- Understand clustering algorithms (K-Means, DBSCAN, Hierarchical)
- Apply dimensionality reduction (PCA, t-SNE, UMAP)
- Detect anomalies in data
- Evaluate clustering quality

---

## 🎨 Visual Guide to Unsupervised Learning

### Understanding Unsupervised Learning

Unlike supervised learning, unsupervised learning works with **unlabeled data** to discover hidden patterns and structures.

```
┌────────────────────────────────────────────────────────────────────────────────────────┐
│                         SUPERVISED vs UNSUPERVISED LEARNING                             │
└────────────────────────────────────────────────────────────────────────────────────────┘

    SUPERVISED LEARNING                      UNSUPERVISED LEARNING
    ═══════════════════                      ═════════════════════
    
    Input: Labeled Data                      Input: Unlabeled Data
    
    ┌─────┬────────┐                         ┌─────────────────────┐
    │ X   │ Label  │                         │ X (Features only)   │
    ├─────┼────────┤                         ├─────────────────────┤
    │ ●   │ Cat    │                         │ ●                   │
    │ ●   │ Dog    │                         │ ●                   │
    │ ●   │ Cat    │                         │ ●                   │
    │ ●   │ Dog    │                         │ ●                   │
    └─────┴────────┘                         └─────────────────────┘
    
    Goal: Learn mapping                      Goal: Discover structure
          X → Label                                Find patterns
    
    Output: Predictions                      Output: Groups, patterns,
            for new data                            reduced dimensions
```

---

### K-Means Clustering: Step-by-Step Visualization

K-Means is the most popular clustering algorithm. It groups data into K clusters by iteratively assigning points to the nearest centroid.

```
┌────────────────────────────────────────────────────────────────────────────────────────┐
│                       K-MEANS CLUSTERING: STEP BY STEP                                  │
└────────────────────────────────────────────────────────────────────────────────────────┘

STEP 1: Initialize                STEP 2: Assign Points              STEP 3: Update Centroids
─────────────────────            ───────────────────────             ────────────────────────

    │                                 │                                  │
    │    ●   ●                        │    ●   ●                         │    ●   ●
    │  ●    ●  ●   ★ ← Random         │  ●    ●  ●   ★                   │  ●    ●  ●   ★←(moved)
    │    ●   ●        centroid        │    ●   ●   ╲  ╲                  │    ●   ●    ╱
    │              ●                  │          ╲  ╲ ●                  │             ●
    │    ●   ●                        │    ●   ●  ╲  ╲                   │    ●   ●   ╱
    │  ●    ●  ●                      │  ●    ●  ●  ★ ← Centroid        │  ●    ●  ● ★←(moved)
    │    ●   ●      ★ ← Random        │    ●   ●   ╱  ╱                  │    ●   ●  ╱
    │              ●    centroid      │          ╱  ╱ ●                  │           ● 
    │                                 │         ╱  ╱                     │
    └─────────────────────            └─────────────────────             └─────────────────────
    
    Randomly place K                  Assign each point                  Move centroids to
    centroids (K=2)                   to nearest centroid                mean of their cluster


STEP 4: Reassign                  STEP 5: Update Again               FINAL: Converged!
──────────────────               ────────────────────                ─────────────────

    │      CLUSTER 1                  │      CLUSTER 1                   │      CLUSTER 1
    │    ● ● ●                        │    ● ● ●                         │    ●─●─●
    │  ● ● ● ● ●   ★                  │  ● ● ● ● ●   ★←(converged)       │  ●─●─●─●─●   ★
    │    ● ● ●    ╱                   │    ● ● ●                         │    ●─●─●   ╱
    │            ╱                    │                                  │          ╱
    │           ╱  CLUSTER 2          │              CLUSTER 2           │         ╱  CLUSTER 2
    │    ● ● ● ╱                      │    ● ● ●                         │    ●─●─●
    │  ● ● ● ● ●   ★                  │  ● ● ● ● ●   ★←(converged)       │  ●─●─●─●─●   ★
    │    ● ● ● ╲                      │    ● ● ●                         │    ●─●─●
    │            ● ●                  │            ● ●                   │          ●─●
    └─────────────────────            └─────────────────────             └─────────────────────
    
    Reassign points based             Centroids don't move               Algorithm converged!
    on new centroids                  significantly anymore              Clusters are stable


    ┌─────────────────────────────────────────────────────────────────────────────────────┐
    │  K-MEANS ALGORITHM SUMMARY:                                                          │
    │  ───────────────────────────                                                         │
    │  1. Choose K (number of clusters)                                                   │
    │  2. Randomly initialize K centroids                                                 │
    │  3. REPEAT until convergence:                                                       │
    │     a. Assign each point to nearest centroid                                        │
    │     b. Update centroids to mean of assigned points                                  │
    │  4. Stop when centroids don't change (or max iterations reached)                    │
    │                                                                                      │
    │  Objective: Minimize Inertia = Σᵢ Σⱼ ||xⱼ - μᵢ||²                                  │
    │             (sum of squared distances to closest centroid)                          │
    └─────────────────────────────────────────────────────────────────────────────────────┘
```

### The Elbow Method: Finding Optimal K

```
    ELBOW METHOD FOR CHOOSING K
    
    Inertia (WCSS)
         │
         │╲
    High │ ╲
         │  ╲
         │   ╲
         │    ╲___                    ← "Elbow" point
         │        ╲____                  (optimal K)
         │             ╲_____
    Low  │                   ╲__________
         │
         └────┬────┬────┬────┬────┬────┬─────► K (Number of Clusters)
              1    2    3    4    5    6
                        ↑
                   Optimal K = 3
    
    💡 RULE: Choose K at the "elbow" where adding more clusters
             doesn't significantly reduce inertia
```

---

### PCA: Dimensionality Reduction Visualization

Principal Component Analysis (PCA) reduces dimensions while preserving maximum variance.

```
┌────────────────────────────────────────────────────────────────────────────────────────┐
│                      PCA: PRINCIPAL COMPONENT ANALYSIS                                  │
│                      "Reducing Dimensions While Preserving Information"                 │
└────────────────────────────────────────────────────────────────────────────────────────┘

    ORIGINAL DATA (2D)                        AFTER PCA (1D)
    ══════════════════                        ════════════════
    
    x₂ │                                      
       │        ● ●                           
       │      ● ●   ●                         PC1 ──●──●──●──●──●──●──●──●──●──►
       │    ●   ● ●   ● ←─ Data points            │              │
       │  ●   ●  ●  ●                             │              │
       │●  ●  ●  ╲   ●                        Projected points on
       │ ●  ●  ●  ╲●                          first principal component
       │  ●  ●   ● ╲ ●                        
       │    ●   ●   ╲  ●  ← PC1 (First Principal Component)
       │      ●   ●  ╲                           captures most variance
       │         ●    ╲
       │              ↖ PC2 (Second Principal Component)
       │                 captures remaining variance
       └──────────────────────────────────► x₁
    
    
    HOW PCA WORKS:
    ┌─────────────────────────────────────────────────────────────────────────────────────┐
    │                                                                                      │
    │   1. CENTER the data (subtract mean from each feature)                              │
    │                                                                                      │
    │   2. COMPUTE the covariance matrix                                                  │
    │                                                                                      │
    │   3. FIND eigenvectors and eigenvalues                                              │
    │      • Eigenvectors = Principal Components (directions of max variance)             │
    │      • Eigenvalues = Amount of variance explained by each component                 │
    │                                                                                      │
    │   4. SORT eigenvectors by eigenvalues (descending)                                  │
    │                                                                                      │
    │   5. PROJECT data onto top k eigenvectors                                           │
    │                                                                                      │
    └─────────────────────────────────────────────────────────────────────────────────────┘


    VARIANCE EXPLAINED (SCREE PLOT)
    
    % Variance │
    Explained  │
    100% ──────┤                              ╭────────────────
               │                         ╭───╯
     80% ──────┤                    ╭───╯
               │               ╭───╯
     60% ──────┤          ╭───╯
               │     ╭───╯                    ← Cumulative variance
     40% ──────┤╭───╯
               ││
     20% ──────┤█                             ← Individual variance
               │█    ▄
               │█    █    ▂    ▁    ▁    ▁
       0% ─────┴─────┴────┴────┴────┴────┴───► Principal Components
               PC1  PC2  PC3  PC4  PC5  PC6
    
    💡 Choose components that explain ~95% of total variance
```

### PCA Example: Image Compression

```
    ORIGINAL IMAGE                    PCA COMPRESSED                 RECONSTRUCTED
    (784 dimensions)                  (50 components)               (784 dimensions)
    
    ┌──────────────┐                 ┌────────┐                     ┌──────────────┐
    │              │                 │        │                     │              │
    │    █████     │    ENCODE       │ 50 #s  │     DECODE          │    █████     │
    │   ███████    │ ───────────►    │        │  ───────────►       │   ███████    │
    │   ███████    │                 │        │                     │   ███████    │
    │   ███████    │    94% smaller  │        │     ~95% quality    │   ███████    │
    │    █████     │                 │        │                     │    █████     │
    │              │                 └────────┘                     │              │
    └──────────────┘                                                └──────────────┘
    
    784 features                     50 features                    Reconstructed!
```

---

### Hierarchical Clustering: Dendrogram Concept

Hierarchical clustering builds a tree of clusters, which can be visualized as a dendrogram.

```
┌────────────────────────────────────────────────────────────────────────────────────────┐
│                         HIERARCHICAL CLUSTERING                                         │
│                         "Building a Tree of Clusters"                                   │
└────────────────────────────────────────────────────────────────────────────────────────┘

    AGGLOMERATIVE (Bottom-Up) APPROACH
    
    STEP 1              STEP 2              STEP 3              STEP 4 (Final)
    ────────            ────────            ────────            ──────────────
    
    Start with          Merge closest       Merge next          All points in
    each point          points              closest pair        one cluster
    as own cluster      
    
    A ●                 A ●─┐               A ●─┐               A ●─┐
    B ●                 B ●─┘               B ●─┤               B ●─┤
    C ●                 C ●                 C ●─┘               C ●─┼───┐
    D ●                 D ●─┐               D ●─┐               D ●─┤   │
    E ●                 E ●─┘               E ●─┘               E ●─┘   │
    F ●                 F ●                 F ●─────            F ●─────┘

    
    DENDROGRAM VISUALIZATION:
    
    Height (Distance)
         │
    3.0  │                          ┌─────────────────────┐
         │                          │                     │
    2.5  │              ┌───────────┘                     │
         │              │                                 │
    2.0  │    ┌─────────┤                                 │
         │    │         │                                 │
    1.5  │    │         └──────┐                          │
         │    │                │                          │
    1.0  │ ───┼────────────────┼──────────────────────────┼─ Cut here for 2 clusters
         │    │                │                          │
    0.5  │  ┌─┴─┐            ┌─┴─┐                      ┌─┴─┐
         │  │   │            │   │                      │   │
      0  └──A───B────────────C───D──────────────────────E───F─────────►
                                                                    Data Points

    Cutting the dendrogram at different heights gives different numbers of clusters:
    • Cut at height 1.0 → 2 clusters: {A,B,C,D} and {E,F}
    • Cut at height 2.5 → 3 clusters: {A,B}, {C,D}, {E,F}

    ┌─────────────────────────────────────────────────────────────────────────────────────┐
    │  LINKAGE METHODS (How to measure cluster distance):                                 │
    │                                                                                      │
    │  SINGLE LINKAGE:    Distance between closest points of two clusters                 │
    │  COMPLETE LINKAGE:  Distance between farthest points of two clusters                │
    │  AVERAGE LINKAGE:   Average distance between all pairs of points                    │
    │  WARD'S METHOD:     Minimizes within-cluster variance (most common)                 │
    └─────────────────────────────────────────────────────────────────────────────────────┘
```

---

### DBSCAN: Density-Based Clustering

DBSCAN groups together points that are closely packed and marks outliers.

```
┌────────────────────────────────────────────────────────────────────────────────────────┐
│                         DBSCAN CLUSTERING                                               │
│                         "Density-Based Spatial Clustering"                              │
└────────────────────────────────────────────────────────────────────────────────────────┘

    KEY CONCEPTS:
    
    ┌─────────────────────────────────────────────────────────────────────────────────────┐
    │                                                                                      │
    │  ε (epsilon): Maximum distance between two points to be considered neighbors       │
    │  min_samples: Minimum points required to form a dense region (core point)          │
    │                                                                                      │
    │  POINT TYPES:                                                                       │
    │  ─────────────                                                                      │
    │  ● CORE POINT:     Has ≥ min_samples within ε distance (forms cluster center)     │
    │  ◐ BORDER POINT:   Within ε of a core point but < min_samples neighbors           │
    │  ○ NOISE/OUTLIER:  Not within ε of any core point                                 │
    │                                                                                      │
    └─────────────────────────────────────────────────────────────────────────────────────┘

    VISUALIZATION (ε = 1 unit, min_samples = 3):
    
         │
         │                    ε radius
         │                   ╭───────╮
         │     ○             │   ●   │      ○ = Noise/Outlier
         │    Noise          │ ● ● ● │      ● = Core Point
         │                   │   ●   │      ◐ = Border Point
         │              ╭────┴───────┴────╮
         │              │  ●   ●   ●   ◐  │ ← Cluster 1
         │              │    ●   ●   ●    │
         │   ○          │  ●   ●   ●   ◐  │
         │  Noise       ╰─────────────────╯
         │                              
         │                    ╭──────────╮
         │                    │  ●  ●  ● │ ← Cluster 2
         │              ○     │    ●  ●  │
         │             Noise  │  ●  ●  ◐ │
         │                    ╰──────────╯
         │
         └────────────────────────────────────────────────────►

    
    DBSCAN vs K-MEANS: WHY DBSCAN HANDLES COMPLEX SHAPES
    
    K-MEANS (Fails on non-spherical)          DBSCAN (Works!)
    
         │    ● ● ●                                │    ● ● ●
         │  ●       ●                              │  ●       ●
         │ ●    ★    ● ← Wrong centroid            │ ● ●─●─●─● ● ← Follows density
         │  ●       ●                              │  ●       ●
         │    ● ● ●                                │    ● ● ●
         │                                         │
         │    ○ ○ ○                                │    ○ ○ ○
         │  ○   ★   ○ ← Wrong centroid             │  ○─○─○─○─○ ← Separate cluster
         │    ○ ○ ○                                │    ○ ○ ○
         └────────────────►                        └────────────────►
         
         Assumes spherical clusters               Finds arbitrary shapes!

    ┌─────────────────────────────────────────────────────────────────────────────────────┐
    │  ADVANTAGES OF DBSCAN:                                                              │
    │  • No need to specify number of clusters (K)                                       │
    │  • Can find arbitrarily shaped clusters                                            │
    │  • Robust to outliers (marks them as noise)                                        │
    │                                                                                      │
    │  DISADVANTAGES:                                                                     │
    │  • Sensitive to ε and min_samples parameters                                       │
    │  • Struggles with varying density clusters                                         │
    │  • Not suitable for high-dimensional data                                          │
    └─────────────────────────────────────────────────────────────────────────────────────┘
```

---

### Algorithm Comparison: When to Use What

```
┌────────────────────────────────────────────────────────────────────────────────────────┐
│                    CLUSTERING ALGORITHM SELECTION GUIDE                                 │
└────────────────────────────────────────────────────────────────────────────────────────┘

    DATA SHAPE              RECOMMENDED ALGORITHM           REASONING
    ══════════              ═════════════════════           ═════════

    Spherical/Globular      K-MEANS or GMM                  Assumes circular clusters
    ┌───────────┐           
    │   ○○○     │           
    │  ○○○○○    │           
    │   ○○○     │           
    └───────────┘           

    Arbitrary/Complex       DBSCAN or HDBSCAN               Density-based, any shape
    ┌───────────┐
    │  ○○○   ○  │
    │ ○○  ○○○○  │
    │  ○○○○○    │
    └───────────┘

    Hierarchical/Nested     HIERARCHICAL                    Produces dendrogram
    ┌───────────┐           (Agglomerative)
    │  ○─○─○    │
    │   \│/     │
    │    ○      │
    └───────────┘

    Very Large Data         MINI-BATCH K-MEANS              Scalable, approximate
    (>100K points)          or BIRCH

    Unknown K               DBSCAN, Mean Shift,             Automatically determines
                           or Affinity Propagation          number of clusters


    QUICK COMPARISON TABLE:
    ┌──────────────────┬──────────┬──────────┬──────────┬────────────┬───────────────┐
    │ Algorithm        │ Need K?  │ Outliers │ Shape    │ Scalability│ Complexity    │
    ├──────────────────┼──────────┼──────────┼──────────┼────────────┼───────────────┤
    │ K-Means          │ Yes      │ No       │ Spherical│ O(n)       │ Low           │
    │ DBSCAN           │ No       │ Yes ✓    │ Any      │ O(n log n) │ Medium        │
    │ Hierarchical     │ No*      │ No       │ Any      │ O(n²)      │ High          │
    │ GMM              │ Yes      │ Soft     │ Elliptical│ O(n)      │ Medium        │
    │ Mean Shift       │ No       │ No       │ Any      │ O(n²)      │ High          │
    └──────────────────┴──────────┴──────────┴──────────┴────────────┴───────────────┘
    
    * Can choose K by cutting dendrogram at different heights
```

---

## 📖 Topics Covered

### 1. K-Means Clustering

```python
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt

# Generate sample data
from sklearn.datasets import make_blobs
X, y_true = make_blobs(n_samples=300, centers=4, random_state=42)

# Scale data
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Find optimal K using Elbow Method
inertias = []
K_range = range(1, 11)
for k in K_range:
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    kmeans.fit(X_scaled)
    inertias.append(kmeans.inertia_)

# Plot elbow curve
plt.figure(figsize=(8, 4))
plt.plot(K_range, inertias, 'bo-')
plt.xlabel('Number of Clusters (K)')
plt.ylabel('Inertia')
plt.title('Elbow Method')
plt.show()

# Apply K-Means with optimal K
kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
clusters = kmeans.fit_predict(X_scaled)

# Visualize
plt.figure(figsize=(10, 6))
plt.scatter(X_scaled[:, 0], X_scaled[:, 1], c=clusters, cmap='viridis')
plt.scatter(kmeans.cluster_centers_[:, 0], kmeans.cluster_centers_[:, 1], 
            c='red', marker='X', s=200, label='Centroids')
plt.title('K-Means Clustering')
plt.legend()
plt.show()
```

### 2. DBSCAN (Density-Based Clustering)

```python
from sklearn.cluster import DBSCAN
from sklearn.datasets import make_moons

# Generate non-spherical data
X_moons, _ = make_moons(n_samples=300, noise=0.05, random_state=42)

# K-Means fails on non-spherical data
kmeans = KMeans(n_clusters=2, random_state=42)
kmeans_labels = kmeans.fit_predict(X_moons)

# DBSCAN handles complex shapes
dbscan = DBSCAN(eps=0.2, min_samples=5)
dbscan_labels = dbscan.fit_predict(X_moons)

# Compare
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
axes[0].scatter(X_moons[:, 0], X_moons[:, 1], c=kmeans_labels, cmap='viridis')
axes[0].set_title('K-Means (Fails)')
axes[1].scatter(X_moons[:, 0], X_moons[:, 1], c=dbscan_labels, cmap='viridis')
axes[1].set_title('DBSCAN (Works!)')
plt.show()

# DBSCAN can detect outliers (labeled as -1)
print(f"Outliers detected: {(dbscan_labels == -1).sum()}")
```

### 3. Hierarchical Clustering

```python
from sklearn.cluster import AgglomerativeClustering
from scipy.cluster.hierarchy import dendrogram, linkage

# Create linkage matrix for dendrogram
linkage_matrix = linkage(X_scaled, method='ward')

# Plot dendrogram
plt.figure(figsize=(12, 6))
dendrogram(linkage_matrix, truncate_mode='level', p=5)
plt.title('Hierarchical Clustering Dendrogram')
plt.xlabel('Sample Index')
plt.ylabel('Distance')
plt.show()

# Apply Agglomerative Clustering
agg = AgglomerativeClustering(n_clusters=4, linkage='ward')
agg_labels = agg.fit_predict(X_scaled)
```

### 4. Principal Component Analysis (PCA)

```python
from sklearn.decomposition import PCA
from sklearn.datasets import load_digits

# Load high-dimensional data
digits = load_digits()
X_digits = digits.data  # Shape: (1797, 64)

# Apply PCA
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_digits)

# Explained variance
print(f"Variance explained: {pca.explained_variance_ratio_.sum():.2%}")

# Visualize
plt.figure(figsize=(10, 8))
scatter = plt.scatter(X_pca[:, 0], X_pca[:, 1], c=digits.target, cmap='tab10')
plt.colorbar(scatter, label='Digit')
plt.title('PCA of Handwritten Digits')
plt.xlabel('PC1')
plt.ylabel('PC2')
plt.show()

# Cumulative variance plot
pca_full = PCA().fit(X_digits)
plt.figure(figsize=(8, 4))
plt.plot(np.cumsum(pca_full.explained_variance_ratio_))
plt.xlabel('Number of Components')
plt.ylabel('Cumulative Explained Variance')
plt.axhline(y=0.95, color='r', linestyle='--', label='95% variance')
plt.legend()
plt.show()
```

### 5. t-SNE for Visualization

```python
from sklearn.manifold import TSNE

# t-SNE (better for visualization, not for feature reduction)
tsne = TSNE(n_components=2, perplexity=30, random_state=42)
X_tsne = tsne.fit_transform(X_digits)

# Compare PCA vs t-SNE
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

axes[0].scatter(X_pca[:, 0], X_pca[:, 1], c=digits.target, cmap='tab10', alpha=0.6)
axes[0].set_title('PCA')

axes[1].scatter(X_tsne[:, 0], X_tsne[:, 1], c=digits.target, cmap='tab10', alpha=0.6)
axes[1].set_title('t-SNE (Better Separation!)')

plt.show()
```

### 6. Clustering Evaluation

```python
from sklearn.metrics import (
    silhouette_score,
    calinski_harabasz_score,
    davies_bouldin_score
)

# Evaluate clustering quality
labels = kmeans.fit_predict(X_scaled)

# Silhouette Score: -1 to 1 (higher is better)
silhouette = silhouette_score(X_scaled, labels)
print(f"Silhouette Score: {silhouette:.3f}")

# Calinski-Harabasz: Higher is better
ch_score = calinski_harabasz_score(X_scaled, labels)
print(f"Calinski-Harabasz Score: {ch_score:.3f}")

# Davies-Bouldin: Lower is better
db_score = davies_bouldin_score(X_scaled, labels)
print(f"Davies-Bouldin Score: {db_score:.3f}")
```

---

## 📊 Algorithm Comparison

| Algorithm | Best For | Pros | Cons |
|-----------|----------|------|------|
| K-Means | Spherical clusters | Fast, scalable | Need to specify K |
| DBSCAN | Arbitrary shapes | Finds outliers | Sensitive to parameters |
| Hierarchical | Understanding structure | No K needed | Slow for large data |

---

## 🛠️ Hands-On Exercises

### Exercise 1: Customer Segmentation
Use K-Means to segment customers based on purchasing behavior.

### Exercise 2: Image Compression
Apply PCA to compress images while preserving quality.

### Exercise 3: Anomaly Detection
Use DBSCAN to detect fraudulent transactions.

---

## 📓 Notebooks

- `01-kmeans-clustering.ipynb` - K-Means implementation
- `02-dbscan-hierarchical.ipynb` - Density and hierarchical methods
- `03-pca-dimensionality.ipynb` - PCA deep dive
- `04-tsne-visualization.ipynb` - t-SNE and UMAP
- `05-clustering-evaluation.ipynb` - Evaluation metrics

---

**Next Module:** [Model Evaluation & Selection →](../04-model-evaluation/)
