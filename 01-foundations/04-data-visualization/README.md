<div align="center">

![KBN](https://img.shields.io/badge/🧠_KBN-AI%2FML_Engineer-blue?style=for-the-badge&labelColor=black)
![ML](https://img.shields.io/badge/Machine_Learning-Expert-green?style=flat-square)
![DL](https://img.shields.io/badge/Deep_Learning-PyTorch%20|%20TensorFlow-red?style=flat-square)
![GenAI](https://img.shields.io/badge/GenAI-LLMs%20|%20RAG-purple?style=flat-square)

**Kelavath Balaji Naik** · AI/ML Engineer

</div>

---

# 📈 Data Visualization

> **Author:** Kelavath Balaji Naik

<div align="center">

![Visualization](https://img.shields.io/badge/Level-Beginner-brightgreen)
![Duration](https://img.shields.io/badge/Duration-1%20Week-blue)
![Prerequisites](https://img.shields.io/badge/Prerequisites-Pandas%20Basics-lightgrey)

</div>

---

## 📋 Overview

**Why Data Visualization Matters?**

Visualization is a **critical skill** in data science and ML:

1. **Exploratory Data Analysis (EDA)**: Understand your data before modeling
2. **Feature Engineering**: Identify patterns, outliers, and relationships
3. **Model Evaluation**: Visualize performance, errors, and predictions
4. **Communication**: Present findings to stakeholders effectively
5. **Debugging**: Identify issues in data or model behavior

> "A picture is worth a thousand data points. Good visualizations reveal insights that tables of numbers cannot."

---

## 🎯 Learning Objectives

By the end of this module, you will be able to:

- ✅ Create publication-quality plots with Matplotlib
- ✅ Build statistical visualizations with Seaborn
- ✅ Create interactive dashboards with Plotly
- ✅ Visualize distributions, relationships, and trends
- ✅ Choose the right chart type for different data
- ✅ Customize plots for professional presentations

---

## 📚 Topics Covered

### 1. Matplotlib Fundamentals (2-3 days)

Matplotlib is the **foundation** of Python visualization.

| Topic | Description | Notebook |
|-------|-------------|----------|
| Basic Plots | Line, scatter, bar, histogram | [01_basic_plots.ipynb](./notebooks/01_basic_plots.ipynb) |
| Subplots | Multiple plots in one figure | [02_subplots.ipynb](./notebooks/02_subplots.ipynb) |
| Customization | Colors, labels, legends, styles | [03_customization.ipynb](./notebooks/03_customization.ipynb) |
| Advanced | Annotations, insets, 3D plots | [04_advanced_matplotlib.ipynb](./notebooks/04_advanced_matplotlib.ipynb) |

```python
import matplotlib.pyplot as plt
import numpy as np

# Create sample data
x = np.linspace(0, 10, 100)
y1 = np.sin(x)
y2 = np.cos(x)

# Create figure with subplots
fig, axes = plt.subplots(1, 2, figsize=(12, 4))

# Plot 1: Line plot
axes[0].plot(x, y1, label='sin(x)', color='blue', linewidth=2)
axes[0].plot(x, y2, label='cos(x)', color='red', linestyle='--')
axes[0].set_xlabel('x')
axes[0].set_ylabel('y')
axes[0].set_title('Trigonometric Functions')
axes[0].legend()
axes[0].grid(True, alpha=0.3)

# Plot 2: Scatter plot
np.random.seed(42)
x_scatter = np.random.randn(100)
y_scatter = x_scatter + np.random.randn(100) * 0.5
colors = x_scatter + y_scatter

axes[1].scatter(x_scatter, y_scatter, c=colors, cmap='viridis', alpha=0.6)
axes[1].set_xlabel('Feature 1')
axes[1].set_ylabel('Feature 2')
axes[1].set_title('Feature Correlation')

plt.tight_layout()
plt.savefig('my_plot.png', dpi=300, bbox_inches='tight')
plt.show()
```

### 2. Seaborn for Statistical Visualization (2 days)

Seaborn provides **beautiful statistical graphics** with minimal code.

| Topic | Description | Notebook |
|-------|-------------|----------|
| Distribution Plots | histplot, kdeplot, boxplot | [05_distribution_plots.ipynb](./notebooks/05_distribution_plots.ipynb) |
| Relationship Plots | scatterplot, lineplot, pairplot | [06_relationship_plots.ipynb](./notebooks/06_relationship_plots.ipynb) |
| Categorical Plots | barplot, countplot, violinplot | [07_categorical_plots.ipynb](./notebooks/07_categorical_plots.ipynb) |
| Heatmaps | Correlation matrices, confusion matrices | [08_heatmaps.ipynb](./notebooks/08_heatmaps.ipynb) |

```python
import seaborn as sns
import pandas as pd
import matplotlib.pyplot as plt

# Load sample dataset
df = sns.load_dataset('iris')

# Set style
sns.set_style('whitegrid')
sns.set_palette('husl')

# Create a comprehensive EDA figure
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# 1. Distribution plot
sns.histplot(data=df, x='sepal_length', hue='species', kde=True, ax=axes[0, 0])
axes[0, 0].set_title('Sepal Length Distribution by Species')

# 2. Box plot
sns.boxplot(data=df, x='species', y='petal_length', ax=axes[0, 1])
axes[0, 1].set_title('Petal Length by Species')

# 3. Scatter plot with regression
sns.regplot(data=df, x='sepal_length', y='petal_length', ax=axes[1, 0])
axes[1, 0].set_title('Sepal vs Petal Length (with regression)')

# 4. Correlation heatmap
correlation = df.select_dtypes(include=[np.number]).corr()
sns.heatmap(correlation, annot=True, cmap='coolwarm', center=0, ax=axes[1, 1])
axes[1, 1].set_title('Feature Correlation Matrix')

plt.tight_layout()
plt.show()

# Pair plot - see all relationships at once
sns.pairplot(df, hue='species', diag_kind='kde')
plt.show()
```

### 3. Plotly for Interactive Visualization (2 days)

Plotly creates **interactive, web-ready** visualizations.

| Topic | Description | Notebook |
|-------|-------------|----------|
| Basic Interactive | Scatter, line, bar | [09_plotly_basics.ipynb](./notebooks/09_plotly_basics.ipynb) |
| Express API | Quick plotting with px | [10_plotly_express.ipynb](./notebooks/10_plotly_express.ipynb) |
| Dashboards | Multi-chart layouts | [11_dashboards.ipynb](./notebooks/11_dashboards.ipynb) |

```python
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# Load data
df = px.data.gapminder()

# Interactive scatter plot with animation
fig = px.scatter(
    df, 
    x='gdpPercap', 
    y='lifeExp',
    size='pop', 
    color='continent',
    hover_name='country',
    animation_frame='year',
    animation_group='country',
    log_x=True,
    size_max=60,
    range_y=[25, 90],
    title='GDP vs Life Expectancy Over Time'
)
fig.show()

# Interactive 3D plot
fig_3d = px.scatter_3d(
    df.query('year == 2007'),
    x='gdpPercap',
    y='lifeExp',
    z='pop',
    color='continent',
    size='pop',
    hover_name='country',
    log_x=True,
    log_z=True,
    title='3D View: GDP, Life Expectancy, and Population (2007)'
)
fig_3d.show()
```

---

## 🎨 Visualization Gallery for ML

### 1. Model Performance Visualization

```python
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix, roc_curve, auc

# Confusion Matrix
def plot_confusion_matrix(y_true, y_pred, classes):
    """Plot a beautiful confusion matrix."""
    cm = confusion_matrix(y_true, y_pred)
    
    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(cm, interpolation='nearest', cmap='Blues')
    ax.figure.colorbar(im, ax=ax)
    
    ax.set(xticks=np.arange(cm.shape[1]),
           yticks=np.arange(cm.shape[0]),
           xticklabels=classes, yticklabels=classes,
           title='Confusion Matrix',
           ylabel='True Label',
           xlabel='Predicted Label')
    
    # Add text annotations
    thresh = cm.max() / 2.
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, format(cm[i, j], 'd'),
                   ha="center", va="center",
                   color="white" if cm[i, j] > thresh else "black")
    
    plt.tight_layout()
    return fig

# ROC Curve
def plot_roc_curve(y_true, y_scores):
    """Plot ROC curve with AUC score."""
    fpr, tpr, _ = roc_curve(y_true, y_scores)
    roc_auc = auc(fpr, tpr)
    
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(fpr, tpr, color='darkorange', lw=2, 
            label=f'ROC curve (AUC = {roc_auc:.3f})')
    ax.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel('False Positive Rate')
    ax.set_ylabel('True Positive Rate')
    ax.set_title('Receiver Operating Characteristic (ROC)')
    ax.legend(loc="lower right")
    
    return fig
```

### 2. Training Progress Visualization

```python
def plot_training_history(history):
    """Plot training and validation metrics over epochs."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Loss plot
    axes[0].plot(history['train_loss'], label='Training Loss', color='blue')
    axes[0].plot(history['val_loss'], label='Validation Loss', color='red')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].set_title('Model Loss Over Training')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # Accuracy plot
    axes[1].plot(history['train_acc'], label='Training Accuracy', color='blue')
    axes[1].plot(history['val_acc'], label='Validation Accuracy', color='red')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Accuracy')
    axes[1].set_title('Model Accuracy Over Training')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    return fig
```

### 3. Feature Importance Visualization

```python
def plot_feature_importance(feature_names, importances, top_n=20):
    """Plot feature importances as horizontal bar chart."""
    # Sort by importance
    indices = np.argsort(importances)[-top_n:]
    
    fig, ax = plt.subplots(figsize=(10, 8))
    ax.barh(range(len(indices)), importances[indices], color='steelblue')
    ax.set_yticks(range(len(indices)))
    ax.set_yticklabels([feature_names[i] for i in indices])
    ax.set_xlabel('Feature Importance')
    ax.set_title(f'Top {top_n} Most Important Features')
    
    plt.tight_layout()
    return fig
```

---

## 📊 Choosing the Right Chart

| Data Type | Question | Chart Type |
|-----------|----------|------------|
| Single numerical | Distribution? | Histogram, KDE |
| Single categorical | Counts? | Bar chart, Pie chart |
| Two numerical | Relationship? | Scatter plot, Line plot |
| Numerical + categorical | Comparison? | Box plot, Violin plot |
| Many numerical | Correlation? | Heatmap, Pair plot |
| Time series | Trend? | Line plot, Area plot |
| Parts of whole | Composition? | Pie chart, Stacked bar |
| Geographic | Location? | Map, Choropleth |

---

## 📖 Resources

### Official Documentation
- [Matplotlib Documentation](https://matplotlib.org/stable/contents.html)
- [Seaborn Documentation](https://seaborn.pydata.org/)
- [Plotly Documentation](https://plotly.com/python/)

### Galleries & Inspiration
- [Matplotlib Gallery](https://matplotlib.org/stable/gallery/index.html)
- [Seaborn Gallery](https://seaborn.pydata.org/examples/index.html)
- [Python Graph Gallery](https://www.python-graph-gallery.com/)

---

## ✅ Checklist

Before moving to the next phase, ensure you can:

- [ ] Create basic plots: line, scatter, bar, histogram
- [ ] Use subplots to create multi-panel figures
- [ ] Customize plots: colors, labels, legends, titles
- [ ] Create statistical visualizations with Seaborn
- [ ] Build interactive plots with Plotly
- [ ] Visualize model performance (confusion matrix, ROC curve)
- [ ] Choose appropriate chart types for different data

---

## ➡️ Next Steps

**Congratulations!** You've completed Phase 1: Foundations! 🎉

Proceed to Phase 2:
- [02-machine-learning/01-ml-fundamentals](../../02-machine-learning/01-ml-fundamentals/) - Start your ML journey!
