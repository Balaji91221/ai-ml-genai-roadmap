<div align="center">

![KBN](https://img.shields.io/badge/🧠_KBN-AI%2FML_Engineer-blue?style=for-the-badge&labelColor=black)
![ML](https://img.shields.io/badge/Machine_Learning-Expert-green?style=flat-square)
![DL](https://img.shields.io/badge/Deep_Learning-PyTorch%20|%20TensorFlow-red?style=flat-square)
![GenAI](https://img.shields.io/badge/GenAI-LLMs%20|%20RAG-purple?style=flat-square)

**Kelavath Balaji Naik** · AI/ML Engineer

</div>

---

# 🖼️ Convolutional Neural Networks (CNNs)

> **Author:** Kelavath Balaji Naik

<div align="center">

![CNN](https://img.shields.io/badge/Level-Intermediate-orange)
![Duration](https://img.shields.io/badge/Duration-2--3%20Weeks-blue)
![Prerequisites](https://img.shields.io/badge/Prerequisites-Neural%20Network%20Basics-lightgrey)

</div>

---

## 📋 Overview

**What are Convolutional Neural Networks?**

CNNs are specialized neural networks designed for **processing grid-like data**, particularly images. They're the foundation of modern computer vision.

### Why CNNs for Images?

Regular neural networks don't scale well for images:
- A 224×224 RGB image = 150,528 features
- Fully connected layer would need millions of parameters
- No understanding of spatial relationships

CNNs solve this with:
1. **Local connectivity**: Neurons connect only to nearby pixels
2. **Parameter sharing**: Same filter weights applied across the image
3. **Translation invariance**: Detect features regardless of position

---

## 🏗️ CNN Architecture

```
INPUT IMAGE (224×224×3)
        │
        ▼
┌─────────────────────┐
│   CONVOLUTION       │  Extract features (edges, textures)
│   + ReLU            │
└─────────────────────┘
        │
        ▼
┌─────────────────────┐
│   POOLING           │  Reduce spatial dimensions
│   (Max/Average)     │
└─────────────────────┘
        │
        ▼
   [Repeat Conv + Pool blocks]
        │
        ▼
┌─────────────────────┐
│   FLATTEN           │  Convert to 1D vector
└─────────────────────┘
        │
        ▼
┌─────────────────────┐
│   FULLY CONNECTED   │  Classification/Regression
│   + Softmax         │
└─────────────────────┘
        │
        ▼
OUTPUT (Class Probabilities)
```

---

## 🎯 Learning Objectives

By the end of this module, you will:

- ✅ Understand convolution operations and filters
- ✅ Know how pooling layers work
- ✅ Build CNNs from scratch and with PyTorch
- ✅ Use transfer learning with pretrained models
- ✅ Apply data augmentation techniques
- ✅ Debug and visualize CNN features

---

## 🧩 Visual Guide to CNNs

### 1. Complete CNN Architecture Overview

```
          CONVOLUTIONAL NEURAL NETWORK - COMPLETE ARCHITECTURE
    ═══════════════════════════════════════════════════════════════════
    
    
    INPUT IMAGE                FEATURE EXTRACTION               CLASSIFICATION
    ───────────               ─────────────────               ──────────────
    
    ┌─────────────┐     ┌─────────┐    ┌─────────┐    ┌───────────────────┐
    │             │     │  CONV   │    │  CONV   │    │                   │
    │   IMAGE     │────►│    +    │───►│    +    │───►│  FULLY CONNECTED  │───► OUTPUT
    │  224×224×3  │     │ POOL    │    │ POOL    │    │      LAYERS       │    CLASSES
    │             │     │         │    │         │    │                   │
    └─────────────┘     └─────────┘    └─────────┘    └───────────────────┘
    
         RGB              Block 1        Block 2         Classification
        Image            Features       Features            Head
    
    
    DETAILED LAYER-BY-LAYER VIEW:
    ─────────────────────────────
    
    INPUT        CONV1      POOL1      CONV2      POOL2      FLATTEN    FC      OUTPUT
    224×224×3 → 224×224×64 → 112×112×64 → 112×112×128 → 56×56×128 → 401,408 → 4096 → 1000
    
    ┌───────┐   ┌───────┐   ┌─────┐   ┌───────┐   ┌────┐    ┌────┐   ┌───┐   ┌────┐
    │▓▓▓▓▓▓▓│   │░░░░░░░│   │░░░░░│   │░░░░░░░│   │░░░░│    │    │   │   │   │Cat │
    │▓▓▓▓▓▓▓│   │░░░░░░░│   │░░░░░│   │░░░░░░░│   │░░░░│───►│====│──►│===│──►│0.95│
    │▓▓▓▓▓▓▓│   │░░░░░░░│   │░░░░░│   │░░░░░░░│   │░░░░│    │    │   │   │   │Dog │
    │▓▓▓▓▓▓▓│   │64 maps│   │     │   │128maps│   │    │    │    │   │   │   │0.03│
    └───────┘   └───────┘   └─────┘   └───────┘   └────┘    └────┘   └───┘   └────┘
    
       ↓            ↓          ↓          ↓          ↓         ↓        ↓        ↓
    150,528    3,211,264    802,816   1,605,632   401,408   401,408   4,096    1,000
    values      values      values     values     values     flat     neurons  classes
    
    
    WHAT EACH STAGE LEARNS:
    ───────────────────────
    
    ┌──────────────────────────────────────────────────────────────────┐
    │  EARLY LAYERS (Conv1-2)          MIDDLE LAYERS (Conv3-4)        │
    │  ─────────────────────           ───────────────────────        │
    │                                                                  │
    │  ┌───┐  ┌───┐  ┌───┐            ┌─────┐  ┌─────┐  ┌─────┐      │
    │  │ / │  │ ─ │  │ │ │            │ 👁️  │  │ 👃  │  │ 🦻  │      │
    │  └───┘  └───┘  └───┘            └─────┘  └─────┘  └─────┘      │
    │  Edges  Lines  Corners           Eyes    Noses   Ears          │
    │                                                                  │
    │  DEEP LAYERS (Conv5+)            OUTPUT LAYER                   │
    │  ────────────────────            ────────────                   │
    │                                                                  │
    │  ┌─────────┐  ┌─────────┐       ┌─────────────────────┐        │
    │  │  🐱    │  │  🐕    │       │ Cat: 0.95           │        │
    │  │ (face)  │  │ (face)  │       │ Dog: 0.03           │        │
    │  └─────────┘  └─────────┘       │ Bird: 0.02          │        │
    │  Cat faces    Dog faces         └─────────────────────┘        │
    └──────────────────────────────────────────────────────────────────┘
```

### 2. Convolution Operation Step-by-Step

```
          CONVOLUTION OPERATION - HOW IT WORKS
    ═══════════════════════════════════════════════════════════════════
    
    
    THE IDEA: Slide a small filter over the image, compute dot products
    
    
    STEP-BY-STEP EXAMPLE (3×3 filter on 5×5 image):
    ────────────────────────────────────────────────
    
    INPUT IMAGE (5×5)              FILTER/KERNEL (3×3)
    ┌─────┬─────┬─────┬─────┬─────┐     ┌─────┬─────┬─────┐
    │  1  │  2  │  3  │  0  │  1  │     │  1  │  0  │ -1  │
    ├─────┼─────┼─────┼─────┼─────┤     ├─────┼─────┼─────┤
    │  4  │  5  │  6  │  1  │  2  │     │  2  │  0  │ -2  │  ← Vertical
    ├─────┼─────┼─────┼─────┼─────┤     ├─────┼─────┼─────┤    Edge
    │  7  │  8  │  9  │  2  │  0  │     │  1  │  0  │ -1  │    Detector
    ├─────┼─────┼─────┼─────┼─────┤     └─────┴─────┴─────┘
    │  2  │  3  │  4  │  1  │  1  │
    ├─────┼─────┼─────┼─────┼─────┤
    │  1  │  0  │  2  │  3  │  2  │
    └─────┴─────┴─────┴─────┴─────┘
    
    
    POSITION 1 (top-left):
    ┌─────┬─────┬─────┐─────┬─────┐
    │█ 1 █│█ 2 █│█ 3 █│  0  │  1  │     (1×1) + (2×0) + (3×-1) +
    ├─────┼─────┼─────┼─────┼─────┤     (4×2) + (5×0) + (6×-2) +
    │█ 4 █│█ 5 █│█ 6 █│  1  │  2  │     (7×1) + (8×0) + (9×-1)
    ├─────┼─────┼─────┼─────┼─────┤     
    │█ 7 █│█ 8 █│█ 9 █│  2  │  0  │     = 1 + 0 - 3 + 8 + 0 - 12 + 7 + 0 - 9
    ├─────┼─────┼─────┼─────┼─────┤     = -8
    │  2  │  3  │  4  │  1  │  1  │
    └─────┴─────┴─────┴─────┴─────┘
                                        OUTPUT[0,0] = -8
    
    
    POSITION 2 (slide right by 1):
    ┌─────┬─────┬─────┬─────┬─────┐
    │  1  │█ 2 █│█ 3 █│█ 0 █│  1  │     (2×1) + (3×0) + (0×-1) +
    ├─────┼─────┼─────┼─────┼─────┤     (5×2) + (6×0) + (1×-2) +
    │  4  │█ 5 █│█ 6 █│█ 1 █│  2  │     (8×1) + (9×0) + (2×-1)
    ├─────┼─────┼─────┼─────┼─────┤     
    │  7  │█ 8 █│█ 9 █│█ 2 █│  0  │     = 2 + 0 + 0 + 10 + 0 - 2 + 8 + 0 - 2
    ├─────┼─────┼─────┼─────┼─────┤     = 16
    │  2  │  3  │  4  │  1  │  1  │
    └─────┴─────┴─────┴─────┴─────┘
                                        OUTPUT[0,1] = 16
    
    
    COMPLETE OUTPUT (Feature Map) 3×3:
    ┌─────┬─────┬─────┐
    │ -8  │  16 │  -4 │
    ├─────┼─────┼─────┤
    │  6  │  12 │  -2 │
    ├─────┼─────┼─────┤
    │  4  │  8  │  6  │
    └─────┴─────┴─────┘
    
    
    OUTPUT SIZE FORMULA:
    ────────────────────
    
    ┌──────────────────────────────────────────────────────────────────┐
    │                                                                  │
    │   Output Size = ⌊(Input - Filter + 2×Padding) / Stride⌋ + 1     │
    │                                                                  │
    │   Example: Input=5, Filter=3, Padding=0, Stride=1               │
    │            Output = (5 - 3 + 0) / 1 + 1 = 3                     │
    │                                                                  │
    │   With Padding=1:                                                │
    │            Output = (5 - 3 + 2) / 1 + 1 = 5  (same size!)       │
    │                                                                  │
    └──────────────────────────────────────────────────────────────────┘
    
    
    MULTI-CHANNEL CONVOLUTION (RGB Image):
    ──────────────────────────────────────
    
    INPUT (5×5×3)         3 FILTERS (3×3×3)        OUTPUT (3×3×1)
    ┌───────────┐         ┌─────────┐              
    │  R  G  B  │         │Filter R │              
    │  Channel  │    *    │Filter G │    =    Single Feature Map
    │  (5×5×3)  │         │Filter B │              (3×3×1)
    └───────────┘         └─────────┘              
    
    For 64 output channels → 64 different 3×3×3 filters!
```

### 3. Feature Map Generation

```
          FEATURE MAP GENERATION - WHAT CNNs SEE
    ═══════════════════════════════════════════════════════════════════
    
    
    MULTIPLE FILTERS → MULTIPLE FEATURE MAPS:
    ──────────────────────────────────────────
    
                         FILTER 1        FILTER 2        FILTER 3
                         (Edge─)         (Edge│)         (Corner)
                         ┌─────┐         ┌─────┐         ┌─────┐
                         │-1 0 1│         │-1-1-1│        │ 0 1 1│
                         │-1 0 1│         │ 0 0 0│        │-1 0 1│
                         │-1 0 1│         │ 1 1 1│        │-1-1 0│
                         └─────┘         └─────┘         └─────┘
                             │               │               │
                             ▼               ▼               ▼
    ┌──────────┐       ┌──────────┐   ┌──────────┐   ┌──────────┐
    │          │       │▓▓▓   ▓▓▓│   │▓▓▓▓▓▓▓▓▓▓│   │▓▓        │
    │  INPUT   │       │▓▓▓   ▓▓▓│   │          │   │▓▓        │
    │  IMAGE   │  ───► │▓▓▓   ▓▓▓│   │          │   │          │
    │          │       │▓▓▓   ▓▓▓│   │▓▓▓▓▓▓▓▓▓▓│   │        ▓▓│
    │          │       │▓▓▓   ▓▓▓│   │          │   │        ▓▓│
    └──────────┘       └──────────┘   └──────────┘   └──────────┘
                        Vertical       Horizontal       Corner
                        Edges          Edges           Features
    
                           ╲               │              ╱
                            ╲              │             ╱
                             ╲             │            ╱
                              ▼            ▼           ▼
                        ┌────────────────────────────────┐
                        │     STACKED FEATURE MAPS       │
                        │         (H × W × C)            │
                        │    C = number of filters       │
                        └────────────────────────────────┘
    
    
    HIERARCHICAL FEATURE LEARNING:
    ──────────────────────────────
    
    LAYER 1          LAYER 2          LAYER 3          LAYER 4
    ─────────        ─────────        ─────────        ─────────
    
    ┌───┐            ┌─────┐          ┌───────┐        ┌─────────┐
    │ / │            │ ╱╲  │          │  /\   │        │  ^..^   │
    └───┘            └─────┘          │ /  \  │        │ (o  o)  │
    Edge             Corner           └───────┘        │  >ω<   │
                                      Triangle         └─────────┘
    ┌───┐            ┌─────┐          ┌───────┐          Cat Face!
    │ ─ │            │  ◯  │          │ ◯  ◯  │
    └───┘            └─────┘          └───────┘
    Line             Circle            Eyes
    
    Complexity:  LOW ──────────────────────────────────► HIGH
    Receptive
    Field Size:  3×3 ──────────────────────────────────► ENTIRE IMAGE
```

### 4. Pooling Operations

```
          POOLING LAYERS - DOWNSAMPLING FEATURE MAPS
    ═══════════════════════════════════════════════════════════════════
    
    
    PURPOSE: Reduce spatial dimensions, increase robustness to position
    
    
    MAX POOLING (Most Common):
    ──────────────────────────
    
    Takes MAXIMUM value from each pooling window
    
    INPUT (4×4)                    MAX POOL 2×2, stride=2          OUTPUT (2×2)
    ┌─────┬─────┬─────┬─────┐                                      ┌─────┬─────┐
    │  1  │  3  │  5  │  2  │     ┌───────────┐                    │     │     │
    ├─────┼─────┼─────┼─────┤     │ max(1,3,  │                    │  6  │  8  │
    │  4  │  6  │  7  │  8  │ ──► │     4,6)=6│  "Keep strongest"  ├─────┼─────┤
    ├─────┼─────┼─────┼─────┤     └───────────┘      signal        │ 14  │ 16  │
    │  9  │ 11  │ 13  │ 15  │                                      │     │     │
    ├─────┼─────┼─────┼─────┤                                      └─────┴─────┘
    │ 10  │ 14  │ 12  │ 16  │
    └─────┴─────┴─────┴─────┘
    
       Highlighted regions:
       ┌─────┬─────┬─────┬─────┐
       │█ 1 █│█ 3 █│░ 5 ░│░ 2 ░│
       ├─────┼─────┼─────┼─────┤
       │█ 4 █│█ 6 █│░ 7 ░│░ 8 ░│   █ → 6 (max)   ░ → 8 (max)
       ├─────┼─────┼─────┼─────┤
       │▒ 9 ▒│▒ 11▒│▓ 13▓│▓ 15▓│   ▒ → 14 (max)  ▓ → 16 (max)
       ├─────┼─────┼─────┼─────┤
       │▒ 10▒│▒ 14▒│▓ 12▓│▓ 16▓│
       └─────┴─────┴─────┴─────┘
    
    
    AVERAGE POOLING:
    ────────────────
    
    Takes AVERAGE value from each pooling window
    
    INPUT (4×4)                    AVG POOL 2×2, stride=2          OUTPUT (2×2)
    ┌─────┬─────┬─────┬─────┐                                      ┌─────┬─────┐
    │  1  │  3  │  5  │  2  │     ┌───────────┐                    │     │     │
    ├─────┼─────┼─────┼─────┤     │avg(1,3,   │                    │ 3.5 │ 5.5 │
    │  4  │  6  │  7  │  8  │ ──► │   4,6)=3.5│  "Smooth average"  ├─────┼─────┤
    ├─────┼─────┼─────┼─────┤     └───────────┘                    │  11 │  14 │
    │  9  │ 11  │ 13  │ 15  │                                      │     │     │
    ├─────┼─────┼─────┼─────┤                                      └─────┴─────┘
    │ 10  │ 14  │ 12  │ 16  │
    └─────┴─────┴─────┴─────┘
    
    
    GLOBAL AVERAGE POOLING (GAP):
    ─────────────────────────────
    
    Average ENTIRE feature map to single value (used before final layer)
    
    INPUT (4×4×3)                    GLOBAL AVG POOL                OUTPUT (1×1×3)
    ┌──────────────┐                                                ┌───────────┐
    │ Feature Map 1│ ───► avg(all 16 values) = 8.5  ──────────────► │    8.5    │
    ├──────────────┤                                                ├───────────┤
    │ Feature Map 2│ ───► avg(all 16 values) = 4.2  ──────────────► │    4.2    │
    ├──────────────┤                                                ├───────────┤
    │ Feature Map 3│ ───► avg(all 16 values) = 12.1 ──────────────► │   12.1    │
    └──────────────┘                                                └───────────┘
    
    7×7×512 ──► GAP ──► 1×1×512  (Replaces fully connected layer!)
    
    
    POOLING COMPARISON:
    ───────────────────
    
    ┌─────────────────────────────────────────────────────────────────┐
    │  MAX POOLING                                                    │
    │  • Keeps strongest activations (features)                       │
    │  • Good for detecting presence of features                      │
    │  • Most common choice                                           │
    │                                                                 │
    │  AVERAGE POOLING                                                │
    │  • Considers all values                                         │
    │  • Smoother, less aggressive                                    │
    │  • Sometimes used in final layers                               │
    │                                                                 │
    │  GLOBAL AVERAGE POOLING                                         │
    │  • Reduces each channel to single value                         │
    │  • Reduces overfitting (fewer parameters than FC)               │
    │  • Used in modern architectures (ResNet, EfficientNet)          │
    └─────────────────────────────────────────────────────────────────┘
```

### 5. Famous CNN Architectures Timeline

```
          CNN ARCHITECTURE EVOLUTION TIMELINE
    ═══════════════════════════════════════════════════════════════════
    
    
    1998        2012        2014        2014        2015        2019        2020
      │           │           │           │           │           │           │
      ▼           ▼           ▼           ▼           ▼           ▼           ▼
    ┌─────┐   ┌─────────┐ ┌───────┐ ┌──────────┐ ┌────────┐ ┌───────────┐ ┌─────┐
    │LeNet│───│ AlexNet │─│  VGG  │─│GoogLeNet │─│ ResNet │─│EfficientNet│─│ViT │
    └─────┘   └─────────┘ └───────┘ └──────────┘ └────────┘ └───────────┘ └─────┘
       │           │           │           │           │           │          │
       │           │           │           │           │           │          │
    First CNN   Deep CNNs    Deeper    Inception   Skip       Compound   Trans-
    success     GPU train    (19 lyr)  modules     Connects   Scaling    formers
    
    
    ┌────────────────────────────────────────────────────────────────────────────┐
    │  LeNet-5 (1998) - Yann LeCun                                               │
    │  ──────────────────────────────                                            │
    │  • First successful CNN for digit recognition                              │
    │  • 2 conv layers + 2 FC layers                                            │
    │  • ~60K parameters                                                         │
    │                                                                            │
    │  INPUT ──► CONV ──► POOL ──► CONV ──► POOL ──► FC ──► FC ──► OUTPUT       │
    │  32×32       28       14       10        5      120    84      10          │
    └────────────────────────────────────────────────────────────────────────────┘
    
    ┌────────────────────────────────────────────────────────────────────────────┐
    │  AlexNet (2012) - Krizhevsky et al.                                        │
    │  ──────────────────────────────────                                        │
    │  • Won ImageNet 2012 (started deep learning boom!)                         │
    │  • ReLU activation, Dropout, GPU training                                  │
    │  • ~60M parameters                                                         │
    │                                                                            │
    │  INPUT ──► CONV ──► CONV ──► CONV ──► CONV ──► CONV ──► FC ──► FC ──► OUT │
    │  224×224   96      256      384      384      256     4096   4096   1000   │
    │  (11×11)  (5×5)   (3×3)   (3×3)   (3×3)                                   │
    └────────────────────────────────────────────────────────────────────────────┘
    
    ┌────────────────────────────────────────────────────────────────────────────┐
    │  VGG (2014) - Simonyan & Zisserman                                         │
    │  ─────────────────────────────────                                         │
    │  • Simple and uniform architecture                                         │
    │  • Only 3×3 filters (stack them for larger receptive field)               │
    │  • 16-19 layers, ~138M parameters                                          │
    │                                                                            │
    │  Philosophy: 2 layers of 3×3 = effective 5×5 receptive field              │
    │              3 layers of 3×3 = effective 7×7 receptive field              │
    │                                                                            │
    │  VGG-16:                                                                   │
    │  [64]×2 ──► [128]×2 ──► [256]×3 ──► [512]×3 ──► [512]×3 ──► FC×3          │
    │   POOL       POOL        POOL        POOL        POOL                      │
    └────────────────────────────────────────────────────────────────────────────┘
    
    ┌────────────────────────────────────────────────────────────────────────────┐
    │  ResNet (2015) - He et al.                                                 │
    │  ─────────────────────────                                                 │
    │  • Skip connections (residual learning)                                    │
    │  • Enabled training of 100+ layer networks!                                │
    │  • Won ImageNet 2015 with 152 layers                                       │
    │                                                                            │
    │  Residual Block:                                                           │
    │                                                                            │
    │       x ─────────────────────────┐                                         │
    │       │                          │                                         │
    │       ▼                          │                                         │
    │   ┌───────┐                      │                                         │
    │   │Conv 3×3│                     │                                         │
    │   │  BN    │                     │ Identity                                │
    │   │ ReLU   │                     │ Shortcut                                │
    │   └───┬───┘                      │                                         │
    │       ▼                          │                                         │
    │   ┌───────┐                      │                                         │
    │   │Conv 3×3│                     │                                         │
    │   │  BN    │                     │                                         │
    │   └───┬───┘                      │                                         │
    │       │         ┌───┐            │                                         │
    │       └────────►│ + │◄───────────┘                                         │
    │                 └─┬─┘                                                       │
    │                   │                                                         │
    │                 ReLU                                                        │
    │                   │                                                         │
    │                   ▼                                                         │
    │               F(x) + x   ← "Learn residual, not full mapping"             │
    └────────────────────────────────────────────────────────────────────────────┘
    
    ┌────────────────────────────────────────────────────────────────────────────┐
    │  EfficientNet (2019) - Tan & Le                                            │
    │  ──────────────────────────────                                            │
    │  • Compound scaling (width × depth × resolution)                           │
    │  • Most efficient accuracy/params tradeoff                                 │
    │  • B0-B7 variants                                                          │
    │                                                                            │
    │  Scaling Philosophy:                                                       │
    │                                                                            │
    │  ┌───────────┐    ┌───────────────┐    ┌───────────────────┐              │
    │  │ Baseline  │    │ Width Scaling │    │  Depth Scaling    │              │
    │  │  (B0)     │    │  (more filters│    │  (more layers)    │              │
    │  │ ┌─┐ ┌─┐   │    │  ┌──┐ ┌──┐   │    │ ┌─┐ ┌─┐ ┌─┐ ┌─┐  │              │
    │  │ └─┘ └─┘   │    │  └──┘ └──┘   │    │ └─┘ └─┘ └─┘ └─┘  │              │
    │  └───────────┘    └───────────────┘    └───────────────────┘              │
    │                                                                            │
    │  Compound Scaling: Scale ALL dimensions together optimally!                │
    └────────────────────────────────────────────────────────────────────────────┘
```

### 6. Skip Connections and Residual Blocks

```
          SKIP CONNECTIONS - ENABLING DEEP NETWORKS
    ═══════════════════════════════════════════════════════════════════
    
    
    THE PROBLEM WITH DEEP NETWORKS:
    ────────────────────────────────
    
    Plain Network                    Residual Network
    (Degradation Problem)            (Skip Connections)
    
         x                                x ─────────────────┐
         │                                │                  │
         ▼                                ▼                  │
     ┌───────┐                        ┌───────┐              │
     │Layer 1│                        │Layer 1│              │
     └───┬───┘                        └───┬───┘              │
         │                                │                  │
         ▼                                ▼                  │
     ┌───────┐                        ┌───────┐              │
     │Layer 2│                        │Layer 2│              │
     └───┬───┘                        └───┬───┘              │
         │                                │                  │
         ▼                                │     ┌───┐        │
         y                                └────►│ + │◄───────┘
                                               └─┬─┘
                                                 │
    y = F(x)                                     ▼
    "Must learn full                         y = F(x) + x
    transformation"                          "Only learn
                                             residual F(x)"
    
    
    WHY SKIP CONNECTIONS HELP:
    ──────────────────────────
    
    ┌──────────────────────────────────────────────────────────────────┐
    │  1. GRADIENT HIGHWAY                                             │
    │     • Gradients flow directly through skip connections           │
    │     • No vanishing gradient through identity mapping             │
    │                                                                  │
    │  2. EASIER OPTIMIZATION                                          │
    │     • If optimal is identity, just learn F(x) = 0                │
    │     • Easier than learning H(x) = x from scratch                 │
    │                                                                  │
    │  3. ENSEMBLE EFFECT                                              │
    │     • Network behaves like ensemble of shallow networks          │
    │     • Many paths for information to flow                         │
    └──────────────────────────────────────────────────────────────────┘
    
    
    RESIDUAL BLOCK VARIATIONS:
    ──────────────────────────
    
    Basic Block (ResNet-18/34)       Bottleneck Block (ResNet-50/101/152)
    
         x                                    x
         │                                    │
         ├─────────────────┐                  ├─────────────────────┐
         ▼                 │                  ▼                     │
    ┌─────────┐            │             ┌─────────┐                │
    │ Conv 3×3│            │             │ Conv 1×1│ ← Reduce       │
    │ BN, ReLU│            │             │ BN, ReLU│   channels     │
    └────┬────┘            │             └────┬────┘                │
         ▼                 │                  ▼                     │
    ┌─────────┐            │             ┌─────────┐                │
    │ Conv 3×3│            │             │ Conv 3×3│ ← Process      │
    │   BN    │            │             │ BN, ReLU│                │
    └────┬────┘            │             └────┬────┘                │
         │     ┌───┐       │                  ▼                     │
         └────►│ + │◄──────┘             ┌─────────┐                │
               └─┬─┘                     │ Conv 1×1│ ← Expand       │
                 │                       │   BN    │   channels     │
               ReLU                      └────┬────┘                │
                 │                            │     ┌───┐           │
                 ▼                            └────►│ + │◄──────────┘
                                                   └─┬─┘
                                                     │
                                                   ReLU
                                                     │
                                                     ▼
```

### 7. Transfer Learning Workflow

```
          TRANSFER LEARNING - LEVERAGING PRETRAINED MODELS
    ═══════════════════════════════════════════════════════════════════
    
    
    THE CONCEPT:
    ────────────
    
    Use knowledge learned from large dataset (ImageNet) for new task
    
    
         IMAGENET PRETRAINED                YOUR SMALL DATASET
         (1.2M images, 1000 classes)        (1000 images, 10 classes)
    
              ┌─────────────┐                    ┌───────────┐
              │  1.2M imgs  │                    │  1K imgs  │
              │  1000 cats  │                    │  Dogs vs  │
              └──────┬──────┘                    │   Cats    │
                     │                           └─────┬─────┘
                     ▼                                 │
              ┌─────────────┐                          │
              │  PRETRAINED │──────────────────────────┘
              │   RESNET    │        Transfer!
              │   WEIGHTS   │
              └─────────────┘
    
    
    TWO APPROACHES:
    ───────────────
    
    
    1. FEATURE EXTRACTION (Freeze backbone)
    ────────────────────────────────────────
    
    ┌─────────────────────────────────────────────────────────────────┐
    │                                                                 │
    │   ┌─────────────────────────────────┐   ┌───────────────────┐  │
    │   │      PRETRAINED BACKBONE        │   │  NEW CLASSIFIER   │  │
    │   │      (FROZEN - no updates)      │   │  (Train this!)    │  │
    │   │                                 │   │                   │  │
    │   │  Conv1 → Conv2 → ... → ConvN    │──►│  FC → Softmax    │  │
    │   │        🔒         🔒             │   │  (Random init)    │  │
    │   │                                 │   │                   │  │
    │   └─────────────────────────────────┘   └───────────────────┘  │
    │                                                                 │
    │   ✓ Fast training                                              │
    │   ✓ Works with very small datasets                             │
    │   ✓ Less risk of overfitting                                   │
    │                                                                 │
    └─────────────────────────────────────────────────────────────────┘
    
    
    2. FINE-TUNING (Unfreeze some/all layers)
    ──────────────────────────────────────────
    
    ┌─────────────────────────────────────────────────────────────────┐
    │                                                                 │
    │   ┌─────────────────────────────────┐   ┌───────────────────┐  │
    │   │      PRETRAINED BACKBONE        │   │  NEW CLASSIFIER   │  │
    │   │                                 │   │                   │  │
    │   │  Conv1 → Conv2 → Conv3 → Conv4  │──►│  FC → Softmax    │  │
    │   │   🔒      🔒      🔓      🔓     │   │       🔓          │  │
    │   │ frozen  frozen  train   train   │   │                   │  │
    │   │                                 │   │                   │  │
    │   └─────────────────────────────────┘   └───────────────────┘  │
    │                                                                 │
    │   ✓ Better accuracy (adapts features to your data)             │
    │   ✓ Use lower learning rate for pretrained layers              │
    │   ⚠️ Needs more data to avoid overfitting                       │
    │                                                                 │
    └─────────────────────────────────────────────────────────────────┘
    
    
    STEP-BY-STEP WORKFLOW:
    ──────────────────────
    
    Step 1: Load pretrained model
    ┌────────────────────────────┐
    │ model = resnet50(          │
    │     weights='IMAGENET1K_V1'│
    │ )                          │
    └────────────────────────────┘
    
                │
                ▼
    
    Step 2: Freeze backbone
    ┌────────────────────────────┐
    │ for param in model.        │
    │     parameters():          │
    │     param.requires_grad =  │
    │         False              │
    └────────────────────────────┘
    
                │
                ▼
    
    Step 3: Replace classifier head
    ┌────────────────────────────┐
    │ num_features = model.fc.   │
    │     in_features            │
    │ model.fc = nn.Linear(      │
    │     num_features,          │
    │     num_classes=10         │
    │ )                          │
    └────────────────────────────┘
    
                │
                ▼
    
    Step 4: Train on your data
    ┌────────────────────────────┐
    │ # High LR for new head     │
    │ optimizer = Adam(          │
    │     model.fc.parameters(), │
    │     lr=0.001               │
    │ )                          │
    └────────────────────────────┘
    
                │
                ▼
    
    Step 5 (Optional): Fine-tune backbone
    ┌────────────────────────────┐
    │ # Unfreeze last few layers │
    │ for param in model.        │
    │     layer4.parameters():   │
    │     param.requires_grad =  │
    │         True               │
    │                            │
    │ # Lower LR for pretrained  │
    │ optimizer = Adam([         │
    │   {'params': model.layer4, │
    │    'lr': 1e-5},            │
    │   {'params': model.fc,     │
    │    'lr': 1e-3}             │
    │ ])                         │
    └────────────────────────────┘
    
    
    WHEN TO USE WHAT:
    ─────────────────
    
    ┌─────────────────────────────────────────────────────────────────┐
    │  SMALL DATASET + SIMILAR DOMAIN (e.g., medical images)         │
    │  → Feature extraction (freeze all)                              │
    │                                                                 │
    │  MEDIUM DATASET + SIMILAR DOMAIN                                │
    │  → Fine-tune last few layers                                    │
    │                                                                 │
    │  LARGE DATASET + DIFFERENT DOMAIN                               │
    │  → Fine-tune entire network (or train from scratch)            │
    └─────────────────────────────────────────────────────────────────┘
```

---

## 📚 Topics Covered

| Topic | Description | Notebook |
|-------|-------------|----------|
| Convolution Operation | How filters detect features | [01_convolution.ipynb](./notebooks/01_convolution.ipynb) |
| Pooling Layers | Max pooling, average pooling | [02_pooling.ipynb](./notebooks/02_pooling.ipynb) |
| CNN Architecture | Building complete CNNs | [03_cnn_architecture.ipynb](./notebooks/03_cnn_architecture.ipynb) |
| Image Classification | CIFAR-10, ImageNet | [04_image_classification.ipynb](./notebooks/04_image_classification.ipynb) |
| Transfer Learning | Using pretrained models | [05_transfer_learning.ipynb](./notebooks/05_transfer_learning.ipynb) |
| Data Augmentation | Improving generalization | [06_data_augmentation.ipynb](./notebooks/06_data_augmentation.ipynb) |
| Feature Visualization | Understanding what CNNs learn | [07_feature_visualization.ipynb](./notebooks/07_feature_visualization.ipynb) |

---

## 🔬 Deep Dive: Convolution Operation

### What is Convolution?

Convolution is a mathematical operation that slides a small matrix (filter/kernel) over the input and computes element-wise multiplication + sum at each position.

```python
"""
CONVOLUTION OPERATION
=====================
A filter slides over the image, computing dot products to create a feature map.
"""

import numpy as np
import matplotlib.pyplot as plt

def convolve2d(image, kernel, stride=1, padding=0):
    """
    Perform 2D convolution on an image.
    
    Parameters:
        image: Input image (H x W)
        kernel: Convolution filter (K x K)
        stride: Step size for sliding the kernel
        padding: Zero-padding around the image
    
    Returns:
        Feature map (output)
    """
    # Add padding
    if padding > 0:
        image = np.pad(image, padding, mode='constant', constant_values=0)
    
    # Get dimensions
    h, w = image.shape
    kh, kw = kernel.shape
    
    # Calculate output dimensions
    out_h = (h - kh) // stride + 1
    out_w = (w - kw) // stride + 1
    
    # Initialize output
    output = np.zeros((out_h, out_w))
    
    # Perform convolution
    for i in range(out_h):
        for j in range(out_w):
            # Extract region
            region = image[i*stride:i*stride+kh, j*stride:j*stride+kw]
            # Element-wise multiplication and sum
            output[i, j] = np.sum(region * kernel)
    
    return output

# Example: Edge detection
image = np.array([
    [0, 0, 0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0, 0, 0],
    [0, 0, 255, 255, 255, 0, 0],
    [0, 0, 255, 255, 255, 0, 0],
    [0, 0, 255, 255, 255, 0, 0],
    [0, 0, 0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0, 0, 0]
], dtype=np.float32)

# Sobel edge detection kernel (horizontal edges)
sobel_horizontal = np.array([
    [-1, -2, -1],
    [ 0,  0,  0],
    [ 1,  2,  1]
], dtype=np.float32)

# Apply convolution
edges = convolve2d(image, sobel_horizontal)

# Visualize
fig, axes = plt.subplots(1, 3, figsize=(12, 4))
axes[0].imshow(image, cmap='gray')
axes[0].set_title('Original Image')
axes[1].imshow(sobel_horizontal, cmap='gray')
axes[1].set_title('Sobel Filter')
axes[2].imshow(edges, cmap='gray')
axes[2].set_title('Edge Detection Result')
plt.show()
```

### Common Filters

```python
# Different filters detect different features

# Edge detection
sobel_x = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]])  # Vertical edges
sobel_y = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]])  # Horizontal edges

# Sharpening
sharpen = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]])

# Blur (averaging)
blur = np.ones((3, 3)) / 9

# Gaussian blur
gaussian = np.array([[1, 2, 1], [2, 4, 2], [1, 2, 1]]) / 16
```

---

## 🏊 Pooling Layers

```python
"""
POOLING OPERATIONS
==================
Reduce spatial dimensions while retaining important information.
"""

def max_pool2d(feature_map, pool_size=2, stride=2):
    """
    Max pooling: Take the maximum value in each region.
    Captures the most prominent features.
    """
    h, w = feature_map.shape
    out_h = h // stride
    out_w = w // stride
    
    output = np.zeros((out_h, out_w))
    
    for i in range(out_h):
        for j in range(out_w):
            region = feature_map[i*stride:i*stride+pool_size, 
                                 j*stride:j*stride+pool_size]
            output[i, j] = np.max(region)
    
    return output

def avg_pool2d(feature_map, pool_size=2, stride=2):
    """
    Average pooling: Take the average value in each region.
    Smoother output, less loss of information.
    """
    h, w = feature_map.shape
    out_h = h // stride
    out_w = w // stride
    
    output = np.zeros((out_h, out_w))
    
    for i in range(out_h):
        for j in range(out_w):
            region = feature_map[i*stride:i*stride+pool_size, 
                                 j*stride:j*stride+pool_size]
            output[i, j] = np.mean(region)
    
    return output

# Example
feature_map = np.array([
    [1, 2, 3, 4],
    [5, 6, 7, 8],
    [9, 10, 11, 12],
    [13, 14, 15, 16]
])

print("Original:\n", feature_map)
print("\nMax Pool 2x2:\n", max_pool2d(feature_map))
print("\nAvg Pool 2x2:\n", avg_pool2d(feature_map))
```

---

## 🔧 Building CNNs with PyTorch

### Basic CNN for CIFAR-10

```python
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms

class CNN(nn.Module):
    def __init__(self, num_classes=10):
        super(CNN, self).__init__()
        
        # Convolutional layers
        self.conv_layers = nn.Sequential(
            # Conv Block 1: 3 -> 32 channels
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),  # 32x32 -> 16x16
            nn.Dropout(0.25),
            
            # Conv Block 2: 32 -> 64 channels
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),  # 16x16 -> 8x8
            nn.Dropout(0.25),
            
            # Conv Block 3: 64 -> 128 channels
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),  # 8x8 -> 4x4
            nn.Dropout(0.25),
        )
        
        # Fully connected layers
        self.fc_layers = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, 512),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(512, num_classes)
        )
    
    def forward(self, x):
        x = self.conv_layers(x)
        x = self.fc_layers(x)
        return x

# Data preparation
transform_train = transforms.Compose([
    transforms.RandomCrop(32, padding=4),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
])

transform_test = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
])

# Load CIFAR-10
trainset = torchvision.datasets.CIFAR10(root='./data', train=True, 
                                        download=True, transform=transform_train)
trainloader = torch.utils.data.DataLoader(trainset, batch_size=128, 
                                          shuffle=True, num_workers=2)

testset = torchvision.datasets.CIFAR10(root='./data', train=False,
                                       download=True, transform=transform_test)
testloader = torch.utils.data.DataLoader(testset, batch_size=128,
                                         shuffle=False, num_workers=2)

# Training
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = CNN().to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

def train_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss = 0
    correct = 0
    total = 0
    
    for inputs, targets in loader:
        inputs, targets = inputs.to(device), targets.to(device)
        
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        _, predicted = outputs.max(1)
        total += targets.size(0)
        correct += predicted.eq(targets).sum().item()
    
    return total_loss / len(loader), 100. * correct / total

def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss = 0
    correct = 0
    total = 0
    
    with torch.no_grad():
        for inputs, targets in loader:
            inputs, targets = inputs.to(device), targets.to(device)
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            
            total_loss += loss.item()
            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()
    
    return total_loss / len(loader), 100. * correct / total
```

---

## 🚀 Transfer Learning

Using pretrained models dramatically improves performance with limited data.

```python
import torchvision.models as models

class TransferLearningModel(nn.Module):
    def __init__(self, num_classes, freeze_backbone=True):
        super().__init__()
        
        # Load pretrained ResNet
        self.backbone = models.resnet50(weights='IMAGENET1K_V1')
        
        # Freeze backbone weights (optional)
        if freeze_backbone:
            for param in self.backbone.parameters():
                param.requires_grad = False
        
        # Replace final classification layer
        num_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Sequential(
            nn.Linear(num_features, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, num_classes)
        )
    
    def forward(self, x):
        return self.backbone(x)

# Usage
model = TransferLearningModel(num_classes=10, freeze_backbone=True)

# Fine-tuning: Unfreeze backbone after initial training
def unfreeze_backbone(model):
    for param in model.backbone.parameters():
        param.requires_grad = True
```

---

## 📊 Famous CNN Architectures

| Architecture | Year | Key Innovation | Parameters |
|--------------|------|----------------|------------|
| **LeNet-5** | 1998 | First successful CNN | 60K |
| **AlexNet** | 2012 | ReLU, Dropout, GPU training | 60M |
| **VGG** | 2014 | Small filters (3×3), depth | 138M |
| **GoogLeNet** | 2014 | Inception modules | 6.8M |
| **ResNet** | 2015 | Skip connections, very deep | 25M (ResNet-50) |
| **DenseNet** | 2016 | Dense connections | 8M |
| **EfficientNet** | 2019 | Compound scaling | 5-66M |
| **Vision Transformer** | 2020 | Self-attention for images | 86M |

---

## ✅ Checklist

Before moving on:

- [ ] Understand convolution operation mathematically
- [ ] Know how different filters detect different features
- [ ] Implement pooling operations
- [ ] Build CNNs with PyTorch
- [ ] Use transfer learning with pretrained models
- [ ] Apply data augmentation
- [ ] Train a CNN on CIFAR-10

---

## ➡️ Next Steps

Proceed to:
- [03-rnn-sequence-models](../03-rnn-sequence-models/) - Recurrent Neural Networks for sequences
