<div align="center">

![KBN](https://img.shields.io/badge/🧠_KBN-AI%2FML_Engineer-blue?style=for-the-badge&labelColor=black)
![ML](https://img.shields.io/badge/Machine_Learning-Expert-green?style=flat-square)
![DL](https://img.shields.io/badge/Deep_Learning-PyTorch%20|%20TensorFlow-red?style=flat-square)
![GenAI](https://img.shields.io/badge/GenAI-LLMs%20|%20RAG-purple?style=flat-square)

**Kelavath Balaji Naik** · AI/ML Engineer

</div>

---

# RNNs & Sequence Models

> **Author:** Kelavath Balaji Naik

<div align="center">

![RNN](https://img.shields.io/badge/Module-RNN%20%26%20Sequences-purple)
![Level](https://img.shields.io/badge/Level-Intermediate-yellow)
![Time](https://img.shields.io/badge/Time-1.5%20weeks-blue)

**Master sequence modeling with recurrent neural networks**

</div>

---

## 📚 Learning Objectives

By the end of this module, you will:
- Understand the architecture of RNNs, LSTMs, and GRUs
- Handle vanishing/exploding gradient problems
- Build sequence-to-sequence models
- Apply RNNs to time series and NLP tasks

---

## 🧩 Visual Guide to Sequence Models

### 1. RNN Unrolled Structure

```
          RECURRENT NEURAL NETWORK - UNROLLED VIEW
    ═══════════════════════════════════════════════════════════════════
    
    
    FOLDED VIEW (Single RNN Cell):
    ──────────────────────────────
    
                    ┌─────────┐
         h_t ◄─────│         │◄───── h_{t-1}
                    │   RNN   │
         y_t ◄─────│  Cell   │◄───── x_t
                    │         │
                    └─────────┘
                         │
                         └─────── (loops back to itself)
    
    
    UNROLLED VIEW (Through Time):
    ─────────────────────────────
    
         TIME ──────────────────────────────────────────────────────────►
    
         t=1              t=2              t=3              t=4
          │                │                │                │
          │                │                │                │
          ▼                ▼                ▼                ▼
    ┌──────────┐    ┌──────────┐    ┌──────────┐    ┌──────────┐
    │          │    │          │    │          │    │          │
    │   RNN    │───►│   RNN    │───►│   RNN    │───►│   RNN    │
    │   Cell   │ h₁ │   Cell   │ h₂ │   Cell   │ h₃ │   Cell   │ h₄
    │          │    │          │    │          │    │          │
    └────▲─────┘    └────▲─────┘    └────▲─────┘    └────▲─────┘
         │               │               │               │
         │               │               │               │
        x₁              x₂              x₃              x₄
       "I"            "love"          "deep"         "learning"
    
         │               │               │               │
         ▼               ▼               ▼               ▼
        y₁              y₂              y₃              y₄
    
    
    HIDDEN STATE CARRIES INFORMATION THROUGH TIME:
    ───────────────────────────────────────────────
    
    h₀ ──────► h₁ ──────► h₂ ──────► h₃ ──────► h₄
    (zeros)   "I"       "I love"   "I love    "I love deep
                                    deep"      learning"
    
    Each hidden state summarizes ALL previous inputs!
    
    
    RNN EQUATIONS:
    ──────────────
    
    ┌──────────────────────────────────────────────────────────────────┐
    │                                                                  │
    │   h_t = tanh(W_hh · h_{t-1} + W_xh · x_t + b_h)                 │
    │                                                                  │
    │   y_t = W_hy · h_t + b_y                                        │
    │                                                                  │
    │   Where:                                                         │
    │   • h_t = hidden state at time t                                │
    │   • x_t = input at time t                                       │
    │   • y_t = output at time t                                      │
    │   • W_hh = hidden-to-hidden weights (SAME for all timesteps)   │
    │   • W_xh = input-to-hidden weights (SAME for all timesteps)    │
    │   • W_hy = hidden-to-output weights                            │
    │                                                                  │
    └──────────────────────────────────────────────────────────────────┘
    
    
    CONCRETE EXAMPLE (Sentiment Analysis):
    ──────────────────────────────────────
    
    Input: "This movie was great"
    
    ┌───────┐   ┌───────┐   ┌───────┐   ┌───────┐
    │ "This"│──►│"movie"│──►│ "was" │──►│"great"│
    │  RNN  │h₁►│  RNN  │h₂►│  RNN  │h₃►│  RNN  │─── h₄
    └───────┘   └───────┘   └───────┘   └───────┘    │
                                                      │
                                                      ▼
                                                 ┌─────────┐
                                                 │ POSITIVE│
                                                 │  0.92   │
                                                 └─────────┘
    
    Only the FINAL hidden state h₄ is used for classification!
```

### 2. LSTM Cell Architecture

```
          LSTM - LONG SHORT-TERM MEMORY
    ═══════════════════════════════════════════════════════════════════
    
    
    THE PROBLEM LSTM SOLVES:
    ─────────────────────────
    
    Standard RNN: "The cat, which was sitting on the mat, ___"
                                                          ↑
                        Information about "cat" is lost by here!
    
    LSTM: Has a "memory cell" that can store information for long periods
    
    
    LSTM CELL DIAGRAM:
    ──────────────────
    
                            c_{t-1} (Cell State - Long-term memory)
                               │
                               │
    ┌──────────────────────────┼─────────────────────────────────────┐
    │                          ▼                                     │
    │               ┌───┐    ┌───┐         ┌───┐                    │
    │         ×─────│ f │    │ i │─────×───│ + │───────────► c_t    │
    │        ╱      │   │    │   │    ╱    │   │                    │
    │       ╱       └─▲─┘    └─▲─┘   ╱     └───┘                    │
    │      ╱          │        │    ╱         │                      │
    │     ╱           │        │   ╱          │                      │
    │    ╱         ┌──┴────────┴──┐           │                      │
    │   ╱          │   σ    σ    │           │                      │
    │  ╱           │   │    │    │           │                      │
    │ ╱            │ ┌─┴─┐┌─┴─┐  │           ▼                      │
    │╱             │ │   ││   │  │        ┌─────┐                   │
    ├──────────────┤ │ W ││ W │  ├────────│tanh │                   │
    │              │ │_f ││_i │  │        └──┬──┘                   │
    │              │ └───┘└───┘  │           │                      │
    │              └──────▲──────┘           │         ┌───┐        │
    │                     │                  └────×────│ o │────► h_t
    │                     │                       ╲    │   │        │
    │              [h_{t-1}, x_t]                  ╲   └─▲─┘        │
    │                     │                        ╲    │          │
    │                     │                         ╲   │          │
    └─────────────────────┼──────────────────────────╲──┼──────────┘
                          │                           ╲ │
         h_{t-1} ─────────┴───────────────────────────────────────► x_t
    
    
    
    THE THREE GATES:
    ────────────────
    
    ┌─────────────────────────────────────────────────────────────────┐
    │                                                                 │
    │  🚪 FORGET GATE (f_t)                                          │
    │  ─────────────────────                                          │
    │  "What to FORGET from cell state"                               │
    │                                                                 │
    │  f_t = σ(W_f · [h_{t-1}, x_t] + b_f)     Output: 0 to 1        │
    │                                                                 │
    │  0 = forget completely    1 = keep completely                  │
    │                                                                 │
    │  Example: When we see a new subject, forget the old subject    │
    │           "The CAT sat. The DOG ran." → forget CAT, remember DOG│
    │                                                                 │
    ├─────────────────────────────────────────────────────────────────┤
    │                                                                 │
    │  🚪 INPUT GATE (i_t) + CANDIDATE (c̃_t)                         │
    │  ──────────────────────────────────────                         │
    │  "What NEW information to STORE"                                │
    │                                                                 │
    │  i_t = σ(W_i · [h_{t-1}, x_t] + b_i)     Which values to update│
    │  c̃_t = tanh(W_c · [h_{t-1}, x_t] + b_c)  New candidate values  │
    │                                                                 │
    │  New cell: c_t = f_t × c_{t-1} + i_t × c̃_t                     │
    │                  (forget old)   (add new)                       │
    │                                                                 │
    ├─────────────────────────────────────────────────────────────────┤
    │                                                                 │
    │  🚪 OUTPUT GATE (o_t)                                          │
    │  ─────────────────────                                          │
    │  "What to OUTPUT based on cell state"                           │
    │                                                                 │
    │  o_t = σ(W_o · [h_{t-1}, x_t] + b_o)                           │
    │  h_t = o_t × tanh(c_t)                                         │
    │                                                                 │
    │  Cell state contains all info, but we only output relevant part│
    │                                                                 │
    └─────────────────────────────────────────────────────────────────┘
    
    
    INFORMATION FLOW DIAGRAM:
    ─────────────────────────
    
         c_{t-1}                                              c_t
            │                                                  │
            │    ┌────────┐    ┌────────┐    ┌────────┐       │
            └───►│   ×    │───►│   +    │───►│  c_t   │───────┘
                 │ forget │    │ update │    │        │
                 └────▲───┘    └───▲────┘    └────────┘
                      │            │              │
                   ┌──┴──┐     ┌───┴───┐         │
                   │ f_t │     │i_t×c̃_t│         │
                   │     │     │       │         │
                   │σ(Wf)│     │σ×tanh │      ┌──┴──┐
                   └──▲──┘     └───▲───┘      │tanh │
                      │            │          └──┬──┘
                      │            │             │
                      └──────┬─────┘          ┌──┴──┐    ┌──────┐
                             │                │  ×  │───►│  h_t │
                      ┌──────┴──────┐         └──▲──┘    └──────┘
                      │ [h_{t-1},x_t]│            │
                      └─────────────┘         ┌──┴──┐
                                              │ o_t │
                                              │σ(Wo)│
                                              └─────┘
```

### 3. GRU Cell Architecture

```
          GRU - GATED RECURRENT UNIT
    ═══════════════════════════════════════════════════════════════════
    
    
    GRU VS LSTM:
    ────────────
    
    GRU simplifies LSTM by:
    • Combining forget + input gates into UPDATE gate
    • Merging cell state and hidden state
    • Result: Fewer parameters, similar performance!
    
    
    GRU CELL DIAGRAM:
    ─────────────────
    
                            h_{t-1} (Hidden State)
                               │
    ┌──────────────────────────┼─────────────────────────────────────┐
    │                          │                                     │
    │            ┌─────────────┼─────────────┐                      │
    │            │             ▼             │                      │
    │            │      ┌────────────┐       │                      │
    │            │      │            │       │                      │
    │            │   ┌──┴──┐     ┌───┴───┐   │                      │
    │            │   │ r_t │     │  z_t  │   │                      │
    │            │   │Reset│     │Update │   │                      │
    │            │   │Gate │     │ Gate  │   │                      │
    │            │   └──┬──┘     └───┬───┘   │                      │
    │            │      │           │        │                      │
    │            │      ▼           │        │                      │
    │            │   ┌──────┐       │        │                      │
    │            └──►│  ×   │       │        │                      │
    │                └──┬───┘       │        │                      │
    │                   │           │        │                      │
    │                   ▼           │        │                      │
    │             ┌──────────┐      │        │                      │
    │             │   tanh   │      │        │                      │
    │             │   h̃_t    │      │        │                      │
    │             └────┬─────┘      │        │                      │
    │                  │            │        │                      │
    │                  │            ▼        │                      │
    │                  │      ┌──────────┐   │                      │
    │                  └─────►│ (1-z)×h̃  │   │                      │
    │                         └────┬─────┘   │                      │
    │                              │         ▼                      │
    │                              │   ┌──────────┐                 │
    │                              │   │  z × h   │                 │
    │                              │   └────┬─────┘                 │
    │                              │        │                       │
    │                              ▼        ▼                       │
    │                           ┌────────────────┐                  │
    │                           │       +        │────────────► h_t │
    │                           └────────────────┘                  │
    │                                                               │
    └───────────────────────────────────────────────────────────────┘
                               │
                               │
                              x_t
    
    
    GRU EQUATIONS:
    ──────────────
    
    ┌──────────────────────────────────────────────────────────────────┐
    │                                                                  │
    │  🔄 RESET GATE: r_t = σ(W_r · [h_{t-1}, x_t] + b_r)             │
    │     "How much of previous hidden state to forget"               │
    │                                                                  │
    │  🔄 UPDATE GATE: z_t = σ(W_z · [h_{t-1}, x_t] + b_z)            │
    │     "How much to update hidden state with new content"          │
    │                                                                  │
    │  📝 CANDIDATE: h̃_t = tanh(W · [r_t × h_{t-1}, x_t] + b)        │
    │     "New candidate hidden state"                                │
    │                                                                  │
    │  🎯 OUTPUT: h_t = (1 - z_t) × h̃_t + z_t × h_{t-1}              │
    │     "Mix old and new hidden states"                             │
    │                                                                  │
    └──────────────────────────────────────────────────────────────────┘
    
    
    LSTM VS GRU COMPARISON:
    ───────────────────────
    
    ┌─────────────────────┬─────────────────────────────────────────────┐
    │       LSTM          │                    GRU                       │
    ├─────────────────────┼─────────────────────────────────────────────┤
    │ 3 gates:            │ 2 gates:                                    │
    │ • Forget (f)        │ • Reset (r)                                 │
    │ • Input (i)         │ • Update (z)                                │
    │ • Output (o)        │                                             │
    ├─────────────────────┼─────────────────────────────────────────────┤
    │ 2 states:           │ 1 state:                                    │
    │ • Cell (c)          │ • Hidden (h)                                │
    │ • Hidden (h)        │                                             │
    ├─────────────────────┼─────────────────────────────────────────────┤
    │ More parameters     │ Fewer parameters (~25% less)                │
    │ (4 weight matrices) │ (3 weight matrices)                         │
    ├─────────────────────┼─────────────────────────────────────────────┤
    │ Better for very     │ Often similar performance                   │
    │ long sequences      │ Faster training                             │
    └─────────────────────┴─────────────────────────────────────────────┘
```

### 4. Bidirectional RNN

```
          BIDIRECTIONAL RNN - LOOKING BOTH WAYS
    ═══════════════════════════════════════════════════════════════════
    
    
    THE IDEA:
    ─────────
    
    "I love ____ very much"
    
    Standard RNN: Only sees "I love" to predict the blank
    Bidirectional: Sees BOTH "I love" AND "very much" to predict!
    
    
    ARCHITECTURE:
    ─────────────
    
    FORWARD RNN (Left to Right):
    ────────────────────────────
         h₁→         h₂→         h₃→         h₄→
    x₁ ──►┌───┐───►┌───┐───►┌───┐───►┌───┐──►
          │ f │    │ f │    │ f │    │ f │
          └───┘    └───┘    └───┘    └───┘
    
    BACKWARD RNN (Right to Left):
    ─────────────────────────────
         ←h₁         ←h₂         ←h₃         ←h₄
      ◄──┌───┐◄───┌───┐◄───┌───┐◄───┌───┐◄── x₄
         │ b │    │ b │    │ b │    │ b │
         └───┘    └───┘    └───┘    └───┘
    
    
    COMBINED VIEW:
    ──────────────
    
                       x₁            x₂            x₃            x₄
                       │             │             │             │
                       ▼             ▼             ▼             ▼
                  ┌─────────┐   ┌─────────┐   ┌─────────┐   ┌─────────┐
        ─────────►│  h₁→    │──►│  h₂→    │──►│  h₃→    │──►│  h₄→    │─────────►
                  │ Forward │   │ Forward │   │ Forward │   │ Forward │
                  │  RNN    │   │  RNN    │   │  RNN    │   │  RNN    │
                  └────┬────┘   └────┬────┘   └────┬────┘   └────┬────┘
                       │             │             │             │
                       │    concat   │    concat   │    concat   │    concat
                       │             │             │             │
                  ┌────┴────┐   ┌────┴────┐   ┌────┴────┐   ┌────┴────┐
        ◄─────────│  ←h₁    │◄──│  ←h₂    │◄──│  ←h₃    │◄──│  ←h₄    │◄─────────
                  │Backward │   │Backward │   │Backward │   │Backward │
                  │  RNN    │   │  RNN    │   │  RNN    │   │  RNN    │
                  └────┬────┘   └────┬────┘   └────┬────┘   └────┬────┘
                       │             │             │             │
                       ▼             ▼             ▼             ▼
                  ┌─────────┐   ┌─────────┐   ┌─────────┐   ┌─────────┐
                  │[h₁→;←h₁]│   │[h₂→;←h₂]│   │[h₃→;←h₃]│   │[h₄→;←h₄]│
                  │ (2×dim) │   │ (2×dim) │   │ (2×dim) │   │ (2×dim) │
                  └─────────┘   └─────────┘   └─────────┘   └─────────┘
                       │             │             │             │
                       ▼             ▼             ▼             ▼
                      y₁            y₂            y₃            y₄
    
    
    OUTPUT DIMENSION:
    ─────────────────
    
    Forward hidden:  h→ ∈ ℝ^{hidden_dim}
    Backward hidden: ←h ∈ ℝ^{hidden_dim}
    
    Combined output: [h→; ←h] ∈ ℝ^{2 × hidden_dim}
    
    
    USE CASES:
    ──────────
    
    ┌──────────────────────────────────────────────────────────────────┐
    │  ✓ Named Entity Recognition (NER)                               │
    │    "John works at [ORGANIZATION] in [LOCATION]"                 │
    │                                                                  │
    │  ✓ Part-of-Speech Tagging                                       │
    │    "The/DET cat/NOUN sat/VERB"                                  │
    │                                                                  │
    │  ✓ Machine Translation (encoder)                                │
    │    Full sentence context helps encode meaning                   │
    │                                                                  │
    │  ✗ NOT for: Real-time prediction, autoregressive generation    │
    │    (Can't look at future when generating!)                      │
    └──────────────────────────────────────────────────────────────────┘
```

### 5. Sequence-to-Sequence Architecture

```
          SEQUENCE-TO-SEQUENCE (Seq2Seq)
    ═══════════════════════════════════════════════════════════════════
    
    
    THE PROBLEM:
    ────────────
    
    Input sequence length ≠ Output sequence length
    
    Examples:
    • Translation: "I love you" (3 words) → "Je t'aime" (2 words)
    • Summarization: Long article → Short summary
    • Question Answering: Question → Answer
    
    
    ENCODER-DECODER ARCHITECTURE:
    ─────────────────────────────
    
           ENCODER                           DECODER
    (Process input sequence)          (Generate output sequence)
    
    ┌─────────────────────────┐      ┌─────────────────────────────────┐
    │                         │      │                                 │
    │ "I"   "love"  "you" <EOS>│     │ <SOS> "Je"  "t'"  "aime" <EOS>  │
    │  │      │       │     │ │      │   │    │     │      │           │
    │  ▼      ▼       ▼     ▼ │      │   ▼    ▼     ▼      ▼           │
    │┌───┐  ┌───┐  ┌───┐ ┌───┐│      │ ┌───┐┌───┐┌───┐ ┌───┐          │
    ││RNN│─►│RNN│─►│RNN│─►│RNN│├─────►│ │RNN││RNN││RNN│─►│RNN│          │
    │└───┘  └───┘  └───┘ └───┘│      │ └─┬─┘└─┬─┘└─┬─┘ └─┬─┘          │
    │                     │   │      │   │    │    │     │             │
    │                     │   │      │   ▼    ▼    ▼     ▼             │
    │                     │   │      │ "Je"  "t'" "aime" <EOS>         │
    │                     │   │      │                                 │
    └─────────────────────┼───┘      └─────────────────────────────────┘
                          │
                   CONTEXT VECTOR
                   (Final hidden state
                    summarizes input)
    
    
    DETAILED FLOW:
    ──────────────
    
                          ENCODER                                 DECODER
    ┌─────────────────────────────────────────┐    ┌─────────────────────────────────────────┐
    │                                         │    │                                         │
    │    x₁        x₂        x₃       <EOS>   │    │   <SOS>      y₁        y₂        y₃    │
    │    │         │         │         │      │    │     │         │         │         │     │
    │    ▼         ▼         ▼         ▼      │    │     ▼         ▼         ▼         ▼     │
    │  ┌───┐     ┌───┐     ┌───┐     ┌───┐    │    │   ┌───┐     ┌───┐     ┌───┐     ┌───┐  │
    │  │   │ h₁  │   │ h₂  │   │ h₃  │   │ h₄ │    │   │   │ s₁  │   │ s₂  │   │ s₃  │   │  │
    │  │ E │────►│ E │────►│ E │────►│ E │────┼────┼──►│ D │────►│ D │────►│ D │────►│ D │  │
    │  │   │     │   │     │   │     │   │    │    │   │   │     │   │     │   │     │   │  │
    │  └───┘     └───┘     └───┘     └───┘    │    │   └─┬─┘     └─┬─┘     └─┬─┘     └─┬─┘  │
    │                                  │      │    │     │         │         │         │     │
    │                                  │      │    │     ▼         ▼         ▼         ▼     │
    │                                  ▼      │    │   ┌───┐     ┌───┐     ┌───┐     ┌───┐  │
    │                            ┌─────────┐  │    │   │ P │     │ P │     │ P │     │ P │  │
    │                            │ Context │  │    │   │ r │     │ r │     │ r │     │ r │  │
    │                            │ Vector  │  │    │   │ o │     │ o │     │ o │     │ o │  │
    │                            │   c     │──┼────┼──►│ j │     │ j │     │ j │     │ j │  │
    │                            └─────────┘  │    │   └───┘     └───┘     └───┘     └───┘  │
    │                                         │    │     │         │         │         │     │
    │                                         │    │     ▼         ▼         ▼         ▼     │
    │                                         │    │    y₁        y₂        y₃       <EOS>  │
    └─────────────────────────────────────────┘    └─────────────────────────────────────────┘
    
    
    TEACHER FORCING (During Training):
    ───────────────────────────────────
    
    During training, feed GROUND TRUTH as next input (not model's prediction)
    
    Training:
    ┌───────────────────────────────────────────────────────┐
    │                                                       │
    │  Input:    <SOS>   "Je"    "t'"    "aime"            │
    │              │       │       │        │               │
    │              ▼       ▼       ▼        ▼               │
    │            ┌───┐   ┌───┐   ┌───┐    ┌───┐            │
    │            │RNN│──►│RNN│──►│RNN│───►│RNN│            │
    │            └─┬─┘   └─┬─┘   └─┬─┘    └─┬─┘            │
    │              │       │       │        │               │
    │              ▼       ▼       ▼        ▼               │
    │  Target:   "Je"    "t'"   "aime"   <EOS>             │
    │                                                       │
    │  (Always use ground truth as input, even if          │
    │   model prediction was wrong)                        │
    │                                                       │
    └───────────────────────────────────────────────────────┘
    
    
    INFERENCE (Generation):
    ───────────────────────
    
    Use model's OWN predictions as next input
    
    ┌───────────────────────────────────────────────────────┐
    │                                                       │
    │  Step 1:  <SOS> ──► RNN ──► "Je" ✓                   │
    │                                                       │
    │  Step 2:  "Je" ──► RNN ──► "t'" ✓                    │
    │                                                       │
    │  Step 3:  "t'" ──► RNN ──► "aime" ✓                  │
    │                                                       │
    │  Step 4:  "aime" ──► RNN ──► <EOS> STOP!             │
    │                                                       │
    └───────────────────────────────────────────────────────┘
```

### 6. Attention Mechanism (Pre-Transformer)

```
          ATTENTION MECHANISM - FOCUSING ON WHAT MATTERS
    ═══════════════════════════════════════════════════════════════════
    
    
    THE PROBLEM WITH BASIC Seq2Seq:
    ────────────────────────────────
    
    "The cat sat on the mat because it was tired"
                                      ↑
                         What does "it" refer to?
    
    Basic Seq2Seq: Compresses ENTIRE sentence into one fixed context vector
                   Information bottleneck! Long sentences lose information.
    
    
    THE SOLUTION: ATTENTION
    ───────────────────────
    
    Instead of one context vector, look at ALL encoder states
    and learn which ones are relevant for each decoder step!
    
    
    ATTENTION MECHANISM:
    ────────────────────
    
              ENCODER                          DECODER
    
         h₁    h₂    h₃    h₄               Generating y₂
          │     │     │     │                     │
          │     │     │     │                     │
          ▼     ▼     ▼     ▼                     ▼
        ┌───┐ ┌───┐ ┌───┐ ┌───┐               ┌─────┐
        │ E │ │ E │ │ E │ │ E │               │  D  │ s₂
        │   │ │   │ │   │ │   │               │     │
        └───┘ └───┘ └───┘ └───┘               └─────┘
          │     │     │     │                     │
          │     │     │     │    ┌───────────────┤
          │     │     │     │    │ Query         │
          │     │     │     │    │               │
          ▼     ▼     ▼     ▼    ▼               │
        ┌─────────────────────────────┐         │
        │  ATTENTION SCORES           │         │
        │  a₁=0.1  a₂=0.7  a₃=0.1  a₄=0.1 │         │
        │                             │         │
        │  (How much to attend to     │         │
        │   each encoder position)    │         │
        └───────────┬─────────────────┘         │
                    │                           │
                    ▼                           │
        ┌─────────────────────────────┐         │
        │  CONTEXT VECTOR             │         │
        │  c₂ = Σ aᵢ × hᵢ             │─────────┘
        │     = 0.1×h₁ + 0.7×h₂       │
        │     + 0.1×h₃ + 0.1×h₄       │
        └─────────────────────────────┘
    
    
    COMPUTING ATTENTION SCORES:
    ───────────────────────────
    
    ┌──────────────────────────────────────────────────────────────────┐
    │                                                                  │
    │  Step 1: Compute alignment scores                               │
    │                                                                  │
    │    eᵢⱼ = score(sⱼ, hᵢ)                                          │
    │                                                                  │
    │    Different scoring functions:                                  │
    │    • Dot product:    eᵢⱼ = sⱼᵀ × hᵢ                             │
    │    • General:        eᵢⱼ = sⱼᵀ × W × hᵢ                         │
    │    • Concat (Bahdanau): eᵢⱼ = vᵀ × tanh(W[sⱼ; hᵢ])              │
    │                                                                  │
    │  Step 2: Normalize with softmax                                 │
    │                                                                  │
    │    αᵢⱼ = exp(eᵢⱼ) / Σₖ exp(eₖⱼ)                                │
    │                                                                  │
    │  Step 3: Weighted sum                                           │
    │                                                                  │
    │    cⱼ = Σᵢ αᵢⱼ × hᵢ                                             │
    │                                                                  │
    └──────────────────────────────────────────────────────────────────┘
    
    
    ATTENTION VISUALIZATION:
    ─────────────────────────
    
    Source: "The agreement on the European Economic Area was signed in August"
    Target: "L'accord sur la zone économique européenne a été signé en août"
    
                       ATTENTION WEIGHTS (Higher = Darker)
    
                     The agree- on  the  Euro- Eco-  Area  was signed in  Aug-
                     ment            pean nomic             ust
                      │     │    │    │    │    │    │    │    │    │    │
          L'accord ───█─────█────░────░────░────░────░────░────░────░────░
          sur      ───░─────░────█────░────░────░────░────░────░────░────░
          la       ───░─────░────░────█────░────░────░────░────░────░────░
          zone     ───░─────░────░────░────░────░────█────░────░────░────░
          économique─░─────░────░────░────░────█────░────░────░────░────░
          européenne─░─────░────░────░────█────░────░────░────░────░────░
          a        ───░─────░────░────░────░────░────░────░────░────░────░
          été      ───░─────░────░────░────░────░────░────█────░────░────░
          signé    ───░─────░────░────░────░────░────░────░────█────░────░
          en       ───░─────░────░────░────░────░────░────░────░────█────░
          août     ───░─────░────░────░────░────░────░────░────░────░────█
    
    Each row shows which source words the decoder focuses on for each target word!
    
    
    ATTENTION: THE BRIDGE TO TRANSFORMERS
    ─────────────────────────────────────
    
    ┌──────────────────────────────────────────────────────────────────┐
    │                                                                  │
    │  RNN + Attention (2015)                                         │
    │       │                                                          │
    │       │  "Attention is computationally expensive with RNNs"     │
    │       │  "What if we use ONLY attention, no RNN?"               │
    │       │                                                          │
    │       ▼                                                          │
    │  Transformer (2017)                                             │
    │       │                                                          │
    │       │  Self-Attention: Each position attends to ALL others    │
    │       │  Parallel processing: No sequential dependency!         │
    │       │                                                          │
    │       ▼                                                          │
    │  BERT, GPT, T5, LLaMA... (Modern NLP)                          │
    │                                                                  │
    └──────────────────────────────────────────────────────────────────┘
```

---

## 📖 Topics Covered

### 1. Vanilla RNN

```
        ┌─────────────────────────────────────────────────┐
        │              Hidden State Flow                  │
        └─────────────────────────────────────────────────┘
                ↓           ↓           ↓           ↓
              h₀ → h₁ → h₂ → h₃ → h₄
                ↑           ↑           ↑           ↑
              x₁          x₂          x₃          x₄
            (Input     (Input     (Input     (Input
             Step 1)    Step 2)    Step 3)    Step 4)
```

```python
import torch
import torch.nn as nn

class SimpleRNN(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super().__init__()
        self.hidden_size = hidden_size
        
        # RNN layer
        self.rnn = nn.RNN(input_size, hidden_size, batch_first=True)
        
        # Output layer
        self.fc = nn.Linear(hidden_size, output_size)
    
    def forward(self, x):
        # x shape: (batch, seq_len, input_size)
        
        # RNN forward pass
        out, hidden = self.rnn(x)
        # out shape: (batch, seq_len, hidden_size)
        # hidden shape: (1, batch, hidden_size)
        
        # Take the last time step
        out = self.fc(out[:, -1, :])
        return out

# Example usage
model = SimpleRNN(input_size=10, hidden_size=64, output_size=2)
x = torch.randn(32, 20, 10)  # batch=32, seq_len=20, features=10
output = model(x)
print(f"Output shape: {output.shape}")  # (32, 2)
```

### 2. LSTM (Long Short-Term Memory)

```
                    ┌──────────────────────────────────────┐
                    │            LSTM Cell                 │
                    │  ┌──────┐  ┌──────┐  ┌──────┐       │
        c_{t-1} ────┼─▶│Forget│──│ Input│──│Output│──────▶ c_t
                    │  │ Gate │  │ Gate │  │ Gate │       │
        h_{t-1} ────┼─▶│  f_t │  │  i_t │  │  o_t │──────▶ h_t
                    │  └──────┘  └──────┘  └──────┘       │
        x_t ────────┼──────────────────────────────       │
                    └──────────────────────────────────────┘

Key equations:
- Forget gate: f_t = σ(W_f · [h_{t-1}, x_t] + b_f)
- Input gate:  i_t = σ(W_i · [h_{t-1}, x_t] + b_i)
- Cell state:  c_t = f_t * c_{t-1} + i_t * tanh(W_c · [h_{t-1}, x_t])
- Output gate: o_t = σ(W_o · [h_{t-1}, x_t] + b_o)
- Hidden:      h_t = o_t * tanh(c_t)
```

```python
class LSTMClassifier(nn.Module):
    def __init__(self, vocab_size, embed_dim, hidden_dim, output_dim, 
                 n_layers=2, dropout=0.5):
        super().__init__()
        
        # Embedding layer
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        
        # LSTM layers
        self.lstm = nn.LSTM(
            embed_dim,
            hidden_dim,
            num_layers=n_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if n_layers > 1 else 0
        )
        
        # Output layer (bidirectional doubles hidden_dim)
        self.fc = nn.Linear(hidden_dim * 2, output_dim)
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x):
        # x shape: (batch, seq_len)
        embedded = self.dropout(self.embedding(x))
        # embedded shape: (batch, seq_len, embed_dim)
        
        output, (hidden, cell) = self.lstm(embedded)
        # Concatenate final forward and backward hidden states
        hidden = torch.cat((hidden[-2], hidden[-1]), dim=1)
        hidden = self.dropout(hidden)
        
        return self.fc(hidden)

# Example: Sentiment classification
model = LSTMClassifier(
    vocab_size=10000,
    embed_dim=128,
    hidden_dim=256,
    output_dim=2  # positive/negative
)
```

### 3. GRU (Gated Recurrent Unit)

```python
class GRUModel(nn.Module):
    """
    GRU: Simpler than LSTM, often performs similarly
    - Combines forget and input gates into "update gate"
    - Merges cell state and hidden state
    """
    def __init__(self, input_size, hidden_size, output_size, n_layers=1):
        super().__init__()
        
        self.gru = nn.GRU(
            input_size,
            hidden_size,
            num_layers=n_layers,
            batch_first=True
        )
        self.fc = nn.Linear(hidden_size, output_size)
    
    def forward(self, x):
        out, hidden = self.gru(x)
        out = self.fc(out[:, -1, :])
        return out
```

### 4. Sequence-to-Sequence Model

```python
class Encoder(nn.Module):
    def __init__(self, input_dim, embed_dim, hidden_dim, n_layers, dropout):
        super().__init__()
        self.embedding = nn.Embedding(input_dim, embed_dim)
        self.lstm = nn.LSTM(embed_dim, hidden_dim, n_layers, 
                           batch_first=True, dropout=dropout)
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, src):
        embedded = self.dropout(self.embedding(src))
        outputs, (hidden, cell) = self.lstm(embedded)
        return hidden, cell

class Decoder(nn.Module):
    def __init__(self, output_dim, embed_dim, hidden_dim, n_layers, dropout):
        super().__init__()
        self.embedding = nn.Embedding(output_dim, embed_dim)
        self.lstm = nn.LSTM(embed_dim, hidden_dim, n_layers,
                           batch_first=True, dropout=dropout)
        self.fc = nn.Linear(hidden_dim, output_dim)
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, input, hidden, cell):
        input = input.unsqueeze(1)
        embedded = self.dropout(self.embedding(input))
        output, (hidden, cell) = self.lstm(embedded, (hidden, cell))
        prediction = self.fc(output.squeeze(1))
        return prediction, hidden, cell

class Seq2Seq(nn.Module):
    def __init__(self, encoder, decoder, device):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.device = device
    
    def forward(self, src, trg, teacher_forcing_ratio=0.5):
        batch_size = src.shape[0]
        trg_len = trg.shape[1]
        trg_vocab_size = self.decoder.fc.out_features
        
        outputs = torch.zeros(batch_size, trg_len, trg_vocab_size).to(self.device)
        hidden, cell = self.encoder(src)
        
        input = trg[:, 0]  # Start token
        
        for t in range(1, trg_len):
            output, hidden, cell = self.decoder(input, hidden, cell)
            outputs[:, t] = output
            
            # Teacher forcing
            teacher_force = torch.rand(1).item() < teacher_forcing_ratio
            input = trg[:, t] if teacher_force else output.argmax(1)
        
        return outputs
```

### 5. Time Series Forecasting

```python
import pandas as pd
import numpy as np

# Prepare time series data
def create_sequences(data, seq_length):
    """Convert time series to sequences for RNN."""
    X, y = [], []
    for i in range(len(data) - seq_length):
        X.append(data[i:i+seq_length])
        y.append(data[i+seq_length])
    return np.array(X), np.array(y)

class TimeSeriesLSTM(nn.Module):
    def __init__(self, input_size=1, hidden_size=50, num_layers=2):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, 1)
    
    def forward(self, x):
        out, _ = self.lstm(x)
        out = self.fc(out[:, -1, :])
        return out

# Training loop
def train_time_series(model, train_loader, epochs=100):
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    
    for epoch in range(epochs):
        for X_batch, y_batch in train_loader:
            optimizer.zero_grad()
            y_pred = model(X_batch)
            loss = criterion(y_pred, y_batch)
            loss.backward()
            optimizer.step()
        
        if (epoch + 1) % 10 == 0:
            print(f'Epoch [{epoch+1}/{epochs}], Loss: {loss.item():.4f}')
```

---

## 📊 RNN Variants Comparison

| Model | Complexity | Long Dependencies | Training Speed |
|-------|------------|-------------------|----------------|
| RNN | Low | Poor | Fast |
| LSTM | High | Good | Slow |
| GRU | Medium | Good | Medium |

---

## 🛠️ Hands-On Exercises

### Exercise 1: Sentiment Analysis
Build an LSTM-based sentiment classifier for movie reviews.

### Exercise 2: Stock Price Prediction
Predict stock prices using historical data with LSTM.

### Exercise 3: Text Generation
Generate text character-by-character using a language model.

---

## 📓 Notebooks

- `01-vanilla-rnn.ipynb` - Basic RNN implementation
- `02-lstm-deep-dive.ipynb` - LSTM architecture and training
- `03-gru-comparison.ipynb` - GRU vs LSTM
- `04-seq2seq.ipynb` - Sequence-to-sequence models
- `05-time-series.ipynb` - Time series forecasting

---

## 📚 Resources

- [Understanding LSTM Networks (Chris Olah)](https://colah.github.io/posts/2015-08-Understanding-LSTMs/)
- [The Unreasonable Effectiveness of RNNs (Karpathy)](http://karpathy.github.io/2015/05/21/rnn-effectiveness/)

---

**Next Module:** [Deep Learning Frameworks →](../04-deep-learning-frameworks/)
