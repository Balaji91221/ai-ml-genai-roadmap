"use client";

import Link from "next/link";
import { motion } from "framer-motion";
import {
    ArrowRight,
    BookOpen,
    Code2,
    Download,
    ExternalLink,
    FileCode,
    Filter,
    FolderOpen,
    Play,
    Search,
    Sparkles,
} from "lucide-react";
import { useState } from "react";

const notebooks = [
    // ==================== FOUNDATIONS ====================
    // Python Essentials
    {
        id: "python-basics",
        title: "Python Basics",
        module: "Foundations",
        moduleId: "foundations",
        submodule: "Python Essentials",
        path: "01-foundations/01-python-essentials/notebooks/01_python_basics.ipynb",
        description: "Introduction to Python programming fundamentals including data types, functions, and OOP",
        topics: ["Variables", "Functions", "Classes", "File I/O"],
        level: "Beginner",
        duration: "2-3 hours",
    },
    // Linear Algebra
    {
        id: "scalars-vectors-matrices",
        title: "Scalars, Vectors, Matrices & Tensors",
        module: "Foundations",
        moduleId: "foundations",
        submodule: "Linear Algebra",
        path: "01-foundations/02-mathematics-for-ai/notebooks/01-linear-algebra/01_scalars_vectors_matrices_tensors.ipynb",
        description: "Understanding the fundamental building blocks of linear algebra for ML",
        topics: ["Scalars", "Vectors", "Matrices", "Tensors"],
        level: "Beginner",
        duration: "2-3 hours",
    },
    {
        id: "matrix-operations",
        title: "Matrix Operations",
        module: "Foundations",
        moduleId: "foundations",
        submodule: "Linear Algebra",
        path: "01-foundations/02-mathematics-for-ai/notebooks/01-linear-algebra/02_matrix_operations.ipynb",
        description: "Matrix multiplication, transpose, inverse and other essential operations",
        topics: ["Multiplication", "Transpose", "Inverse", "Determinant"],
        level: "Beginner",
        duration: "2-3 hours",
    },
    {
        id: "eigenvalues-eigenvectors",
        title: "Eigenvalues & Eigenvectors",
        module: "Foundations",
        moduleId: "foundations",
        submodule: "Linear Algebra",
        path: "01-foundations/02-mathematics-for-ai/notebooks/01-linear-algebra/03_eigenvalues_eigenvectors.ipynb",
        description: "Understanding eigendecomposition and its applications in ML",
        topics: ["Eigenvalues", "Eigenvectors", "Diagonalization", "PCA Foundation"],
        level: "Intermediate",
        duration: "3-4 hours",
    },
    {
        id: "svd",
        title: "Singular Value Decomposition (SVD)",
        module: "Foundations",
        moduleId: "foundations",
        submodule: "Linear Algebra",
        path: "01-foundations/02-mathematics-for-ai/notebooks/01-linear-algebra/04_svd.ipynb",
        description: "SVD and its applications in dimensionality reduction and recommendations",
        topics: ["SVD", "Matrix Factorization", "Low-Rank Approximation"],
        level: "Intermediate",
        duration: "3-4 hours",
    },
    {
        id: "vector-spaces",
        title: "Vector Spaces & Linear Independence",
        module: "Foundations",
        moduleId: "foundations",
        submodule: "Linear Algebra",
        path: "01-foundations/02-mathematics-for-ai/notebooks/01-linear-algebra/05_vector_spaces_linear_independence.ipynb",
        description: "Understanding vector spaces, basis, and linear independence",
        topics: ["Vector Spaces", "Basis", "Span", "Linear Independence"],
        level: "Intermediate",
        duration: "2-3 hours",
    },
    // Probability & Statistics
    {
        id: "probability-basics",
        title: "Probability Basics & Conditional Probability",
        module: "Foundations",
        moduleId: "foundations",
        submodule: "Probability & Statistics",
        path: "01-foundations/02-mathematics-for-ai/notebooks/02-probability-statistics/01_probability_basics_conditional.ipynb",
        description: "Fundamentals of probability theory and conditional probability",
        topics: ["Probability", "Conditional Probability", "Independence"],
        level: "Beginner",
        duration: "2-3 hours",
    },
    {
        id: "bayes-theorem",
        title: "Bayes' Theorem",
        module: "Foundations",
        moduleId: "foundations",
        submodule: "Probability & Statistics",
        path: "01-foundations/02-mathematics-for-ai/notebooks/02-probability-statistics/02_bayes_theorem.ipynb",
        description: "Understanding Bayes' theorem and its applications in ML",
        topics: ["Bayes Theorem", "Prior", "Posterior", "Likelihood"],
        level: "Beginner",
        duration: "2-3 hours",
    },
    {
        id: "random-variables",
        title: "Random Variables",
        module: "Foundations",
        moduleId: "foundations",
        submodule: "Probability & Statistics",
        path: "01-foundations/02-mathematics-for-ai/notebooks/02-probability-statistics/03_random_variables.ipynb",
        description: "Discrete and continuous random variables",
        topics: ["Random Variables", "PMF", "PDF", "CDF"],
        level: "Beginner",
        duration: "2-3 hours",
    },
    {
        id: "probability-distributions",
        title: "Probability Distributions",
        module: "Foundations",
        moduleId: "foundations",
        submodule: "Probability & Statistics",
        path: "01-foundations/02-mathematics-for-ai/notebooks/02-probability-statistics/04_probability_distributions.ipynb",
        description: "Common probability distributions used in ML",
        topics: ["Normal", "Bernoulli", "Binomial", "Poisson"],
        level: "Beginner",
        duration: "3-4 hours",
    },
    {
        id: "expectation-variance",
        title: "Expectation & Variance",
        module: "Foundations",
        moduleId: "foundations",
        submodule: "Probability & Statistics",
        path: "01-foundations/02-mathematics-for-ai/notebooks/02-probability-statistics/05_expectation_variance.ipynb",
        description: "Computing and understanding expected values and variance",
        topics: ["Expectation", "Variance", "Standard Deviation", "Moments"],
        level: "Beginner",
        duration: "2-3 hours",
    },
    {
        id: "covariance-correlation",
        title: "Covariance & Correlation",
        module: "Foundations",
        moduleId: "foundations",
        submodule: "Probability & Statistics",
        path: "01-foundations/02-mathematics-for-ai/notebooks/02-probability-statistics/06_covariance_correlation.ipynb",
        description: "Understanding relationships between variables",
        topics: ["Covariance", "Correlation", "Covariance Matrix"],
        level: "Intermediate",
        duration: "2-3 hours",
    },
    {
        id: "central-limit-theorem",
        title: "Central Limit Theorem",
        module: "Foundations",
        moduleId: "foundations",
        submodule: "Probability & Statistics",
        path: "01-foundations/02-mathematics-for-ai/notebooks/02-probability-statistics/07_central_limit_theorem.ipynb",
        description: "Understanding CLT and its importance in statistics",
        topics: ["CLT", "Sample Mean", "Normal Approximation"],
        level: "Intermediate",
        duration: "2-3 hours",
    },
    {
        id: "mle",
        title: "Maximum Likelihood Estimation",
        module: "Foundations",
        moduleId: "foundations",
        submodule: "Probability & Statistics",
        path: "01-foundations/02-mathematics-for-ai/notebooks/02-probability-statistics/08_maximum_likelihood_estimation.ipynb",
        description: "MLE for parameter estimation in ML models",
        topics: ["MLE", "Likelihood", "Log-Likelihood", "Parameter Estimation"],
        level: "Intermediate",
        duration: "3-4 hours",
    },
    {
        id: "bayesian-inference",
        title: "Bayesian Inference",
        module: "Foundations",
        moduleId: "foundations",
        submodule: "Probability & Statistics",
        path: "01-foundations/02-mathematics-for-ai/notebooks/02-probability-statistics/09_bayesian_inference.ipynb",
        description: "Bayesian approach to statistical inference",
        topics: ["Bayesian Inference", "Prior", "Posterior", "MAP"],
        level: "Advanced",
        duration: "3-4 hours",
    },
    {
        id: "hypothesis-testing",
        title: "Hypothesis Testing",
        module: "Foundations",
        moduleId: "foundations",
        submodule: "Probability & Statistics",
        path: "01-foundations/02-mathematics-for-ai/notebooks/02-probability-statistics/10_hypothesis_testing.ipynb",
        description: "Statistical hypothesis testing for ML experiments",
        topics: ["t-test", "p-value", "Significance", "A/B Testing"],
        level: "Intermediate",
        duration: "2-3 hours",
    },
    {
        id: "confidence-intervals",
        title: "Confidence Intervals",
        module: "Foundations",
        moduleId: "foundations",
        submodule: "Probability & Statistics",
        path: "01-foundations/02-mathematics-for-ai/notebooks/02-probability-statistics/11_confidence_intervals.ipynb",
        description: "Constructing and interpreting confidence intervals",
        topics: ["Confidence Intervals", "Margin of Error", "Bootstrap"],
        level: "Intermediate",
        duration: "2-3 hours",
    },
    {
        id: "information-theory",
        title: "Information Theory",
        module: "Foundations",
        moduleId: "foundations",
        submodule: "Probability & Statistics",
        path: "01-foundations/02-mathematics-for-ai/notebooks/02-probability-statistics/12_information_theory.ipynb",
        description: "Entropy, KL divergence, and mutual information for ML",
        topics: ["Entropy", "KL Divergence", "Mutual Information", "Cross-Entropy"],
        level: "Advanced",
        duration: "3-4 hours",
    },
    {
        id: "sampling-methods",
        title: "Sampling Methods",
        module: "Foundations",
        moduleId: "foundations",
        submodule: "Probability & Statistics",
        path: "01-foundations/02-mathematics-for-ai/notebooks/02-probability-statistics/13_sampling_methods.ipynb",
        description: "Monte Carlo, MCMC, and other sampling techniques",
        topics: ["Monte Carlo", "MCMC", "Rejection Sampling", "Importance Sampling"],
        level: "Advanced",
        duration: "3-4 hours",
    },
    {
        id: "markov-chains",
        title: "Markov Chains",
        module: "Foundations",
        moduleId: "foundations",
        submodule: "Probability & Statistics",
        path: "01-foundations/02-mathematics-for-ai/notebooks/02-probability-statistics/14_markov_chains.ipynb",
        description: "Markov chains and their applications in ML",
        topics: ["Markov Chains", "Transition Matrix", "Stationary Distribution"],
        level: "Advanced",
        duration: "3-4 hours",
    },
    {
        id: "gmm",
        title: "Gaussian Mixture Models",
        module: "Foundations",
        moduleId: "foundations",
        submodule: "Probability & Statistics",
        path: "01-foundations/02-mathematics-for-ai/notebooks/02-probability-statistics/15_gaussian_mixture_models.ipynb",
        description: "GMM for clustering and density estimation",
        topics: ["GMM", "EM Algorithm", "Clustering", "Density Estimation"],
        level: "Advanced",
        duration: "3-4 hours",
    },
    // Calculus
    {
        id: "derivatives-gradients",
        title: "Derivatives & Gradients",
        module: "Foundations",
        moduleId: "foundations",
        submodule: "Calculus",
        path: "01-foundations/02-mathematics-for-ai/notebooks/03-calculus/01_derivatives_and_gradients.ipynb",
        description: "Derivatives, partial derivatives, and gradients for optimization",
        topics: ["Derivatives", "Partial Derivatives", "Gradients", "Directional Derivative"],
        level: "Beginner",
        duration: "2-3 hours",
    },
    {
        id: "chain-rule",
        title: "Chain Rule",
        module: "Foundations",
        moduleId: "foundations",
        submodule: "Calculus",
        path: "01-foundations/02-mathematics-for-ai/notebooks/03-calculus/02_chain_rule.ipynb",
        description: "Chain rule and its role in backpropagation",
        topics: ["Chain Rule", "Backpropagation", "Computational Graphs"],
        level: "Intermediate",
        duration: "2-3 hours",
    },
    {
        id: "jacobian-hessian",
        title: "Jacobian & Hessian",
        module: "Foundations",
        moduleId: "foundations",
        submodule: "Calculus",
        path: "01-foundations/02-mathematics-for-ai/notebooks/03-calculus/03_jacobian_hessian.ipynb",
        description: "Second-order derivatives and their applications",
        topics: ["Jacobian", "Hessian", "Second-Order Optimization"],
        level: "Advanced",
        duration: "3-4 hours",
    },
    // Optimization
    {
        id: "gradient-descent",
        title: "Gradient Descent",
        module: "Foundations",
        moduleId: "foundations",
        submodule: "Optimization",
        path: "01-foundations/02-mathematics-for-ai/notebooks/04-optimization/01_gradient_descent.ipynb",
        description: "Gradient descent variants: SGD, Mini-batch, Momentum, Adam",
        topics: ["SGD", "Momentum", "Adam", "Learning Rate"],
        level: "Intermediate",
        duration: "3-4 hours",
    },
    {
        id: "convex-optimization",
        title: "Convex Optimization",
        module: "Foundations",
        moduleId: "foundations",
        submodule: "Optimization",
        path: "01-foundations/02-mathematics-for-ai/notebooks/04-optimization/02_convex_optimization.ipynb",
        description: "Convex functions, optimization, and constraints",
        topics: ["Convexity", "Constraints", "Lagrangian", "KKT Conditions"],
        level: "Advanced",
        duration: "3-4 hours",
    },
    // Data Manipulation & Visualization
    {
        id: "numpy-pandas",
        title: "NumPy & Pandas",
        module: "Foundations",
        moduleId: "foundations",
        submodule: "Data Manipulation",
        path: "01-foundations/03-data-manipulation/notebooks/01_numpy_pandas.ipynb",
        description: "Master data manipulation with NumPy arrays and Pandas DataFrames",
        topics: ["Arrays", "DataFrames", "Data Cleaning", "Aggregation"],
        level: "Beginner",
        duration: "3-4 hours",
    },
    {
        id: "visualization",
        title: "Data Visualization",
        module: "Foundations",
        moduleId: "foundations",
        submodule: "Data Visualization",
        path: "01-foundations/04-data-visualization/notebooks/01_visualization.ipynb",
        description: "Create compelling visualizations with Matplotlib, Seaborn, and Plotly",
        topics: ["Matplotlib", "Seaborn", "Plotly", "Charts"],
        level: "Beginner",
        duration: "2-3 hours",
    },

    // ==================== MACHINE LEARNING ====================
    {
        id: "ml-workflow",
        title: "ML Workflow",
        module: "Machine Learning",
        moduleId: "machine-learning",
        submodule: "ML Fundamentals",
        path: "02-machine-learning/01-ml-fundamentals/notebooks/01_ml_workflow.ipynb",
        description: "End-to-end machine learning workflow from data to deployment",
        topics: ["Problem Framing", "Data Prep", "Training", "Evaluation"],
        level: "Intermediate",
        duration: "3-4 hours",
    },
    {
        id: "supervised-learning",
        title: "Supervised Learning Overview",
        module: "Machine Learning",
        moduleId: "machine-learning",
        submodule: "Supervised Learning",
        path: "02-machine-learning/02-supervised-learning/notebooks/01_supervised_learning.ipynb",
        description: "Introduction to supervised learning concepts and algorithms",
        topics: ["Classification", "Regression", "Training", "Validation"],
        level: "Intermediate",
        duration: "2-3 hours",
    },
    {
        id: "linear-regression",
        title: "Linear Regression",
        module: "Machine Learning",
        moduleId: "machine-learning",
        submodule: "Supervised Learning",
        path: "02-machine-learning/02-supervised-learning/notebooks/01_linear_regression.ipynb",
        description: "Implement linear regression from scratch and with scikit-learn",
        topics: ["OLS", "Gradient Descent", "Regularization", "Feature Scaling"],
        level: "Intermediate",
        duration: "2-3 hours",
    },
    {
        id: "logistic-regression",
        title: "Logistic Regression",
        module: "Machine Learning",
        moduleId: "machine-learning",
        submodule: "Supervised Learning",
        path: "02-machine-learning/02-supervised-learning/notebooks/02_logistic_regression.ipynb",
        description: "Binary and multiclass classification with logistic regression",
        topics: ["Sigmoid", "Cross-Entropy", "Softmax", "Classification"],
        level: "Intermediate",
        duration: "2-3 hours",
    },
    {
        id: "decision-trees",
        title: "Decision Trees & Random Forests",
        module: "Machine Learning",
        moduleId: "machine-learning",
        submodule: "Supervised Learning",
        path: "02-machine-learning/02-supervised-learning/notebooks/03_decision_trees_random_forests.ipynb",
        description: "Tree-based models and ensemble methods",
        topics: ["Decision Trees", "Random Forests", "Feature Importance", "Pruning"],
        level: "Intermediate",
        duration: "3-4 hours",
    },
    {
        id: "svm",
        title: "Support Vector Machines",
        module: "Machine Learning",
        moduleId: "machine-learning",
        submodule: "Supervised Learning",
        path: "02-machine-learning/02-supervised-learning/notebooks/04_svm.ipynb",
        description: "SVM for classification and regression with kernels",
        topics: ["SVM", "Kernels", "Margin", "Support Vectors"],
        level: "Intermediate",
        duration: "3-4 hours",
    },
    {
        id: "unsupervised-learning",
        title: "Unsupervised Learning Overview",
        module: "Machine Learning",
        moduleId: "machine-learning",
        submodule: "Unsupervised Learning",
        path: "02-machine-learning/03-unsupervised-learning/notebooks/01_unsupervised_learning.ipynb",
        description: "Introduction to clustering and dimensionality reduction",
        topics: ["Clustering", "Dimensionality Reduction", "Anomaly Detection"],
        level: "Intermediate",
        duration: "2-3 hours",
    },
    {
        id: "kmeans",
        title: "K-Means Clustering",
        module: "Machine Learning",
        moduleId: "machine-learning",
        submodule: "Unsupervised Learning",
        path: "02-machine-learning/03-unsupervised-learning/notebooks/01_kmeans.ipynb",
        description: "K-Means clustering algorithm and evaluation",
        topics: ["K-Means", "Elbow Method", "Silhouette Score", "Initialization"],
        level: "Intermediate",
        duration: "2-3 hours",
    },
    {
        id: "pca",
        title: "Principal Component Analysis (PCA)",
        module: "Machine Learning",
        moduleId: "machine-learning",
        submodule: "Unsupervised Learning",
        path: "02-machine-learning/03-unsupervised-learning/notebooks/02_pca.ipynb",
        description: "Dimensionality reduction with PCA",
        topics: ["PCA", "Variance", "Dimensionality Reduction", "Visualization"],
        level: "Intermediate",
        duration: "2-3 hours",
    },

    // ==================== DEEP LEARNING ====================
    {
        id: "neural-networks-scratch",
        title: "Neural Networks from Scratch",
        module: "Deep Learning",
        moduleId: "deep-learning",
        submodule: "Neural Network Basics",
        path: "03-deep-learning/01-neural-network-basics/notebooks/01_neural_networks_from_scratch.ipynb",
        description: "Build neural networks from scratch with NumPy",
        topics: ["Perceptron", "Backpropagation", "Activation Functions", "Loss"],
        level: "Intermediate",
        duration: "4-5 hours",
    },
    {
        id: "cnn",
        title: "Convolutional Neural Networks",
        module: "Deep Learning",
        moduleId: "deep-learning",
        submodule: "CNN & Computer Vision",
        path: "03-deep-learning/02-cnn-computer-vision/notebooks/01_cnn.ipynb",
        description: "Build CNNs for image classification and computer vision",
        topics: ["Convolution", "Pooling", "Transfer Learning", "Image Classification"],
        level: "Intermediate",
        duration: "4-5 hours",
    },
    {
        id: "rnn-lstm",
        title: "RNN & LSTM",
        module: "Deep Learning",
        moduleId: "deep-learning",
        submodule: "Sequence Models",
        path: "03-deep-learning/03-rnn-sequence-models/notebooks/01_rnn_lstm.ipynb",
        description: "Recurrent neural networks for sequence modeling",
        topics: ["RNN", "LSTM", "GRU", "Sequence-to-Sequence"],
        level: "Intermediate",
        duration: "4-5 hours",
    },
    {
        id: "attention-transformers",
        title: "Attention & Transformers",
        module: "Deep Learning",
        moduleId: "deep-learning",
        submodule: "Transformers",
        path: "03-deep-learning/04-transformers/notebooks/01_attention_transformers.ipynb",
        description: "Understanding attention mechanisms and transformer architecture",
        topics: ["Self-Attention", "Multi-Head Attention", "Positional Encoding", "Transformer"],
        level: "Advanced",
        duration: "5-6 hours",
    },

    // ==================== NLP ====================
    {
        id: "nlp-basics",
        title: "NLP Basics",
        module: "NLP",
        moduleId: "nlp",
        submodule: "Text Processing",
        path: "04-nlp/01-text-processing/notebooks/01_nlp_basics.ipynb",
        description: "Text preprocessing, tokenization, and basic NLP techniques",
        topics: ["Tokenization", "Stemming", "Lemmatization", "Stop Words"],
        level: "Beginner",
        duration: "2-3 hours",
    },
    {
        id: "word-embeddings",
        title: "Word Embeddings",
        module: "NLP",
        moduleId: "nlp",
        submodule: "Text Processing",
        path: "04-nlp/01-text-processing/notebooks/01_word_embeddings.ipynb",
        description: "Word2Vec, GloVe, and contextual embeddings",
        topics: ["Word2Vec", "GloVe", "FastText", "Embeddings"],
        level: "Intermediate",
        duration: "3-4 hours",
    },
    {
        id: "llm-fundamentals",
        title: "LLM Fundamentals",
        module: "NLP",
        moduleId: "nlp",
        submodule: "Language Models",
        path: "04-nlp/02-language-models/notebooks/01_llm_fundamentals.ipynb",
        description: "Understanding large language models and their architectures",
        topics: ["Language Models", "BERT", "GPT", "Pre-training"],
        level: "Advanced",
        duration: "4-5 hours",
    },
    {
        id: "prompt-engineering-nlp",
        title: "Prompt Engineering",
        module: "NLP",
        moduleId: "nlp",
        submodule: "Prompt Engineering",
        path: "04-nlp/03-prompt-engineering/notebooks/01_prompt_engineering.ipynb",
        description: "Effective prompting techniques for LLMs",
        topics: ["Zero-shot", "Few-shot", "Chain-of-Thought", "Prompting"],
        level: "Intermediate",
        duration: "2-3 hours",
    },
    {
        id: "rag-nlp",
        title: "RAG (Retrieval-Augmented Generation)",
        module: "NLP",
        moduleId: "nlp",
        submodule: "RAG",
        path: "04-nlp/04-rag/notebooks/01_rag.ipynb",
        description: "Building RAG systems for knowledge-enhanced LLMs",
        topics: ["RAG", "Vector Search", "Retrieval", "Generation"],
        level: "Advanced",
        duration: "4-5 hours",
    },
    {
        id: "fine-tuning-nlp",
        title: "Fine-tuning Language Models",
        module: "NLP",
        moduleId: "nlp",
        submodule: "Fine-tuning",
        path: "04-nlp/05-fine-tuning/notebooks/01_fine_tuning.ipynb",
        description: "Fine-tuning pre-trained models for specific tasks",
        topics: ["Fine-tuning", "Transfer Learning", "Domain Adaptation"],
        level: "Advanced",
        duration: "4-5 hours",
    },

    // ==================== GENERATIVE AI ====================
    {
        id: "transformer-architecture",
        title: "Transformer Architecture Deep Dive",
        module: "Generative AI",
        moduleId: "generative-ai",
        submodule: "Transformer Deep Dive",
        path: "05-generative-ai/01-transformer-deep-dive/notebooks/01_transformer_architecture.ipynb",
        description: "Complete implementation and understanding of transformer architecture",
        topics: ["Encoder", "Decoder", "Multi-Head Attention", "FFN"],
        level: "Advanced",
        duration: "5-6 hours",
        featured: true,
    },
    {
        id: "open-source-llms",
        title: "Open Source LLMs",
        module: "Generative AI",
        moduleId: "generative-ai",
        submodule: "Large Language Models",
        path: "05-generative-ai/02-large-language-models/notebooks/05_open_source_llms.ipynb",
        description: "Working with open-source LLMs: Llama, Mistral, and more",
        topics: ["Llama", "Mistral", "Falcon", "Open Source"],
        level: "Advanced",
        duration: "4-5 hours",
    },
    {
        id: "latest-oss-experiments",
        title: "Latest OSS Experiments 2026",
        module: "Generative AI",
        moduleId: "generative-ai",
        submodule: "Large Language Models",
        path: "05-generative-ai/02-large-language-models/notebooks/06_latest_oss_experiments.ipynb",
        description: "Hands-on experiments with the latest open-source LLMs including quantization and fine-tuning",
        topics: ["Quantization", "LoRA", "Multimodal", "Model Selection"],
        level: "Advanced",
        duration: "4-5 hours",
        featured: true,
    },
    {
        id: "prompt-techniques",
        title: "Advanced Prompt Techniques",
        module: "Generative AI",
        moduleId: "generative-ai",
        submodule: "Prompt Engineering",
        path: "05-generative-ai/03-prompt-engineering/notebooks/01_prompt_techniques.ipynb",
        description: "Advanced prompting: CoT, ToT, ReAct, and more",
        topics: ["Chain-of-Thought", "Tree-of-Thought", "ReAct", "Self-Consistency"],
        level: "Intermediate",
        duration: "3-4 hours",
    },
    {
        id: "fine-tuning-lora",
        title: "Fine-tuning with LoRA",
        module: "Generative AI",
        moduleId: "generative-ai",
        submodule: "Fine-tuning LLMs",
        path: "05-generative-ai/04-fine-tuning-llms/notebooks/01_fine_tuning_lora.ipynb",
        description: "Parameter-efficient fine-tuning with LoRA and QLoRA",
        topics: ["LoRA", "QLoRA", "PEFT", "Efficient Fine-tuning"],
        level: "Advanced",
        duration: "4-5 hours",
    },
    {
        id: "rag-basics",
        title: "RAG Systems",
        module: "Generative AI",
        moduleId: "generative-ai",
        submodule: "RAG Systems",
        path: "05-generative-ai/05-rag-systems/notebooks/01_rag_basics.ipynb",
        description: "Building production-ready RAG systems with vector databases",
        topics: ["Vector DB", "Embeddings", "LangChain", "Chunking"],
        level: "Advanced",
        duration: "5-6 hours",
    },
    {
        id: "ai-agents",
        title: "AI Agents",
        module: "Generative AI",
        moduleId: "generative-ai",
        submodule: "AI Agents",
        path: "05-generative-ai/06-ai-agents/notebooks/01_agents_basics.ipynb",
        description: "Building autonomous AI agents with tool use and planning",
        topics: ["ReAct", "Tool Use", "Planning", "Memory"],
        level: "Advanced",
        duration: "5-6 hours",
        featured: true,
    },
];

const modules = [
    { id: "all", name: "All Modules" },
    { id: "foundations", name: "Foundations" },
    { id: "machine-learning", name: "Machine Learning" },
    { id: "deep-learning", name: "Deep Learning" },
    { id: "nlp", name: "NLP" },
    { id: "generative-ai", name: "Generative AI" },
];

const levels = ["All", "Beginner", "Intermediate", "Advanced"];

const levelColors: Record<string, string> = {
    Beginner: "bg-green-500/20 text-green-400",
    Intermediate: "bg-yellow-500/20 text-yellow-400",
    Advanced: "bg-red-500/20 text-red-400",
};

export default function NotebooksPage() {
    const [selectedModule, setSelectedModule] = useState("all");
    const [selectedLevel, setSelectedLevel] = useState("All");
    const [searchQuery, setSearchQuery] = useState("");

    const filteredNotebooks = notebooks.filter((notebook) => {
        const moduleMatch = selectedModule === "all" || notebook.moduleId === selectedModule;
        const levelMatch = selectedLevel === "All" || notebook.level === selectedLevel;
        const searchMatch =
            notebook.title.toLowerCase().includes(searchQuery.toLowerCase()) ||
            notebook.description.toLowerCase().includes(searchQuery.toLowerCase()) ||
            notebook.topics.some((t) => t.toLowerCase().includes(searchQuery.toLowerCase())) ||
            (notebook.submodule && notebook.submodule.toLowerCase().includes(searchQuery.toLowerCase()));

        return moduleMatch && levelMatch && searchMatch;
    });

    return (
        <div className="min-h-screen pt-24 pb-16">
            <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8">
                {/* Header */}
                <motion.div
                    initial={{ opacity: 0, y: 20 }}
                    animate={{ opacity: 1, y: 0 }}
                    transition={{ duration: 0.6 }}
                    className="text-center mb-12"
                >
                    <div className="inline-flex items-center space-x-2 badge-gradient mb-4">
                        <FileCode className="h-4 w-4" />
                        <span>Interactive Learning</span>
                    </div>
                    <h1 className="text-4xl sm:text-5xl font-bold mb-4">
                        Jupyter <span className="gradient-text">Notebooks</span>
                    </h1>
                    <p className="text-xl text-gray-400 max-w-3xl mx-auto">
                        Hands-on learning with {notebooks.length}+ interactive Jupyter notebooks. Each notebook includes
                        explanations, code examples, and exercises.
                    </p>
                </motion.div>

                {/* Filters */}
                <div className="glass-card p-4 mb-8">
                    <div className="flex flex-col lg:flex-row gap-4">
                        {/* Search */}
                        <div className="flex-1 relative">
                            <Search className="absolute left-3 top-1/2 transform -translate-y-1/2 h-5 w-5 text-gray-500" />
                            <input
                                type="text"
                                placeholder="Search notebooks..."
                                value={searchQuery}
                                onChange={(e) => setSearchQuery(e.target.value)}
                                className="w-full pl-10 pr-4 py-2 bg-white/5 border border-white/10 rounded-lg text-white placeholder-gray-500 focus:outline-none focus:ring-2 focus:ring-primary/50"
                            />
                        </div>

                        {/* Module Filter */}
                        <div className="flex items-center space-x-2">
                            <Filter className="h-5 w-5 text-gray-500" />
                            <select
                                value={selectedModule}
                                onChange={(e) => setSelectedModule(e.target.value)}
                                className="px-4 py-2 bg-white/5 border border-white/10 rounded-lg text-white focus:outline-none focus:ring-2 focus:ring-primary/50"
                            >
                                {modules.map((module) => (
                                    <option key={module.id} value={module.id} className="bg-gray-900">
                                        {module.name}
                                    </option>
                                ))}
                            </select>
                        </div>

                        {/* Level Filter */}
                        <div className="flex items-center space-x-2">
                            {levels.map((level) => (
                                <button
                                    key={level}
                                    onClick={() => setSelectedLevel(level)}
                                    className={`px-4 py-2 rounded-lg text-sm font-medium transition-all ${selectedLevel === level ? "bg-primary text-white" : "bg-white/5 text-gray-400 hover:bg-white/10"
                                        }`}
                                >
                                    {level}
                                </button>
                            ))}
                        </div>
                    </div>
                </div>

                {/* Results Count */}
                <div className="flex items-center justify-between mb-6">
                    <p className="text-gray-400">
                        Showing {filteredNotebooks.length} notebook{filteredNotebooks.length !== 1 ? "s" : ""}
                    </p>
                </div>

                {/* Notebooks Grid */}
                <div className="grid md:grid-cols-2 lg:grid-cols-3 gap-6">
                    {filteredNotebooks.map((notebook, index) => (
                        <motion.div
                            key={notebook.id}
                            initial={{ opacity: 0, y: 20 }}
                            animate={{ opacity: 1, y: 0 }}
                            transition={{ duration: 0.5, delay: index * 0.02 }}
                        >
                            <div className={`glass-card h-full flex flex-col ${notebook.featured ? "ring-2 ring-primary/50" : ""}`}>
                                {notebook.featured && (
                                    <div className="bg-gradient-to-r from-primary to-purple-500 text-white text-center py-1.5 text-xs font-medium flex items-center justify-center space-x-1">
                                        <Sparkles className="h-3 w-3" />
                                        <span>Featured</span>
                                    </div>
                                )}

                                <div className="p-5 flex-1 flex flex-col">
                                    {/* Header */}
                                    <div className="flex items-start justify-between mb-3">
                                        <div className="flex items-center space-x-2">
                                            <div className="w-10 h-10 rounded-lg bg-primary/20 flex items-center justify-center">
                                                <Code2 className="h-5 w-5 text-primary" />
                                            </div>
                                        </div>
                                        <span className={`px-2 py-1 rounded-full text-xs font-medium ${levelColors[notebook.level]}`}>
                                            {notebook.level}
                                        </span>
                                    </div>

                                    {/* Content */}
                                    <h3 className="font-semibold text-lg mb-1">{notebook.title}</h3>
                                    <p className="text-sm text-gray-500 mb-1">{notebook.module}</p>
                                    {notebook.submodule && <p className="text-xs text-primary/70 mb-2">{notebook.submodule}</p>}
                                    <p className="text-sm text-gray-400 mb-4 flex-1">{notebook.description}</p>

                                    {/* Topics */}
                                    <div className="flex flex-wrap gap-1.5 mb-4">
                                        {notebook.topics.slice(0, 4).map((topic) => (
                                            <span key={topic} className="px-2 py-0.5 text-xs rounded-full bg-white/10 text-gray-300">
                                                {topic}
                                            </span>
                                        ))}
                                    </div>

                                    {/* Footer */}
                                    <div className="flex items-center justify-between pt-4 border-t border-white/10">
                                        <span className="text-xs text-gray-500">{notebook.duration}</span>
                                        <div className="flex items-center space-x-2">
                                            <a
                                                href={`https://github.com/Balaji91221/ai-ml-genai-roadmap/blob/main/${notebook.path}`}
                                                target="_blank"
                                                rel="noopener noreferrer"
                                                className="p-2 rounded-lg bg-white/5 text-gray-400 hover:text-white hover:bg-white/10 transition-all"
                                                title="View on GitHub"
                                            >
                                                <ExternalLink className="h-4 w-4" />
                                            </a>
                                            <Link
                                                href={`/notebooks/${notebook.id}`}
                                                className="p-2 rounded-lg bg-primary/20 text-primary hover:bg-primary/30 transition-all"
                                                title="Open Notebook"
                                            >
                                                <Play className="h-4 w-4" />
                                            </Link>
                                        </div>
                                    </div>
                                </div>
                            </div>
                        </motion.div>
                    ))}
                </div>

                {/* Empty State */}
                {filteredNotebooks.length === 0 && (
                    <div className="text-center py-16">
                        <FolderOpen className="h-16 w-16 text-gray-600 mx-auto mb-4" />
                        <h3 className="text-xl font-semibold mb-2">No notebooks found</h3>
                        <p className="text-gray-400 mb-4">Try adjusting your filters or search query</p>
                        <button
                            onClick={() => {
                                setSelectedModule("all");
                                setSelectedLevel("All");
                                setSearchQuery("");
                            }}
                            className="text-primary hover:underline"
                        >
                            Clear all filters
                        </button>
                    </div>
                )}

                {/* GitHub CTA */}
                <motion.div
                    initial={{ opacity: 0, y: 20 }}
                    whileInView={{ opacity: 1, y: 0 }}
                    transition={{ duration: 0.6 }}
                    viewport={{ once: true }}
                    className="mt-16"
                >
                    <div className="glass-card p-8 text-center">
                        <h3 className="text-xl font-bold mb-2">Want to run these notebooks locally?</h3>
                        <p className="text-gray-400 mb-6">Clone our GitHub repository and run the notebooks in your own environment</p>
                        <div className="flex flex-col sm:flex-row items-center justify-center gap-4">
                            <a
                                href="https://github.com/Balaji91221/ai-ml-genai-roadmap"
                                target="_blank"
                                rel="noopener noreferrer"
                                className="btn-primary flex items-center space-x-2"
                            >
                                <Download className="h-5 w-5" />
                                <span>Clone Repository</span>
                            </a>
                            <Link
                                href="/resources#setup"
                                className="px-6 py-3 rounded-xl border border-white/20 text-white hover:bg-white/10 transition-all flex items-center space-x-2"
                            >
                                <BookOpen className="h-5 w-5" />
                                <span>Setup Guide</span>
                            </Link>
                        </div>
                    </div>
                </motion.div>
            </div>
        </div>
    );
}
