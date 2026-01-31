"use client";

import Link from "next/link";
import { motion } from "framer-motion";
import {
    ArrowRight,
    BookOpen,
    Code2,
    Cpu,
    Database,
    FileCode,
    Layers,
    MessageSquare,
    Rocket,
    Sparkles,
    TrendingUp,
    Clock,
    CheckCircle,
    FolderOpen,
} from "lucide-react";

const modules = [
    {
        id: "foundations",
        title: "Foundations",
        subtitle: "Build Your Core Skills",
        description: "Master Python programming and essential mathematics for AI/ML including linear algebra, probability, statistics, and calculus.",
        icon: Code2,
        color: "from-blue-500 to-cyan-500",
        duration: "4-6 weeks",
        notebooks: 4,
        submodules: [
            { name: "Python Essentials", notebooks: 1, topics: ["Data Types", "Functions", "OOP", "File Handling"] },
            { name: "Mathematics for AI", notebooks: 4, topics: ["Linear Algebra", "Probability", "Statistics", "Calculus"] },
            { name: "Data Manipulation", notebooks: 1, topics: ["NumPy", "Pandas", "Data Cleaning"] },
            { name: "Data Visualization", notebooks: 1, topics: ["Matplotlib", "Seaborn", "Plotly"] },
        ],
        prerequisites: ["Basic programming knowledge", "High school mathematics"],
        outcomes: [
            "Write clean, efficient Python code",
            "Understand vector and matrix operations",
            "Apply statistical concepts to data analysis",
            "Create insightful data visualizations",
        ],
    },
    {
        id: "machine-learning",
        title: "Machine Learning",
        subtitle: "Classical ML Algorithms",
        description: "Learn supervised and unsupervised learning algorithms, model evaluation techniques, and feature engineering best practices.",
        icon: TrendingUp,
        color: "from-green-500 to-emerald-500",
        duration: "6-8 weeks",
        notebooks: 8,
        submodules: [
            { name: "ML Fundamentals", notebooks: 1, topics: ["ML Workflow", "Problem Types", "Data Splitting"] },
            { name: "Supervised Learning", notebooks: 4, topics: ["Linear Regression", "Logistic Regression", "SVM", "Decision Trees"] },
            { name: "Unsupervised Learning", notebooks: 2, topics: ["K-Means", "Hierarchical Clustering", "PCA", "DBSCAN"] },
            { name: "Model Evaluation", notebooks: 1, topics: ["Cross-Validation", "Metrics", "Hyperparameter Tuning"] },
        ],
        prerequisites: ["Python proficiency", "Basic statistics"],
        outcomes: [
            "Build end-to-end ML pipelines",
            "Choose appropriate algorithms for different problems",
            "Evaluate and improve model performance",
            "Handle imbalanced datasets and feature engineering",
        ],
    },
    {
        id: "deep-learning",
        title: "Deep Learning",
        subtitle: "Neural Networks & Beyond",
        description: "Master neural network architectures from basic perceptrons to advanced transformers, CNNs for vision, and RNNs for sequences.",
        icon: Layers,
        color: "from-purple-500 to-pink-500",
        duration: "8-10 weeks",
        notebooks: 10,
        submodules: [
            { name: "Neural Network Basics", notebooks: 2, topics: ["Perceptrons", "Backpropagation", "Activation Functions"] },
            { name: "CNNs & Computer Vision", notebooks: 3, topics: ["Convolutions", "Pooling", "Transfer Learning", "Object Detection"] },
            { name: "RNNs & Sequences", notebooks: 2, topics: ["LSTM", "GRU", "Bidirectional RNNs", "Seq2Seq"] },
            { name: "Transformers", notebooks: 2, topics: ["Self-Attention", "Positional Encoding", "BERT", "GPT"] },
            { name: "Advanced Architectures", notebooks: 1, topics: ["GANs", "VAEs", "Diffusion Models"] },
        ],
        prerequisites: ["ML fundamentals", "Linear algebra"],
        outcomes: [
            "Build neural networks from scratch in PyTorch",
            "Apply CNNs to image classification and detection",
            "Understand and implement transformer architecture",
            "Train and fine-tune deep learning models",
        ],
    },
    {
        id: "nlp",
        title: "Natural Language Processing",
        subtitle: "Understanding Human Language",
        description: "Learn text processing, word embeddings, and modern language models. Build applications for sentiment analysis, NER, and more.",
        icon: MessageSquare,
        color: "from-orange-500 to-red-500",
        duration: "6-8 weeks",
        notebooks: 8,
        submodules: [
            { name: "Text Processing", notebooks: 2, topics: ["Tokenization", "Stemming", "Lemmatization", "NER"] },
            { name: "Word Embeddings", notebooks: 2, topics: ["Word2Vec", "GloVe", "FastText", "Contextual Embeddings"] },
            { name: "Language Models", notebooks: 2, topics: ["N-grams", "BERT", "GPT", "T5"] },
            { name: "Advanced NLP", notebooks: 2, topics: ["Question Answering", "Summarization", "Translation"] },
        ],
        prerequisites: ["Deep learning basics", "Python proficiency"],
        outcomes: [
            "Process and analyze text data effectively",
            "Build NLP applications using transformers",
            "Fine-tune pre-trained language models",
            "Implement modern NLP techniques",
        ],
    },
    {
        id: "generative-ai",
        title: "Generative AI",
        subtitle: "LLMs, RAG & AI Agents",
        description: "Master cutting-edge GenAI technologies including large language models, prompt engineering, RAG systems, and autonomous AI agents.",
        icon: Sparkles,
        color: "from-violet-500 to-purple-500",
        duration: "8-12 weeks",
        notebooks: 12,
        submodules: [
            { name: "Transformer Deep Dive", notebooks: 1, topics: ["Architecture Details", "Attention Mechanisms", "Scaling Laws"] },
            { name: "Large Language Models", notebooks: 3, topics: ["GPT-4", "Claude", "Llama", "Mixtral", "Quantization"] },
            { name: "Prompt Engineering", notebooks: 2, topics: ["Zero-shot", "Few-shot", "Chain-of-Thought", "ReAct"] },
            { name: "Fine-tuning LLMs", notebooks: 2, topics: ["LoRA", "QLoRA", "PEFT", "RLHF"] },
            { name: "RAG Systems", notebooks: 2, topics: ["Vector DBs", "Embeddings", "LangChain", "LlamaIndex"] },
            { name: "AI Agents", notebooks: 2, topics: ["Tool Use", "Planning", "Memory", "VannaAI", "MindsDB"] },
        ],
        prerequisites: ["NLP fundamentals", "Transformer architecture"],
        outcomes: [
            "Understand LLM architecture and training",
            "Master advanced prompt engineering techniques",
            "Build production RAG systems",
            "Create autonomous AI agents with tools",
        ],
        featured: true,
    },
    {
        id: "advanced",
        title: "Advanced & MLOps",
        subtitle: "Production AI Systems",
        description: "Learn to deploy, monitor, and maintain ML systems in production. Master MLOps practices, CI/CD for ML, and model governance.",
        icon: Rocket,
        color: "from-rose-500 to-pink-500",
        duration: "4-6 weeks",
        notebooks: 4,
        submodules: [
            { name: "MLOps Fundamentals", notebooks: 2, topics: ["Version Control", "Experiment Tracking", "CI/CD"] },
            { name: "Model Deployment", notebooks: 1, topics: ["Docker", "Kubernetes", "Model Serving", "APIs"] },
            { name: "Monitoring", notebooks: 1, topics: ["Data Drift", "Model Drift", "A/B Testing", "Logging"] },
        ],
        prerequisites: ["ML/DL experience", "Basic DevOps"],
        outcomes: [
            "Deploy models to production environments",
            "Set up automated ML pipelines",
            "Monitor and maintain ML systems",
            "Implement ML best practices",
        ],
    },
];

export default function ModulesPage() {
    return (
        <div className="min-h-screen pt-24 pb-16">
            <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8">
                {/* Header */}
                <motion.div
                    initial={{ opacity: 0, y: 20 }}
                    animate={{ opacity: 1, y: 0 }}
                    transition={{ duration: 0.6 }}
                    className="text-center mb-16"
                >
                    <div className="inline-flex items-center space-x-2 badge-gradient mb-4">
                        <FolderOpen className="h-4 w-4" />
                        <span>Comprehensive Curriculum</span>
                    </div>
                    <h1 className="text-4xl sm:text-5xl font-bold mb-4">
                        Learning <span className="gradient-text">Modules</span>
                    </h1>
                    <p className="text-xl text-gray-400 max-w-3xl mx-auto">
                        Six comprehensive modules covering everything from Python basics to production AI systems.
                        Each module includes detailed notebooks, projects, and assessments.
                    </p>
                </motion.div>

                {/* Modules Grid */}
                <div className="space-y-8">
                    {modules.map((module, index) => (
                        <motion.div
                            key={module.id}
                            initial={{ opacity: 0, y: 20 }}
                            whileInView={{ opacity: 1, y: 0 }}
                            transition={{ duration: 0.5, delay: index * 0.1 }}
                            viewport={{ once: true }}
                        >
                            <div className={`glass-card overflow-hidden ${module.featured ? "ring-2 ring-primary/50" : ""}`}>
                                {module.featured && (
                                    <div className="bg-gradient-to-r from-primary to-purple-500 text-white text-center py-2 text-sm font-medium">
                                        🔥 Most Popular - Updated for 2026
                                    </div>
                                )}

                                <div className="p-6 lg:p-8">
                                    <div className="flex flex-col lg:flex-row lg:items-start gap-6">
                                        {/* Module Info */}
                                        <div className="flex-1">
                                            <div className="flex items-start gap-4 mb-4">
                                                <div className={`w-14 h-14 rounded-xl bg-gradient-to-r ${module.color} flex items-center justify-center flex-shrink-0`}>
                                                    <module.icon className="h-7 w-7 text-white" />
                                                </div>
                                                <div>
                                                    <span className="text-sm text-gray-500">{module.subtitle}</span>
                                                    <h2 className="text-2xl font-bold">{module.title}</h2>
                                                </div>
                                            </div>

                                            <p className="text-gray-400 mb-4">{module.description}</p>

                                            {/* Meta Info */}
                                            <div className="flex flex-wrap gap-4 mb-6">
                                                <div className="flex items-center space-x-2 text-sm text-gray-400">
                                                    <Clock className="h-4 w-4" />
                                                    <span>{module.duration}</span>
                                                </div>
                                                <div className="flex items-center space-x-2 text-sm text-gray-400">
                                                    <FileCode className="h-4 w-4" />
                                                    <span>{module.notebooks} Notebooks</span>
                                                </div>
                                            </div>

                                            {/* Prerequisites */}
                                            <div className="mb-6">
                                                <h4 className="text-sm font-medium text-gray-400 mb-2">Prerequisites</h4>
                                                <div className="flex flex-wrap gap-2">
                                                    {module.prerequisites.map((prereq) => (
                                                        <span key={prereq} className="px-3 py-1 text-xs rounded-full bg-white/10 text-gray-300">
                                                            {prereq}
                                                        </span>
                                                    ))}
                                                </div>
                                            </div>

                                            {/* Outcomes */}
                                            <div className="mb-6">
                                                <h4 className="text-sm font-medium text-gray-400 mb-2">What You&apos;ll Learn</h4>
                                                <ul className="grid sm:grid-cols-2 gap-2">
                                                    {module.outcomes.map((outcome) => (
                                                        <li key={outcome} className="flex items-start space-x-2 text-sm">
                                                            <CheckCircle className="h-4 w-4 text-green-500 mt-0.5 flex-shrink-0" />
                                                            <span className="text-gray-300">{outcome}</span>
                                                        </li>
                                                    ))}
                                                </ul>
                                            </div>
                                        </div>

                                        {/* Submodules */}
                                        <div className="lg:w-80 flex-shrink-0">
                                            <h4 className="text-sm font-medium text-gray-400 mb-3">Submodules</h4>
                                            <div className="space-y-2">
                                                {module.submodules.map((sub) => (
                                                    <div
                                                        key={sub.name}
                                                        className="p-3 rounded-lg bg-white/5 hover:bg-white/10 transition-colors"
                                                    >
                                                        <div className="flex items-center justify-between mb-1">
                                                            <span className="font-medium text-sm">{sub.name}</span>
                                                            <span className="text-xs text-gray-500">{sub.notebooks} notebooks</span>
                                                        </div>
                                                        <div className="flex flex-wrap gap-1">
                                                            {sub.topics.slice(0, 3).map((topic, i) => (
                                                                <span key={topic} className="text-xs text-gray-500">
                                                                    {topic}{i < 2 && sub.topics.length > 1 && " •"}
                                                                </span>
                                                            ))}
                                                        </div>
                                                    </div>
                                                ))}
                                            </div>

                                            <Link
                                                href={`/modules/${module.id}`}
                                                className="btn-primary w-full mt-4 flex items-center justify-center space-x-2"
                                            >
                                                <BookOpen className="h-4 w-4" />
                                                <span>Explore Module</span>
                                                <ArrowRight className="h-4 w-4" />
                                            </Link>
                                        </div>
                                    </div>
                                </div>
                            </div>
                        </motion.div>
                    ))}
                </div>
            </div>
        </div>
    );
}
