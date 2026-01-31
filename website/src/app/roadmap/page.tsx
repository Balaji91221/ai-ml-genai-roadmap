"use client";

import Link from "next/link";
import { motion } from "framer-motion";
import {
    ArrowRight,
    BookOpen,
    CheckCircle2,
    Circle,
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
    Target,
} from "lucide-react";

const roadmapPhases = [
    {
        phase: 1,
        title: "Python & Mathematics Foundations",
        duration: "4-6 weeks",
        status: "foundation",
        color: "from-blue-500 to-cyan-500",
        icon: Code2,
        modules: [
            { name: "Python Essentials", path: "/modules/foundations", topics: ["Data Types", "Functions", "OOP", "File I/O"] },
            { name: "Linear Algebra", path: "/modules/foundations", topics: ["Vectors", "Matrices", "Eigenvalues", "SVD"] },
            { name: "Probability & Statistics", path: "/modules/foundations", topics: ["Distributions", "Bayes Theorem", "Hypothesis Testing"] },
            { name: "Calculus & Optimization", path: "/modules/foundations", topics: ["Derivatives", "Gradient Descent", "Convex Optimization"] },
        ],
        outcomes: [
            "Write clean, efficient Python code",
            "Understand mathematical foundations of ML",
            "Work with NumPy, Pandas, Matplotlib",
        ],
    },
    {
        phase: 2,
        title: "Data Manipulation & Visualization",
        duration: "2-3 weeks",
        status: "foundation",
        color: "from-cyan-500 to-teal-500",
        icon: Database,
        modules: [
            { name: "NumPy Mastery", path: "/modules/foundations", topics: ["Arrays", "Broadcasting", "Linear Algebra Ops"] },
            { name: "Pandas Deep Dive", path: "/modules/foundations", topics: ["DataFrames", "Data Cleaning", "Aggregation"] },
            { name: "Data Visualization", path: "/modules/foundations", topics: ["Matplotlib", "Seaborn", "Plotly"] },
        ],
        outcomes: [
            "Efficiently manipulate large datasets",
            "Create insightful visualizations",
            "Prepare data for ML pipelines",
        ],
    },
    {
        phase: 3,
        title: "Machine Learning Fundamentals",
        duration: "6-8 weeks",
        status: "core",
        color: "from-green-500 to-emerald-500",
        icon: TrendingUp,
        modules: [
            { name: "ML Workflow", path: "/modules/machine-learning", topics: ["Problem Framing", "Data Splitting", "Feature Engineering"] },
            { name: "Supervised Learning", path: "/modules/machine-learning", topics: ["Linear Regression", "Logistic Regression", "SVM", "Trees"] },
            { name: "Unsupervised Learning", path: "/modules/machine-learning", topics: ["K-Means", "Hierarchical Clustering", "PCA", "DBSCAN"] },
            { name: "Model Evaluation", path: "/modules/machine-learning", topics: ["Cross-Validation", "Metrics", "Hyperparameter Tuning"] },
        ],
        outcomes: [
            "Build end-to-end ML pipelines",
            "Choose appropriate algorithms",
            "Evaluate and improve model performance",
        ],
    },
    {
        phase: 4,
        title: "Deep Learning & Neural Networks",
        duration: "8-10 weeks",
        status: "advanced",
        color: "from-purple-500 to-pink-500",
        icon: Layers,
        modules: [
            { name: "Neural Network Basics", path: "/modules/deep-learning", topics: ["Perceptrons", "Backpropagation", "Activation Functions"] },
            { name: "CNNs & Computer Vision", path: "/modules/deep-learning", topics: ["Convolutions", "Pooling", "Transfer Learning", "YOLO"] },
            { name: "RNNs & Sequence Models", path: "/modules/deep-learning", topics: ["LSTM", "GRU", "Bidirectional RNNs"] },
            { name: "Transformers", path: "/modules/deep-learning", topics: ["Self-Attention", "Positional Encoding", "BERT", "GPT"] },
        ],
        outcomes: [
            "Build neural networks from scratch",
            "Apply CNNs to image tasks",
            "Understand transformer architecture",
        ],
    },
    {
        phase: 5,
        title: "Natural Language Processing",
        duration: "6-8 weeks",
        status: "advanced",
        color: "from-orange-500 to-red-500",
        icon: MessageSquare,
        modules: [
            { name: "Text Processing", path: "/modules/nlp", topics: ["Tokenization", "Stemming", "NER", "POS Tagging"] },
            { name: "Word Embeddings", path: "/modules/nlp", topics: ["Word2Vec", "GloVe", "FastText"] },
            { name: "Language Models", path: "/modules/nlp", topics: ["N-grams", "BERT", "GPT", "T5"] },
            { name: "Advanced NLP", path: "/modules/nlp", topics: ["Question Answering", "Summarization", "Translation"] },
        ],
        outcomes: [
            "Process and analyze text data",
            "Build NLP applications",
            "Fine-tune language models",
        ],
    },
    {
        phase: 6,
        title: "Generative AI & LLMs",
        duration: "8-12 weeks",
        status: "cutting-edge",
        color: "from-violet-500 to-purple-500",
        icon: Sparkles,
        modules: [
            { name: "Transformer Deep Dive", path: "/modules/generative-ai", topics: ["Architecture", "Training", "Scaling Laws"] },
            { name: "Large Language Models", path: "/modules/generative-ai", topics: ["GPT-4", "Claude", "Llama", "Quantization"] },
            { name: "Prompt Engineering", path: "/modules/generative-ai", topics: ["Zero-shot", "Few-shot", "Chain-of-Thought"] },
            { name: "Fine-tuning LLMs", path: "/modules/generative-ai", topics: ["LoRA", "QLoRA", "PEFT", "RLHF"] },
        ],
        outcomes: [
            "Understand LLM architecture",
            "Master prompt engineering",
            "Fine-tune models for specific tasks",
        ],
    },
    {
        phase: 7,
        title: "RAG & AI Agents",
        duration: "4-6 weeks",
        status: "cutting-edge",
        color: "from-pink-500 to-rose-500",
        icon: Cpu,
        modules: [
            { name: "RAG Systems", path: "/modules/generative-ai", topics: ["Vector Databases", "Embeddings", "Retrieval", "LangChain"] },
            { name: "AI Agents", path: "/modules/generative-ai", topics: ["ReAct", "Tool Use", "Planning", "Memory"] },
            { name: "VannaAI & MindsDB", path: "/modules/generative-ai", topics: ["Text-to-SQL", "AI Tables", "Database Integration"] },
        ],
        outcomes: [
            "Build production RAG systems",
            "Create autonomous AI agents",
            "Integrate AI with databases",
        ],
    },
    {
        phase: 8,
        title: "MLOps & Production",
        duration: "4-6 weeks",
        status: "production",
        color: "from-rose-500 to-orange-500",
        icon: Rocket,
        modules: [
            { name: "MLOps Fundamentals", path: "/modules/advanced", topics: ["Version Control", "Experiment Tracking", "CI/CD"] },
            { name: "Model Deployment", path: "/modules/advanced", topics: ["Docker", "Kubernetes", "Model Serving"] },
            { name: "Monitoring & Maintenance", path: "/modules/advanced", topics: ["Data Drift", "Model Drift", "A/B Testing"] },
        ],
        outcomes: [
            "Deploy models to production",
            "Set up ML pipelines",
            "Monitor and maintain ML systems",
        ],
    },
];

const statusColors: Record<string, string> = {
    foundation: "bg-blue-500/20 text-blue-400",
    core: "bg-green-500/20 text-green-400",
    advanced: "bg-purple-500/20 text-purple-400",
    "cutting-edge": "bg-violet-500/20 text-violet-400",
    production: "bg-orange-500/20 text-orange-400",
};

export default function RoadmapPage() {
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
                        <Target className="h-4 w-4" />
                        <span>Complete Learning Path</span>
                    </div>
                    <h1 className="text-4xl sm:text-5xl font-bold mb-4">
                        AI/ML/GenAI <span className="gradient-text">Learning Roadmap</span>
                    </h1>
                    <p className="text-xl text-gray-400 max-w-3xl mx-auto">
                        A structured 8-phase journey from Python basics to production AI systems.
                        Follow this roadmap to become a proficient AI/ML engineer.
                    </p>
                </motion.div>

                {/* Timeline Legend */}
                <div className="flex flex-wrap justify-center gap-4 mb-12">
                    {Object.entries({
                        foundation: "Foundation",
                        core: "Core ML",
                        advanced: "Advanced",
                        "cutting-edge": "Cutting Edge",
                        production: "Production",
                    }).map(([key, label]) => (
                        <div key={key} className="flex items-center space-x-2">
                            <div className={`w-3 h-3 rounded-full ${statusColors[key].split(" ")[0]}`} />
                            <span className="text-sm text-gray-400">{label}</span>
                        </div>
                    ))}
                </div>

                {/* Roadmap Timeline */}
                <div className="relative">
                    {/* Vertical Line */}
                    <div className="absolute left-8 md:left-1/2 top-0 bottom-0 w-0.5 bg-gradient-to-b from-blue-500 via-purple-500 to-rose-500" />

                    {roadmapPhases.map((phase, index) => (
                        <motion.div
                            key={phase.phase}
                            initial={{ opacity: 0, y: 20 }}
                            whileInView={{ opacity: 1, y: 0 }}
                            transition={{ duration: 0.5, delay: index * 0.1 }}
                            viewport={{ once: true }}
                            className={`relative flex items-start mb-12 ${index % 2 === 0 ? "md:flex-row" : "md:flex-row-reverse"
                                }`}
                        >
                            {/* Phase Number Circle */}
                            <div className="absolute left-8 md:left-1/2 transform -translate-x-1/2 z-10">
                                <div className={`w-16 h-16 rounded-full bg-gradient-to-r ${phase.color} flex items-center justify-center shadow-lg`}>
                                    <phase.icon className="h-8 w-8 text-white" />
                                </div>
                            </div>

                            {/* Content Card */}
                            <div className={`ml-24 md:ml-0 md:w-[calc(50%-3rem)] ${index % 2 === 0 ? "md:pr-12" : "md:pl-12"
                                }`}>
                                <div className="glass-card p-6">
                                    {/* Phase Header */}
                                    <div className="flex items-start justify-between mb-4">
                                        <div>
                                            <span className="text-sm text-gray-500">Phase {phase.phase}</span>
                                            <h3 className="text-xl font-bold">{phase.title}</h3>
                                        </div>
                                        <span className={`px-3 py-1 rounded-full text-xs font-medium ${statusColors[phase.status]}`}>
                                            {phase.status.replace("-", " ")}
                                        </span>
                                    </div>

                                    {/* Duration */}
                                    <div className="flex items-center space-x-2 text-sm text-gray-400 mb-4">
                                        <Clock className="h-4 w-4" />
                                        <span>{phase.duration}</span>
                                    </div>

                                    {/* Modules */}
                                    <div className="space-y-3 mb-4">
                                        {phase.modules.map((module) => (
                                            <Link
                                                key={module.name}
                                                href={module.path}
                                                className="block p-3 rounded-lg bg-white/5 hover:bg-white/10 transition-colors group"
                                            >
                                                <div className="flex items-center justify-between mb-2">
                                                    <span className="font-medium group-hover:text-primary transition-colors">
                                                        {module.name}
                                                    </span>
                                                    <ArrowRight className="h-4 w-4 text-gray-500 group-hover:text-primary transition-colors" />
                                                </div>
                                                <div className="flex flex-wrap gap-1">
                                                    {module.topics.slice(0, 3).map((topic) => (
                                                        <span key={topic} className="text-xs text-gray-500">
                                                            {topic}
                                                            {module.topics.indexOf(topic) < 2 && " • "}
                                                        </span>
                                                    ))}
                                                    {module.topics.length > 3 && (
                                                        <span className="text-xs text-gray-600">+{module.topics.length - 3} more</span>
                                                    )}
                                                </div>
                                            </Link>
                                        ))}
                                    </div>

                                    {/* Outcomes */}
                                    <div className="border-t border-white/10 pt-4">
                                        <h4 className="text-sm font-medium text-gray-400 mb-2">Learning Outcomes</h4>
                                        <ul className="space-y-2">
                                            {phase.outcomes.map((outcome) => (
                                                <li key={outcome} className="flex items-start space-x-2 text-sm">
                                                    <CheckCircle2 className="h-4 w-4 text-green-500 mt-0.5 flex-shrink-0" />
                                                    <span className="text-gray-300">{outcome}</span>
                                                </li>
                                            ))}
                                        </ul>
                                    </div>
                                </div>
                            </div>
                        </motion.div>
                    ))}
                </div>

                {/* CTA */}
                <motion.div
                    initial={{ opacity: 0, y: 20 }}
                    whileInView={{ opacity: 1, y: 0 }}
                    transition={{ duration: 0.6 }}
                    viewport={{ once: true }}
                    className="text-center mt-16"
                >
                    <div className="glass-card p-8 max-w-2xl mx-auto">
                        <h3 className="text-2xl font-bold mb-4">Ready to Begin?</h3>
                        <p className="text-gray-400 mb-6">
                            Start with the foundations and work your way up. Each phase builds on the previous one.
                        </p>
                        <div className="flex flex-col sm:flex-row items-center justify-center gap-4">
                            <Link href="/modules/foundations" className="btn-primary flex items-center space-x-2">
                                <BookOpen className="h-5 w-5" />
                                <span>Start Phase 1</span>
                            </Link>
                            <Link href="/notebooks" className="px-6 py-3 rounded-xl border border-white/20 text-white hover:bg-white/10 transition-all flex items-center space-x-2">
                                <FileCode className="h-5 w-5" />
                                <span>Browse Notebooks</span>
                            </Link>
                        </div>
                    </div>
                </motion.div>
            </div>
        </div>
    );
}
