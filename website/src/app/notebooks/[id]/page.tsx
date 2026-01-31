"use client";

import Link from "next/link";
import { useParams } from "next/navigation";
import { motion } from "framer-motion";
import { ArrowLeft, BookOpen, Clock, ExternalLink, FileCode, Github } from "lucide-react";
import { NotebookViewer } from "@/components/NotebookViewer";

// Notebook data with raw GitHub URLs
const notebooksData: Record<string, {
    title: string;
    description: string;
    module: string;
    moduleId: string;
    level: string;
    duration: string;
    topics: string[];
    path: string;
    rawUrl: string;
}> = {
    "python-basics": {
        title: "Python Basics",
        description: "Introduction to Python programming fundamentals including data types, functions, and OOP",
        module: "Foundations",
        moduleId: "foundations",
        level: "Beginner",
        duration: "2-3 hours",
        topics: ["Variables", "Functions", "Classes", "File I/O"],
        path: "01-foundations/01-python-essentials/notebooks/01_python_basics.ipynb",
        rawUrl: "https://raw.githubusercontent.com/Balaji91221/ai-ml-genai-roadmap/main/01-foundations/01-python-essentials/notebooks/01_python_basics.ipynb",
    },
    "numpy-pandas": {
        title: "NumPy & Pandas",
        description: "Master data manipulation with NumPy arrays and Pandas DataFrames",
        module: "Foundations",
        moduleId: "foundations",
        level: "Beginner",
        duration: "3-4 hours",
        topics: ["Arrays", "DataFrames", "Data Cleaning", "Aggregation"],
        path: "01-foundations/03-data-manipulation/notebooks/01_numpy_pandas.ipynb",
        rawUrl: "https://raw.githubusercontent.com/Balaji91221/ai-ml-genai-roadmap/main/01-foundations/03-data-manipulation/notebooks/01_numpy_pandas.ipynb",
    },
    "visualization": {
        title: "Data Visualization",
        description: "Create compelling visualizations with Matplotlib, Seaborn, and Plotly",
        module: "Foundations",
        moduleId: "foundations",
        level: "Beginner",
        duration: "2-3 hours",
        topics: ["Matplotlib", "Seaborn", "Plotly", "Charts"],
        path: "01-foundations/04-data-visualization/notebooks/01_visualization.ipynb",
        rawUrl: "https://raw.githubusercontent.com/Balaji91221/ai-ml-genai-roadmap/main/01-foundations/04-data-visualization/notebooks/01_visualization.ipynb",
    },
    "ml-workflow": {
        title: "ML Workflow",
        description: "End-to-end machine learning workflow from data to deployment",
        module: "Machine Learning",
        moduleId: "machine-learning",
        level: "Intermediate",
        duration: "3-4 hours",
        topics: ["Problem Framing", "Data Prep", "Training", "Evaluation"],
        path: "02-machine-learning/01-ml-fundamentals/notebooks/01_ml_workflow.ipynb",
        rawUrl: "https://raw.githubusercontent.com/Balaji91221/ai-ml-genai-roadmap/main/02-machine-learning/01-ml-fundamentals/notebooks/01_ml_workflow.ipynb",
    },
    "linear-regression": {
        title: "Linear Regression",
        description: "Implement linear regression from scratch and with scikit-learn",
        module: "Machine Learning",
        moduleId: "machine-learning",
        level: "Intermediate",
        duration: "2-3 hours",
        topics: ["OLS", "Gradient Descent", "Regularization", "Feature Scaling"],
        path: "02-machine-learning/02-supervised-learning/notebooks/01_linear_regression.ipynb",
        rawUrl: "https://raw.githubusercontent.com/Balaji91221/ai-ml-genai-roadmap/main/02-machine-learning/02-supervised-learning/notebooks/01_linear_regression.ipynb",
    },
    "logistic-regression": {
        title: "Logistic Regression",
        description: "Binary and multiclass classification with logistic regression",
        module: "Machine Learning",
        moduleId: "machine-learning",
        level: "Intermediate",
        duration: "2-3 hours",
        topics: ["Sigmoid", "Cross-Entropy", "Softmax", "Classification"],
        path: "02-machine-learning/02-supervised-learning/notebooks/02_logistic_regression.ipynb",
        rawUrl: "https://raw.githubusercontent.com/Balaji91221/ai-ml-genai-roadmap/main/02-machine-learning/02-supervised-learning/notebooks/02_logistic_regression.ipynb",
    },
    "kmeans": {
        title: "K-Means Clustering",
        description: "Unsupervised learning with K-Means clustering algorithm",
        module: "Machine Learning",
        moduleId: "machine-learning",
        level: "Intermediate",
        duration: "2-3 hours",
        topics: ["Clustering", "Elbow Method", "Silhouette Score", "Initialization"],
        path: "02-machine-learning/03-unsupervised-learning/notebooks/01_kmeans.ipynb",
        rawUrl: "https://raw.githubusercontent.com/Balaji91221/ai-ml-genai-roadmap/main/02-machine-learning/03-unsupervised-learning/notebooks/01_kmeans.ipynb",
    },
    "latest-oss-experiments": {
        title: "Latest OSS Experiments 2026",
        description: "Hands-on experiments with the latest open-source LLMs including quantization and fine-tuning",
        module: "Generative AI",
        moduleId: "generative-ai",
        level: "Advanced",
        duration: "4-5 hours",
        topics: ["Quantization", "LoRA", "Multimodal", "Model Selection"],
        path: "05-generative-ai/02-large-language-models/notebooks/06_latest_oss_experiments.ipynb",
        rawUrl: "https://raw.githubusercontent.com/Balaji91221/ai-ml-genai-roadmap/main/05-generative-ai/02-large-language-models/notebooks/06_latest_oss_experiments.ipynb",
    },
};

const levelColors: Record<string, string> = {
    Beginner: "bg-green-500/20 text-green-400",
    Intermediate: "bg-yellow-500/20 text-yellow-400",
    Advanced: "bg-red-500/20 text-red-400",
};

export default function NotebookPage() {
    const params = useParams();
    const notebookId = params.id as string;
    const notebook = notebooksData[notebookId];

    if (!notebook) {
        return (
            <div className="min-h-screen pt-24 pb-16">
                <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8">
                    <div className="text-center py-20">
                        <h1 className="text-3xl font-bold mb-4">Notebook Not Found</h1>
                        <p className="text-gray-400 mb-8">The notebook you&apos;re looking for doesn&apos;t exist.</p>
                        <Link href="/notebooks" className="btn-primary">
                            Browse All Notebooks
                        </Link>
                    </div>
                </div>
            </div>
        );
    }

    const githubUrl = `https://github.com/Balaji91221/ai-ml-genai-roadmap/blob/main/${notebook.path}`;

    return (
        <div className="min-h-screen pt-24 pb-16">
            <div className="max-w-5xl mx-auto px-4 sm:px-6 lg:px-8">
                {/* Breadcrumb */}
                <Link
                    href="/notebooks"
                    className="inline-flex items-center space-x-2 text-gray-400 hover:text-white mb-6 transition-colors"
                >
                    <ArrowLeft className="h-4 w-4" />
                    <span>Back to Notebooks</span>
                </Link>

                {/* Header */}
                <motion.div
                    initial={{ opacity: 0, y: 20 }}
                    animate={{ opacity: 1, y: 0 }}
                    transition={{ duration: 0.6 }}
                    className="glass-card p-6 mb-8"
                >
                    <div className="flex flex-col md:flex-row md:items-start md:justify-between gap-4">
                        <div>
                            <div className="flex items-center space-x-3 mb-2">
                                <FileCode className="h-6 w-6 text-primary" />
                                <span className={`px-3 py-1 rounded-full text-xs font-medium ${levelColors[notebook.level]}`}>
                                    {notebook.level}
                                </span>
                            </div>
                            <h1 className="text-2xl font-bold mb-2">{notebook.title}</h1>
                            <p className="text-gray-400 mb-4">{notebook.description}</p>

                            <div className="flex flex-wrap gap-4 text-sm text-gray-500">
                                <Link
                                    href={`/modules/${notebook.moduleId}`}
                                    className="flex items-center space-x-1 hover:text-primary transition-colors"
                                >
                                    <BookOpen className="h-4 w-4" />
                                    <span>{notebook.module}</span>
                                </Link>
                                <div className="flex items-center space-x-1">
                                    <Clock className="h-4 w-4" />
                                    <span>{notebook.duration}</span>
                                </div>
                            </div>
                        </div>

                        <div className="flex items-center space-x-2">
                            <a
                                href={githubUrl}
                                target="_blank"
                                rel="noopener noreferrer"
                                className="btn-primary flex items-center space-x-2"
                            >
                                <Github className="h-4 w-4" />
                                <span>View on GitHub</span>
                            </a>
                        </div>
                    </div>

                    {/* Topics */}
                    <div className="mt-4 pt-4 border-t border-white/10">
                        <div className="flex flex-wrap gap-2">
                            {notebook.topics.map((topic) => (
                                <span key={topic} className="px-3 py-1 text-sm rounded-full bg-white/10 text-gray-300">
                                    {topic}
                                </span>
                            ))}
                        </div>
                    </div>
                </motion.div>

                {/* Notebook Content */}
                <motion.div
                    initial={{ opacity: 0, y: 20 }}
                    animate={{ opacity: 1, y: 0 }}
                    transition={{ duration: 0.6, delay: 0.2 }}
                >
                    <NotebookViewer
                        notebookUrl={notebook.rawUrl}
                        title={notebook.title}
                        githubUrl={githubUrl}
                    />
                </motion.div>

                {/* Navigation */}
                <motion.div
                    initial={{ opacity: 0, y: 20 }}
                    animate={{ opacity: 1, y: 0 }}
                    transition={{ duration: 0.6, delay: 0.4 }}
                    className="mt-12 flex justify-between items-center"
                >
                    <Link
                        href="/notebooks"
                        className="text-gray-400 hover:text-white transition-colors flex items-center space-x-2"
                    >
                        <ArrowLeft className="h-4 w-4" />
                        <span>All Notebooks</span>
                    </Link>
                    <Link
                        href={`/modules/${notebook.moduleId}`}
                        className="text-primary hover:underline flex items-center space-x-2"
                    >
                        <span>More from {notebook.module}</span>
                        <ExternalLink className="h-4 w-4" />
                    </Link>
                </motion.div>
            </div>
        </div>
    );
}
