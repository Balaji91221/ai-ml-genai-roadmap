"use client";

import Link from "next/link";
import { motion } from "framer-motion";
import {
    ArrowRight,
    BookMarked,
    BookOpen,
    CheckCircle2,
    Code2,
    Copy,
    Download,
    ExternalLink,
    FileCode,
    FileText,
    Github,
    Lightbulb,
    List,
    MessageSquare,
    Settings,
    Sparkles,
    Terminal,
} from "lucide-react";
import { useState } from "react";

const cheatsheets = [
    {
        id: "python-ml",
        title: "Python ML Cheatsheet",
        description: "Quick reference for NumPy, Pandas, Scikit-learn, and common ML operations",
        path: "resources/cheatsheets/python-ml-cheatsheet.md",
        icon: Code2,
        topics: ["NumPy", "Pandas", "Scikit-learn", "Data Preprocessing"],
    },
    {
        id: "llm-prompting",
        title: "LLM Prompting Cheatsheet",
        description: "Comprehensive guide to prompt engineering techniques and best practices",
        path: "resources/cheatsheets/llm-prompting-cheatsheet.md",
        icon: MessageSquare,
        topics: ["Zero-shot", "Few-shot", "Chain-of-Thought", "ReAct"],
    },
];

const readingList = [
    {
        category: "Foundational Papers",
        items: [
            { title: "Attention Is All You Need", authors: "Vaswani et al.", year: 2017, link: "https://arxiv.org/abs/1706.03762" },
            { title: "BERT: Pre-training of Deep Bidirectional Transformers", authors: "Devlin et al.", year: 2018, link: "https://arxiv.org/abs/1810.04805" },
            { title: "Language Models are Few-Shot Learners (GPT-3)", authors: "Brown et al.", year: 2020, link: "https://arxiv.org/abs/2005.14165" },
        ],
    },
    {
        category: "Recent Advances (2024-2026)",
        items: [
            { title: "Llama 2: Open Foundation Models", authors: "Touvron et al.", year: 2023, link: "https://arxiv.org/abs/2307.09288" },
            { title: "Mixtral of Experts", authors: "Mistral AI", year: 2024, link: "https://arxiv.org/abs/2401.04088" },
            { title: "LoRA: Low-Rank Adaptation of LLMs", authors: "Hu et al.", year: 2021, link: "https://arxiv.org/abs/2106.09685" },
        ],
    },
];

const bestPractices = [
    {
        category: "Model Training",
        practices: [
            "Always split data into train/validation/test sets",
            "Use early stopping to prevent overfitting",
            "Monitor both training and validation metrics",
            "Implement proper random seed for reproducibility",
        ],
    },
    {
        category: "Prompt Engineering",
        practices: [
            "Be specific and provide context",
            "Use examples (few-shot) for complex tasks",
            "Break down complex tasks into steps",
            "Iterate and refine based on outputs",
        ],
    },
    {
        category: "Production Deployment",
        practices: [
            "Use quantization for efficient inference",
            "Implement proper error handling and fallbacks",
            "Monitor for data and model drift",
            "Version control your models and data",
        ],
    },
];

const setupSteps = [
    {
        step: 1,
        title: "Clone Repository",
        command: "git clone https://github.com/Balaji91221/ai-ml-genai-roadmap.git",
        description: "Clone the complete learning repository to your local machine",
    },
    {
        step: 2,
        title: "Create Virtual Environment",
        command: "python -m venv venv && source venv/bin/activate",
        description: "Create and activate a Python virtual environment",
    },
    {
        step: 3,
        title: "Install Dependencies",
        command: "pip install -r requirements.txt",
        description: "Install all required Python packages",
    },
    {
        step: 4,
        title: "Launch Jupyter",
        command: "jupyter notebook",
        description: "Start Jupyter Notebook and begin learning!",
    },
];

export default function ResourcesPage() {
    const [copiedCommand, setCopiedCommand] = useState<string | null>(null);

    const copyCommand = (command: string) => {
        navigator.clipboard.writeText(command);
        setCopiedCommand(command);
        setTimeout(() => setCopiedCommand(null), 2000);
    };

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
                        <BookMarked className="h-4 w-4" />
                        <span>Learning Resources</span>
                    </div>
                    <h1 className="text-4xl sm:text-5xl font-bold mb-4">
                        <span className="gradient-text">Resources</span> & References
                    </h1>
                    <p className="text-xl text-gray-400 max-w-3xl mx-auto">
                        Cheatsheets, reading lists, best practices, and setup guides to accelerate your learning journey.
                    </p>
                </motion.div>

                {/* Setup Guide */}
                <section id="setup" className="mb-16">
                    <motion.div
                        initial={{ opacity: 0, y: 20 }}
                        whileInView={{ opacity: 1, y: 0 }}
                        transition={{ duration: 0.5 }}
                        viewport={{ once: true }}
                    >
                        <div className="flex items-center space-x-3 mb-6">
                            <div className="w-10 h-10 rounded-lg bg-green-500/20 flex items-center justify-center">
                                <Settings className="h-5 w-5 text-green-400" />
                            </div>
                            <h2 className="text-2xl font-bold">Quick Setup Guide</h2>
                        </div>

                        <div className="glass-card p-6">
                            <div className="grid md:grid-cols-2 gap-4">
                                {setupSteps.map((step, index) => (
                                    <motion.div
                                        key={step.step}
                                        initial={{ opacity: 0, x: -20 }}
                                        whileInView={{ opacity: 1, x: 0 }}
                                        transition={{ duration: 0.4, delay: index * 0.1 }}
                                        viewport={{ once: true }}
                                        className="p-4 rounded-lg bg-white/5"
                                    >
                                        <div className="flex items-center space-x-3 mb-2">
                                            <span className="w-8 h-8 rounded-full bg-primary/20 flex items-center justify-center text-primary font-bold">
                                                {step.step}
                                            </span>
                                            <h3 className="font-semibold">{step.title}</h3>
                                        </div>
                                        <p className="text-sm text-gray-400 mb-3">{step.description}</p>
                                        <div className="flex items-center justify-between p-3 rounded-lg bg-black/40 font-mono text-sm">
                                            <code className="text-green-400 truncate">{step.command}</code>
                                            <button
                                                onClick={() => copyCommand(step.command)}
                                                className="ml-2 p-1 rounded hover:bg-white/10 transition-colors flex-shrink-0"
                                            >
                                                {copiedCommand === step.command ? (
                                                    <CheckCircle2 className="h-4 w-4 text-green-400" />
                                                ) : (
                                                    <Copy className="h-4 w-4 text-gray-400" />
                                                )}
                                            </button>
                                        </div>
                                    </motion.div>
                                ))}
                            </div>
                        </div>
                    </motion.div>
                </section>

                {/* Cheatsheets */}
                <section id="cheatsheets" className="mb-16">
                    <motion.div
                        initial={{ opacity: 0, y: 20 }}
                        whileInView={{ opacity: 1, y: 0 }}
                        transition={{ duration: 0.5 }}
                        viewport={{ once: true }}
                    >
                        <div className="flex items-center space-x-3 mb-6">
                            <div className="w-10 h-10 rounded-lg bg-blue-500/20 flex items-center justify-center">
                                <FileCode className="h-5 w-5 text-blue-400" />
                            </div>
                            <h2 className="text-2xl font-bold">Cheatsheets</h2>
                        </div>

                        <div className="grid md:grid-cols-2 gap-6">
                            {cheatsheets.map((sheet, index) => (
                                <motion.div
                                    key={sheet.id}
                                    initial={{ opacity: 0, y: 20 }}
                                    whileInView={{ opacity: 1, y: 0 }}
                                    transition={{ duration: 0.4, delay: index * 0.1 }}
                                    viewport={{ once: true }}
                                >
                                    <div className="glass-card p-6 h-full">
                                        <div className="flex items-start space-x-4">
                                            <div className="w-12 h-12 rounded-lg bg-primary/20 flex items-center justify-center flex-shrink-0">
                                                <sheet.icon className="h-6 w-6 text-primary" />
                                            </div>
                                            <div className="flex-1">
                                                <h3 className="font-semibold text-lg mb-2">{sheet.title}</h3>
                                                <p className="text-sm text-gray-400 mb-4">{sheet.description}</p>
                                                <div className="flex flex-wrap gap-2 mb-4">
                                                    {sheet.topics.map((topic) => (
                                                        <span key={topic} className="px-2 py-1 text-xs rounded-full bg-white/10 text-gray-300">
                                                            {topic}
                                                        </span>
                                                    ))}
                                                </div>
                                                <a
                                                    href={`https://github.com/kelavathbalaji/ai-ml-genai-roadmap/blob/main/${sheet.path}`}
                                                    target="_blank"
                                                    rel="noopener noreferrer"
                                                    className="text-primary text-sm hover:underline flex items-center space-x-1"
                                                >
                                                    <span>View Cheatsheet</span>
                                                    <ExternalLink className="h-3 w-3" />
                                                </a>
                                            </div>
                                        </div>
                                    </div>
                                </motion.div>
                            ))}
                        </div>
                    </motion.div>
                </section>

                {/* Reading List */}
                <section id="reading-list" className="mb-16">
                    <motion.div
                        initial={{ opacity: 0, y: 20 }}
                        whileInView={{ opacity: 1, y: 0 }}
                        transition={{ duration: 0.5 }}
                        viewport={{ once: true }}
                    >
                        <div className="flex items-center space-x-3 mb-6">
                            <div className="w-10 h-10 rounded-lg bg-purple-500/20 flex items-center justify-center">
                                <BookOpen className="h-5 w-5 text-purple-400" />
                            </div>
                            <h2 className="text-2xl font-bold">Reading List</h2>
                        </div>

                        <div className="space-y-6">
                            {readingList.map((section, index) => (
                                <motion.div
                                    key={section.category}
                                    initial={{ opacity: 0, y: 20 }}
                                    whileInView={{ opacity: 1, y: 0 }}
                                    transition={{ duration: 0.4, delay: index * 0.1 }}
                                    viewport={{ once: true }}
                                    className="glass-card p-6"
                                >
                                    <h3 className="font-semibold text-lg mb-4">{section.category}</h3>
                                    <div className="space-y-3">
                                        {section.items.map((paper) => (
                                            <a
                                                key={paper.title}
                                                href={paper.link}
                                                target="_blank"
                                                rel="noopener noreferrer"
                                                className="flex items-start justify-between p-3 rounded-lg bg-white/5 hover:bg-white/10 transition-colors group"
                                            >
                                                <div>
                                                    <h4 className="font-medium group-hover:text-primary transition-colors">
                                                        {paper.title}
                                                    </h4>
                                                    <p className="text-sm text-gray-500">
                                                        {paper.authors} • {paper.year}
                                                    </p>
                                                </div>
                                                <ExternalLink className="h-4 w-4 text-gray-500 group-hover:text-primary transition-colors flex-shrink-0" />
                                            </a>
                                        ))}
                                    </div>
                                </motion.div>
                            ))}
                        </div>
                    </motion.div>
                </section>

                {/* Best Practices */}
                <section id="best-practices" className="mb-16">
                    <motion.div
                        initial={{ opacity: 0, y: 20 }}
                        whileInView={{ opacity: 1, y: 0 }}
                        transition={{ duration: 0.5 }}
                        viewport={{ once: true }}
                    >
                        <div className="flex items-center space-x-3 mb-6">
                            <div className="w-10 h-10 rounded-lg bg-yellow-500/20 flex items-center justify-center">
                                <Lightbulb className="h-5 w-5 text-yellow-400" />
                            </div>
                            <h2 className="text-2xl font-bold">Best Practices</h2>
                        </div>

                        <div className="grid md:grid-cols-3 gap-6">
                            {bestPractices.map((section, index) => (
                                <motion.div
                                    key={section.category}
                                    initial={{ opacity: 0, y: 20 }}
                                    whileInView={{ opacity: 1, y: 0 }}
                                    transition={{ duration: 0.4, delay: index * 0.1 }}
                                    viewport={{ once: true }}
                                    className="glass-card p-6"
                                >
                                    <h3 className="font-semibold text-lg mb-4">{section.category}</h3>
                                    <ul className="space-y-3">
                                        {section.practices.map((practice) => (
                                            <li key={practice} className="flex items-start space-x-2 text-sm">
                                                <CheckCircle2 className="h-4 w-4 text-green-500 mt-0.5 flex-shrink-0" />
                                                <span className="text-gray-300">{practice}</span>
                                            </li>
                                        ))}
                                    </ul>
                                </motion.div>
                            ))}
                        </div>
                    </motion.div>
                </section>

                {/* GitHub CTA */}
                <motion.div
                    initial={{ opacity: 0, y: 20 }}
                    whileInView={{ opacity: 1, y: 0 }}
                    transition={{ duration: 0.6 }}
                    viewport={{ once: true }}
                >
                    <div className="glass-card p-8 text-center">
                        <Github className="h-12 w-12 text-white mx-auto mb-4" />
                        <h3 className="text-2xl font-bold mb-2">Full Repository on GitHub</h3>
                        <p className="text-gray-400 max-w-xl mx-auto mb-6">
                            All resources, notebooks, and projects are available in our open-source repository.
                            Star us on GitHub to support the project!
                        </p>
                        <div className="flex flex-col sm:flex-row items-center justify-center gap-4">
                            <a
                                href="https://github.com/Balaji91221/ai-ml-genai-roadmap"
                                target="_blank"
                                rel="noopener noreferrer"
                                className="btn-primary flex items-center space-x-2"
                            >
                                <Github className="h-5 w-5" />
                                <span>View on GitHub</span>
                            </a>
                            <a
                                href="https://github.com/Balaji91221/ai-ml-genai-roadmap/archive/refs/heads/main.zip"
                                className="px-6 py-3 rounded-xl border border-white/20 text-white hover:bg-white/10 transition-all flex items-center space-x-2"
                            >
                                <Download className="h-5 w-5" />
                                <span>Download ZIP</span>
                            </a>
                        </div>
                    </div>
                </motion.div>
            </div>
        </div>
    );
}
