"use client";

import Link from "next/link";
import { motion } from "framer-motion";
import {
    ArrowLeft,
    ArrowRight,
    BookOpen,
    Brain,
    CheckCircle2,
    Clock,
    Code2,
    Cpu,
    Database,
    ExternalLink,
    FileCode,
    GitBranch,
    Play,
    Sparkles,
    Star,
    Zap,
} from "lucide-react";

const generativeAIContent = {
    title: "Generative AI",
    subtitle: "LLMs, RAG Systems & AI Agents",
    description: "Master cutting-edge Generative AI technologies including large language models, prompt engineering, retrieval-augmented generation, and autonomous AI agents.",
    color: "from-violet-500 to-purple-500",
    icon: Sparkles,
    duration: "8-12 weeks",
    notebooks: 12,
    prerequisites: ["Deep Learning basics", "Transformer architecture", "Python proficiency"],

    sections: [
        {
            id: "transformer-deep-dive",
            title: "Transformer Deep Dive",
            description: "Master the architecture that powers modern AI",
            topics: [
                "Self-Attention Mechanism",
                "Multi-Head Attention",
                "Positional Encoding",
                "Feed-Forward Networks",
                "Layer Normalization",
                "Scaling Laws",
            ],
            notebooks: [
                { name: "Transformer Architecture from Scratch", file: "01_transformer_architecture.ipynb" },
            ],
        },
        {
            id: "large-language-models",
            title: "Large Language Models",
            description: "Understand and work with state-of-the-art LLMs",
            topics: [
                "GPT-4 / GPT-4o Architecture",
                "Claude 3 & Claude Code",
                "Llama 3 & Llama 3.1",
                "Mixtral (MoE Architecture)",
                "Quantization (NF4, INT4, BitNet)",
                "Model Loading & Inference",
            ],
            notebooks: [
                { name: "Working with LLMs", file: "01_working_with_llms.ipynb" },
                { name: "Model Quantization", file: "02_quantization.ipynb" },
                { name: "Latest OSS Experiments 2026", file: "06_latest_oss_experiments.ipynb", featured: true },
            ],
        },
        {
            id: "prompt-engineering",
            title: "Prompt Engineering",
            description: "Master the art of communicating with AI models",
            topics: [
                "Zero-shot Prompting",
                "Few-shot Learning",
                "Chain-of-Thought (CoT)",
                "Tree-of-Thought (ToT)",
                "ReAct Prompting",
                "Prompt Templates & Optimization",
            ],
            notebooks: [
                { name: "Prompt Engineering Masterclass", file: "01_prompt_engineering.ipynb" },
                { name: "Advanced Prompting Techniques", file: "02_advanced_prompting.ipynb" },
            ],
        },
        {
            id: "fine-tuning",
            title: "Fine-tuning LLMs",
            description: "Customize models for your specific use cases",
            topics: [
                "LoRA (Low-Rank Adaptation)",
                "QLoRA (Quantized LoRA)",
                "PEFT (Parameter-Efficient Fine-Tuning)",
                "RLHF (Reinforcement Learning from Human Feedback)",
                "DPO (Direct Preference Optimization)",
                "Training Infrastructure",
            ],
            notebooks: [
                { name: "LoRA Fine-tuning", file: "01_lora_finetuning.ipynb" },
                { name: "QLoRA with 4-bit Quantization", file: "02_qlora.ipynb" },
            ],
        },
        {
            id: "rag-systems",
            title: "RAG Systems",
            description: "Build retrieval-augmented generation pipelines",
            topics: [
                "Vector Databases (Pinecone, Weaviate, Chroma)",
                "Embedding Models",
                "Document Chunking Strategies",
                "Retrieval Algorithms",
                "LangChain Framework",
                "LlamaIndex",
            ],
            notebooks: [
                { name: "Building RAG from Scratch", file: "01_rag_basics.ipynb" },
                { name: "Advanced RAG Techniques", file: "02_advanced_rag.ipynb" },
            ],
        },
        {
            id: "ai-agents",
            title: "AI Agents",
            description: "Create autonomous AI systems that can use tools",
            topics: [
                "ReAct Agents",
                "Tool Use & Function Calling",
                "Planning & Reasoning",
                "Memory Systems",
                "VannaAI (Text-to-SQL)",
                "MindsDB (AI Tables)",
                "Claude Code (AI Development)",
            ],
            notebooks: [
                { name: "Building AI Agents", file: "01_ai_agents.ipynb" },
                { name: "VannaAI Text-to-SQL", file: "02_vannai_text_to_sql.ipynb" },
            ],
        },
    ],

    latestTools: [
        {
            name: "VannaAI",
            description: "Open-source Python library that converts natural language to SQL queries using LLMs",
            category: "Text-to-SQL",
            icon: Database,
            link: "https://vanna.ai",
        },
        {
            name: "MindsDB",
            description: "Add AI capabilities directly to your database with AI Tables",
            category: "AI Tables",
            icon: Cpu,
            link: "https://mindsdb.com",
        },
        {
            name: "Claude Code",
            description: "Anthropic's agentic coding tool that lives in your terminal",
            category: "AI Development",
            icon: Code2,
            link: "https://anthropic.com",
        },
        {
            name: "LangChain",
            description: "Framework for developing LLM-powered applications",
            category: "LLM Framework",
            icon: GitBranch,
            link: "https://langchain.com",
        },
    ],

    outcomes: [
        "Understand LLM architecture and training at a deep level",
        "Master advanced prompt engineering techniques",
        "Build production-ready RAG systems",
        "Fine-tune models using LoRA and QLoRA",
        "Create autonomous AI agents with tool use",
        "Deploy and optimize LLM applications",
    ],
};

export default function GenerativeAIModulePage() {
    return (
        <div className="min-h-screen pt-24 pb-16">
            <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8">
                {/* Breadcrumb */}
                <Link
                    href="/modules"
                    className="inline-flex items-center space-x-2 text-gray-400 hover:text-white mb-8 transition-colors"
                >
                    <ArrowLeft className="h-4 w-4" />
                    <span>Back to Modules</span>
                </Link>

                {/* Header */}
                <motion.div
                    initial={{ opacity: 0, y: 20 }}
                    animate={{ opacity: 1, y: 0 }}
                    transition={{ duration: 0.6 }}
                    className="mb-12"
                >
                    <div className="flex items-start gap-6 mb-6">
                        <div className={`w-20 h-20 rounded-2xl bg-gradient-to-r ${generativeAIContent.color} flex items-center justify-center flex-shrink-0`}>
                            <generativeAIContent.icon className="h-10 w-10 text-white" />
                        </div>
                        <div>
                            <span className="text-sm text-gray-500">{generativeAIContent.subtitle}</span>
                            <h1 className="text-4xl font-bold mb-2">{generativeAIContent.title}</h1>
                            <p className="text-gray-400 max-w-2xl">{generativeAIContent.description}</p>
                        </div>
                    </div>

                    {/* Meta */}
                    <div className="flex flex-wrap gap-6 mb-6">
                        <div className="flex items-center space-x-2 text-gray-400">
                            <Clock className="h-5 w-5" />
                            <span>{generativeAIContent.duration}</span>
                        </div>
                        <div className="flex items-center space-x-2 text-gray-400">
                            <FileCode className="h-5 w-5" />
                            <span>{generativeAIContent.notebooks} Notebooks</span>
                        </div>
                    </div>

                    {/* Prerequisites */}
                    <div className="glass-card p-4 inline-block">
                        <span className="text-sm text-gray-400 mr-3">Prerequisites:</span>
                        {generativeAIContent.prerequisites.map((prereq, i) => (
                            <span key={prereq} className="text-sm">
                                <span className="text-white">{prereq}</span>
                                {i < generativeAIContent.prerequisites.length - 1 && <span className="text-gray-600 mx-2">•</span>}
                            </span>
                        ))}
                    </div>
                </motion.div>

                <div className="grid lg:grid-cols-3 gap-8">
                    {/* Main Content */}
                    <div className="lg:col-span-2 space-y-8">
                        {/* Sections */}
                        {generativeAIContent.sections.map((section, index) => (
                            <motion.div
                                key={section.id}
                                initial={{ opacity: 0, y: 20 }}
                                whileInView={{ opacity: 1, y: 0 }}
                                transition={{ duration: 0.5, delay: index * 0.1 }}
                                viewport={{ once: true }}
                                className="glass-card p-6"
                            >
                                <div className="flex items-start justify-between mb-4">
                                    <div>
                                        <span className="text-sm text-primary">Section {index + 1}</span>
                                        <h2 className="text-xl font-bold">{section.title}</h2>
                                        <p className="text-sm text-gray-400">{section.description}</p>
                                    </div>
                                </div>

                                {/* Topics */}
                                <div className="mb-4">
                                    <h4 className="text-sm font-medium text-gray-400 mb-2">Topics Covered</h4>
                                    <div className="flex flex-wrap gap-2">
                                        {section.topics.map((topic) => (
                                            <span key={topic} className="px-2 py-1 text-xs rounded-full bg-white/10 text-gray-300">
                                                {topic}
                                            </span>
                                        ))}
                                    </div>
                                </div>

                                {/* Notebooks */}
                                <div>
                                    <h4 className="text-sm font-medium text-gray-400 mb-2">Notebooks</h4>
                                    <div className="space-y-2">
                                        {section.notebooks.map((notebook) => (
                                            <div
                                                key={notebook.file}
                                                className={`flex items-center justify-between p-3 rounded-lg bg-white/5 hover:bg-white/10 transition-colors ${notebook.featured ? "ring-1 ring-primary/50" : ""}`}
                                            >
                                                <div className="flex items-center space-x-3">
                                                    <FileCode className="h-5 w-5 text-primary" />
                                                    <span className="text-sm">{notebook.name}</span>
                                                    {notebook.featured && (
                                                        <span className="px-2 py-0.5 text-xs rounded-full bg-primary/20 text-primary">
                                                            New
                                                        </span>
                                                    )}
                                                </div>
                                                <Play className="h-4 w-4 text-gray-500" />
                                            </div>
                                        ))}
                                    </div>
                                </div>
                            </motion.div>
                        ))}
                    </div>

                    {/* Sidebar */}
                    <div className="space-y-6">
                        {/* Latest Tools */}
                        <motion.div
                            initial={{ opacity: 0, x: 20 }}
                            animate={{ opacity: 1, x: 0 }}
                            transition={{ duration: 0.6 }}
                            className="glass-card p-6"
                        >
                            <div className="flex items-center space-x-2 mb-4">
                                <Zap className="h-5 w-5 text-yellow-500" />
                                <h3 className="font-semibold">Latest Tools (2026)</h3>
                            </div>

                            <div className="space-y-3">
                                {generativeAIContent.latestTools.map((tool) => (
                                    <a
                                        key={tool.name}
                                        href={tool.link}
                                        target="_blank"
                                        rel="noopener noreferrer"
                                        className="block p-3 rounded-lg bg-white/5 hover:bg-white/10 transition-colors group"
                                    >
                                        <div className="flex items-center justify-between mb-1">
                                            <div className="flex items-center space-x-2">
                                                <tool.icon className="h-4 w-4 text-primary" />
                                                <span className="font-medium group-hover:text-primary transition-colors">{tool.name}</span>
                                            </div>
                                            <ExternalLink className="h-3 w-3 text-gray-500" />
                                        </div>
                                        <p className="text-xs text-gray-500">{tool.description}</p>
                                    </a>
                                ))}
                            </div>
                        </motion.div>

                        {/* Learning Outcomes */}
                        <motion.div
                            initial={{ opacity: 0, x: 20 }}
                            animate={{ opacity: 1, x: 0 }}
                            transition={{ duration: 0.6, delay: 0.1 }}
                            className="glass-card p-6"
                        >
                            <div className="flex items-center space-x-2 mb-4">
                                <Star className="h-5 w-5 text-yellow-500" />
                                <h3 className="font-semibold">Learning Outcomes</h3>
                            </div>

                            <ul className="space-y-3">
                                {generativeAIContent.outcomes.map((outcome) => (
                                    <li key={outcome} className="flex items-start space-x-2 text-sm">
                                        <CheckCircle2 className="h-4 w-4 text-green-500 mt-0.5 flex-shrink-0" />
                                        <span className="text-gray-300">{outcome}</span>
                                    </li>
                                ))}
                            </ul>
                        </motion.div>

                        {/* Start Learning CTA */}
                        <motion.div
                            initial={{ opacity: 0, x: 20 }}
                            animate={{ opacity: 1, x: 0 }}
                            transition={{ duration: 0.6, delay: 0.2 }}
                            className="glass-card p-6 text-center"
                        >
                            <Brain className="h-12 w-12 text-primary mx-auto mb-4" />
                            <h3 className="font-semibold mb-2">Ready to Master GenAI?</h3>
                            <p className="text-sm text-gray-400 mb-4">
                                Start with the transformer deep dive and progress through all sections.
                            </p>
                            <Link href="/notebooks" className="btn-primary w-full flex items-center justify-center space-x-2">
                                <BookOpen className="h-4 w-4" />
                                <span>Start Learning</span>
                            </Link>
                        </motion.div>
                    </div>
                </div>
            </div>
        </div>
    );
}
