"use client";

import Link from "next/link";
import { motion } from "framer-motion";
import {
    Brain,
    Sparkles,
    BookOpen,
    Code2,
    Cpu,
    Database,
    GitBranch,
    Layers,
    MessageSquare,
    Rocket,
    Target,
    TrendingUp,
    Zap,
    ArrowRight,
    CheckCircle2,
    Star,
    Users,
    FileCode,
    Trophy,
} from "lucide-react";

const modules = [
    {
        id: "foundations",
        title: "Foundations",
        description: "Python, Mathematics, Data Manipulation & Visualization",
        icon: Code2,
        color: "from-blue-500 to-cyan-500",
        topics: ["Python Essentials", "Linear Algebra", "Probability", "NumPy & Pandas"],
        duration: "4-6 weeks",
    },
    {
        id: "machine-learning",
        title: "Machine Learning",
        description: "Supervised, Unsupervised Learning & Model Evaluation",
        icon: TrendingUp,
        color: "from-green-500 to-emerald-500",
        topics: ["Regression", "Classification", "Clustering", "Cross-Validation"],
        duration: "6-8 weeks",
    },
    {
        id: "deep-learning",
        title: "Deep Learning",
        description: "Neural Networks, CNNs, RNNs & Transformers",
        icon: Layers,
        color: "from-purple-500 to-pink-500",
        topics: ["Neural Networks", "Computer Vision", "Sequence Models", "Attention"],
        duration: "8-10 weeks",
    },
    {
        id: "nlp",
        title: "Natural Language Processing",
        description: "Text Processing, Embeddings & Language Models",
        icon: MessageSquare,
        color: "from-orange-500 to-red-500",
        topics: ["Text Processing", "Word Embeddings", "Transformers", "BERT/GPT"],
        duration: "6-8 weeks",
    },
    {
        id: "generative-ai",
        title: "Generative AI",
        description: "LLMs, Prompt Engineering, RAG & AI Agents",
        icon: Sparkles,
        color: "from-violet-500 to-purple-500",
        topics: ["Large Language Models", "Prompt Engineering", "RAG Systems", "AI Agents"],
        duration: "8-12 weeks",
    },
    {
        id: "advanced",
        title: "Advanced & MLOps",
        description: "Production ML, Deployment & Best Practices",
        icon: Rocket,
        color: "from-rose-500 to-pink-500",
        topics: ["MLOps", "Model Deployment", "Monitoring", "CI/CD for ML"],
        duration: "4-6 weeks",
    },
];

const features = [
    {
        icon: BookOpen,
        title: "Structured Learning Path",
        description: "Follow a carefully designed curriculum from basics to advanced topics",
    },
    {
        icon: FileCode,
        title: "Hands-on Notebooks",
        description: "50+ Jupyter notebooks with practical code examples and exercises",
    },
    {
        icon: Target,
        title: "Real-world Projects",
        description: "Build portfolio-worthy projects at each stage of your journey",
    },
    {
        icon: Zap,
        title: "Latest Technologies",
        description: "Learn cutting-edge tools: LangChain, VannaAI, MindsDB, Claude Code",
    },
];

const stats = [
    { value: "6", label: "Learning Modules" },
    { value: "50+", label: "Jupyter Notebooks" },
    { value: "15+", label: "Projects" },
    { value: "2026", label: "Updated Content" },
];

const latestAdditions = [
    "VannaAI - Text-to-SQL with AI",
    "MindsDB - AI Tables in Databases",
    "Claude Code - AI-Powered Development",
    "Quantization: NF4, INT4, BitNet",
    "MoE Architectures (Mixtral, DBRX)",
    "RAG Systems & AI Agents",
];

export default function HomePage() {
    return (
        <div className="min-h-screen">
            {/* Hero Section */}
            <section className="relative pt-32 pb-20 overflow-hidden">
                {/* Background Effects */}
                <div className="absolute inset-0 hero-gradient" />
                <div className="absolute top-1/4 left-1/4 w-96 h-96 bg-primary/20 rounded-full blur-3xl" />
                <div className="absolute bottom-1/4 right-1/4 w-96 h-96 bg-purple-500/20 rounded-full blur-3xl" />

                <div className="relative max-w-7xl mx-auto px-4 sm:px-6 lg:px-8">
                    <motion.div
                        initial={{ opacity: 0, y: 20 }}
                        animate={{ opacity: 1, y: 0 }}
                        transition={{ duration: 0.6 }}
                        className="text-center"
                    >
                        {/* Badge */}
                        <div className="inline-flex items-center space-x-2 badge-gradient mb-6">
                            <Sparkles className="h-4 w-4" />
                            <span>Updated for 2026 - Latest AI/ML Technologies</span>
                        </div>

                        {/* Main Heading */}
                        <h1 className="text-4xl sm:text-5xl lg:text-7xl font-bold mb-6">
                            Master <span className="gradient-text">AI, ML & GenAI</span>
                            <br />
                            From Zero to Expert
                        </h1>

                        {/* Subheading */}
                        <p className="text-xl text-gray-400 max-w-3xl mx-auto mb-8">
                            A comprehensive, industry-level learning roadmap designed to take you from
                            absolute beginner to advanced AI/ML practitioner with hands-on projects and
                            real-world applications.
                        </p>

                        {/* CTA Buttons */}
                        <div className="flex flex-col sm:flex-row items-center justify-center gap-4 mb-12">
                            <Link href="/roadmap" className="btn-primary text-lg px-8 py-4 flex items-center space-x-2">
                                <BookOpen className="h-5 w-5" />
                                <span>View Complete Roadmap</span>
                                <ArrowRight className="h-5 w-5" />
                            </Link>
                            <Link
                                href="/modules"
                                className="px-8 py-4 rounded-xl border border-white/20 text-white hover:bg-white/10 transition-all text-lg"
                            >
                                Explore Modules
                            </Link>
                        </div>

                        {/* Stats */}
                        <div className="grid grid-cols-2 md:grid-cols-4 gap-6 max-w-3xl mx-auto">
                            {stats.map((stat, index) => (
                                <motion.div
                                    key={stat.label}
                                    initial={{ opacity: 0, y: 20 }}
                                    animate={{ opacity: 1, y: 0 }}
                                    transition={{ duration: 0.6, delay: index * 0.1 }}
                                    className="text-center"
                                >
                                    <div className="text-3xl font-bold gradient-text">{stat.value}</div>
                                    <div className="text-sm text-gray-400">{stat.label}</div>
                                </motion.div>
                            ))}
                        </div>
                    </motion.div>
                </div>
            </section>

            {/* Features Section */}
            <section className="py-20 relative">
                <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8">
                    <div className="text-center mb-12">
                        <h2 className="text-3xl font-bold mb-4">Why This Roadmap?</h2>
                        <p className="text-gray-400 max-w-2xl mx-auto">
                            Built by practitioners, for practitioners. Everything you need to succeed in AI/ML.
                        </p>
                    </div>

                    <div className="grid md:grid-cols-2 lg:grid-cols-4 gap-6">
                        {features.map((feature, index) => (
                            <motion.div
                                key={feature.title}
                                initial={{ opacity: 0, y: 20 }}
                                whileInView={{ opacity: 1, y: 0 }}
                                transition={{ duration: 0.5, delay: index * 0.1 }}
                                viewport={{ once: true }}
                                className="glass-card p-6 card-hover"
                            >
                                <div className="w-12 h-12 rounded-xl bg-primary/20 flex items-center justify-center mb-4">
                                    <feature.icon className="h-6 w-6 text-primary" />
                                </div>
                                <h3 className="font-semibold text-lg mb-2">{feature.title}</h3>
                                <p className="text-gray-400 text-sm">{feature.description}</p>
                            </motion.div>
                        ))}
                    </div>
                </div>
            </section>

            {/* Learning Modules Section */}
            <section className="py-20 relative">
                <div className="absolute inset-0 bg-gradient-to-b from-transparent via-primary/5 to-transparent" />

                <div className="relative max-w-7xl mx-auto px-4 sm:px-6 lg:px-8">
                    <div className="text-center mb-12">
                        <h2 className="text-3xl font-bold mb-4">Complete Learning Modules</h2>
                        <p className="text-gray-400 max-w-2xl mx-auto">
                            Six comprehensive modules covering everything from Python basics to advanced AI agents
                        </p>
                    </div>

                    <div className="grid md:grid-cols-2 lg:grid-cols-3 gap-6">
                        {modules.map((module, index) => (
                            <motion.div
                                key={module.id}
                                initial={{ opacity: 0, y: 20 }}
                                whileInView={{ opacity: 1, y: 0 }}
                                transition={{ duration: 0.5, delay: index * 0.1 }}
                                viewport={{ once: true }}
                            >
                                <Link href={`/modules/${module.id}`}>
                                    <div className="glass-card p-6 card-hover h-full">
                                        <div className={`w-12 h-12 rounded-xl bg-gradient-to-r ${module.color} flex items-center justify-center mb-4`}>
                                            <module.icon className="h-6 w-6 text-white" />
                                        </div>
                                        <h3 className="font-semibold text-xl mb-2">{module.title}</h3>
                                        <p className="text-gray-400 text-sm mb-4">{module.description}</p>

                                        <div className="flex flex-wrap gap-2 mb-4">
                                            {module.topics.map((topic) => (
                                                <span key={topic} className="px-2 py-1 text-xs rounded-full bg-white/10 text-gray-300">
                                                    {topic}
                                                </span>
                                            ))}
                                        </div>

                                        <div className="flex items-center justify-between text-sm">
                                            <span className="text-gray-500">Duration: {module.duration}</span>
                                            <ArrowRight className="h-4 w-4 text-primary" />
                                        </div>
                                    </div>
                                </Link>
                            </motion.div>
                        ))}
                    </div>
                </div>
            </section>

            {/* Latest Additions Section */}
            <section className="py-20">
                <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8">
                    <div className="grid lg:grid-cols-2 gap-12 items-center">
                        <motion.div
                            initial={{ opacity: 0, x: -20 }}
                            whileInView={{ opacity: 1, x: 0 }}
                            transition={{ duration: 0.6 }}
                            viewport={{ once: true }}
                        >
                            <div className="inline-flex items-center space-x-2 badge-gradient mb-4">
                                <Star className="h-4 w-4" />
                                <span>New in 2026</span>
                            </div>
                            <h2 className="text-3xl font-bold mb-4">
                                Stay Ahead with the Latest AI Technologies
                            </h2>
                            <p className="text-gray-400 mb-6">
                                Our roadmap is constantly updated with the newest tools, frameworks, and techniques
                                in the AI/ML ecosystem. Learn what&apos;s being used in production today.
                            </p>

                            <div className="space-y-3">
                                {latestAdditions.map((item, index) => (
                                    <motion.div
                                        key={item}
                                        initial={{ opacity: 0, x: -20 }}
                                        whileInView={{ opacity: 1, x: 0 }}
                                        transition={{ duration: 0.4, delay: index * 0.1 }}
                                        viewport={{ once: true }}
                                        className="flex items-center space-x-3"
                                    >
                                        <CheckCircle2 className="h-5 w-5 text-green-500 flex-shrink-0" />
                                        <span className="text-gray-300">{item}</span>
                                    </motion.div>
                                ))}
                            </div>

                            <Link
                                href="/modules/generative-ai"
                                className="btn-primary mt-8 inline-flex items-center space-x-2"
                            >
                                <span>Explore GenAI Module</span>
                                <ArrowRight className="h-4 w-4" />
                            </Link>
                        </motion.div>

                        <motion.div
                            initial={{ opacity: 0, x: 20 }}
                            whileInView={{ opacity: 1, x: 0 }}
                            transition={{ duration: 0.6 }}
                            viewport={{ once: true }}
                            className="relative"
                        >
                            <div className="glass-card p-8 relative overflow-hidden">
                                <div className="absolute top-0 right-0 w-32 h-32 bg-gradient-to-br from-primary/20 to-purple-500/20 rounded-full blur-2xl" />

                                <div className="relative">
                                    <div className="flex items-center space-x-3 mb-6">
                                        <Brain className="h-8 w-8 text-primary" />
                                        <span className="text-2xl font-bold">GenAI Stack 2026</span>
                                    </div>

                                    <div className="space-y-4">
                                        <div className="flex items-center justify-between p-3 rounded-lg bg-white/5">
                                            <div className="flex items-center space-x-3">
                                                <Database className="h-5 w-5 text-blue-400" />
                                                <span>VannaAI</span>
                                            </div>
                                            <span className="text-xs text-gray-500">Text-to-SQL</span>
                                        </div>

                                        <div className="flex items-center justify-between p-3 rounded-lg bg-white/5">
                                            <div className="flex items-center space-x-3">
                                                <Cpu className="h-5 w-5 text-green-400" />
                                                <span>MindsDB</span>
                                            </div>
                                            <span className="text-xs text-gray-500">AI Tables</span>
                                        </div>

                                        <div className="flex items-center justify-between p-3 rounded-lg bg-white/5">
                                            <div className="flex items-center space-x-3">
                                                <Code2 className="h-5 w-5 text-purple-400" />
                                                <span>Claude Code</span>
                                            </div>
                                            <span className="text-xs text-gray-500">AI Dev Agent</span>
                                        </div>

                                        <div className="flex items-center justify-between p-3 rounded-lg bg-white/5">
                                            <div className="flex items-center space-x-3">
                                                <GitBranch className="h-5 w-5 text-orange-400" />
                                                <span>LangChain</span>
                                            </div>
                                            <span className="text-xs text-gray-500">LLM Framework</span>
                                        </div>
                                    </div>
                                </div>
                            </div>
                        </motion.div>
                    </div>
                </div>
            </section>

            {/* CTA Section */}
            <section className="py-20">
                <div className="max-w-4xl mx-auto px-4 sm:px-6 lg:px-8">
                    <motion.div
                        initial={{ opacity: 0, y: 20 }}
                        whileInView={{ opacity: 1, y: 0 }}
                        transition={{ duration: 0.6 }}
                        viewport={{ once: true }}
                        className="glass-card p-12 text-center relative overflow-hidden"
                    >
                        <div className="absolute inset-0 bg-gradient-to-r from-primary/10 via-purple-500/10 to-pink-500/10" />

                        <div className="relative">
                            <Trophy className="h-16 w-16 text-yellow-500 mx-auto mb-6" />
                            <h2 className="text-3xl font-bold mb-4">
                                Ready to Start Your AI Journey?
                            </h2>
                            <p className="text-gray-400 max-w-xl mx-auto mb-8">
                                Join thousands of learners who are mastering AI, Machine Learning, and
                                Generative AI with our comprehensive roadmap.
                            </p>

                            <div className="flex flex-col sm:flex-row items-center justify-center gap-4">
                                <Link href="/roadmap" className="btn-primary text-lg px-8 py-4 flex items-center space-x-2">
                                    <Rocket className="h-5 w-5" />
                                    <span>Start Learning Now</span>
                                </Link>
                                <a
                                    href="https://github.com/Balaji91221/ai-ml-genai-roadmap"
                                    target="_blank"
                                    rel="noopener noreferrer"
                                    className="px-8 py-4 rounded-xl border border-white/20 text-white hover:bg-white/10 transition-all text-lg flex items-center space-x-2"
                                >
                                    <Star className="h-5 w-5" />
                                    <span>Star on GitHub</span>
                                </a>
                            </div>
                        </div>
                    </motion.div>
                </div>
            </section>
        </div>
    );
}
