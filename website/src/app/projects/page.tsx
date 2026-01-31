"use client";

import Link from "next/link";
import { motion } from "framer-motion";
import {
    ArrowRight,
    BookOpen,
    Code2,
    ExternalLink,
    FileCode,
    FolderOpen,
    Github,
    Rocket,
    Star,
    Trophy,
    Users,
} from "lucide-react";

const projects = [
    {
        id: "house-price-prediction",
        title: "House Price Prediction",
        description: "Build a complete ML pipeline to predict house prices using regression techniques",
        level: "Beginner",
        category: "Machine Learning",
        skills: ["Linear Regression", "Feature Engineering", "Scikit-learn", "EDA"],
        path: "projects/beginner/02-house-price-prediction",
        duration: "1-2 weeks",
        difficulty: 2,
    },
    {
        id: "rag-chatbot",
        title: "RAG Chatbot",
        description: "Build a production-ready RAG chatbot with vector databases and LangChain",
        level: "Advanced",
        category: "Generative AI",
        skills: ["LangChain", "Vector DB", "Embeddings", "LLMs", "FastAPI"],
        path: "projects/advanced/01-rag-chatbot",
        duration: "3-4 weeks",
        difficulty: 5,
        featured: true,
    },
    {
        id: "sentiment-analysis",
        title: "Sentiment Analysis API",
        description: "Create a sentiment analysis API using transformers and FastAPI",
        level: "Intermediate",
        category: "NLP",
        skills: ["Transformers", "BERT", "FastAPI", "Docker"],
        path: "projects/intermediate/sentiment-api",
        duration: "2-3 weeks",
        difficulty: 3,
    },
    {
        id: "image-classifier",
        title: "Image Classification App",
        description: "Build an image classification app with CNNs and Streamlit",
        level: "Intermediate",
        category: "Deep Learning",
        skills: ["CNN", "Transfer Learning", "PyTorch", "Streamlit"],
        path: "projects/intermediate/image-classifier",
        duration: "2 weeks",
        difficulty: 3,
    },
    {
        id: "text-to-sql",
        title: "Text-to-SQL Assistant",
        description: "Create a natural language to SQL query assistant using VannaAI",
        level: "Advanced",
        category: "Generative AI",
        skills: ["VannaAI", "SQL", "LLMs", "Database"],
        path: "projects/advanced/text-to-sql",
        duration: "2-3 weeks",
        difficulty: 4,
        featured: true,
    },
    {
        id: "recommendation-system",
        title: "Movie Recommendation System",
        description: "Build a collaborative filtering recommendation system",
        level: "Intermediate",
        category: "Machine Learning",
        skills: ["Collaborative Filtering", "Matrix Factorization", "Pandas"],
        path: "projects/intermediate/recommendation",
        duration: "2 weeks",
        difficulty: 3,
    },
];

const levelColors: Record<string, string> = {
    Beginner: "bg-green-500/20 text-green-400 border-green-500/30",
    Intermediate: "bg-yellow-500/20 text-yellow-400 border-yellow-500/30",
    Advanced: "bg-red-500/20 text-red-400 border-red-500/30",
};

const categoryColors: Record<string, string> = {
    "Machine Learning": "from-green-500 to-emerald-500",
    "Deep Learning": "from-purple-500 to-pink-500",
    "NLP": "from-orange-500 to-red-500",
    "Generative AI": "from-violet-500 to-purple-500",
};

export default function ProjectsPage() {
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
                        <Trophy className="h-4 w-4" />
                        <span>Build Your Portfolio</span>
                    </div>
                    <h1 className="text-4xl sm:text-5xl font-bold mb-4">
                        Hands-on <span className="gradient-text">Projects</span>
                    </h1>
                    <p className="text-xl text-gray-400 max-w-3xl mx-auto">
                        Apply your knowledge with real-world projects. Build portfolio-worthy applications
                        that demonstrate your AI/ML skills to potential employers.
                    </p>
                </motion.div>

                {/* Featured Projects */}
                <div className="mb-12">
                    <h2 className="text-2xl font-bold mb-6 flex items-center space-x-2">
                        <Star className="h-6 w-6 text-yellow-500" />
                        <span>Featured Projects</span>
                    </h2>
                    <div className="grid md:grid-cols-2 gap-6">
                        {projects.filter(p => p.featured).map((project, index) => (
                            <motion.div
                                key={project.id}
                                initial={{ opacity: 0, y: 20 }}
                                animate={{ opacity: 1, y: 0 }}
                                transition={{ duration: 0.5, delay: index * 0.1 }}
                            >
                                <div className="glass-card h-full overflow-hidden ring-2 ring-primary/30">
                                    <div className={`h-2 bg-gradient-to-r ${categoryColors[project.category]}`} />
                                    <div className="p-6">
                                        <div className="flex items-start justify-between mb-4">
                                            <div>
                                                <span className="text-sm text-primary">{project.category}</span>
                                                <h3 className="text-xl font-bold">{project.title}</h3>
                                            </div>
                                            <span className={`px-3 py-1 rounded-full text-xs font-medium border ${levelColors[project.level]}`}>
                                                {project.level}
                                            </span>
                                        </div>

                                        <p className="text-gray-400 mb-4">{project.description}</p>

                                        {/* Skills */}
                                        <div className="flex flex-wrap gap-2 mb-4">
                                            {project.skills.map((skill) => (
                                                <span key={skill} className="px-2 py-1 text-xs rounded-full bg-white/10 text-gray-300">
                                                    {skill}
                                                </span>
                                            ))}
                                        </div>

                                        {/* Difficulty */}
                                        <div className="flex items-center space-x-2 mb-4">
                                            <span className="text-sm text-gray-500">Difficulty:</span>
                                            <div className="flex space-x-1">
                                                {[1, 2, 3, 4, 5].map((level) => (
                                                    <div
                                                        key={level}
                                                        className={`w-3 h-3 rounded-full ${level <= project.difficulty ? "bg-primary" : "bg-white/20"
                                                            }`}
                                                    />
                                                ))}
                                            </div>
                                        </div>

                                        {/* Footer */}
                                        <div className="flex items-center justify-between pt-4 border-t border-white/10">
                                            <span className="text-sm text-gray-500">{project.duration}</span>
                                            <a
                                                href={`https://github.com/Balaji91221/ai-ml-genai-roadmap/tree/main/${project.path}`}
                                                target="_blank"
                                                rel="noopener noreferrer"
                                                className="btn-primary text-sm flex items-center space-x-2"
                                            >
                                                <span>View Project</span>
                                                <ArrowRight className="h-4 w-4" />
                                            </a>
                                        </div>
                                    </div>
                                </div>
                            </motion.div>
                        ))}
                    </div>
                </div>

                {/* All Projects */}
                <div>
                    <h2 className="text-2xl font-bold mb-6 flex items-center space-x-2">
                        <FolderOpen className="h-6 w-6 text-gray-400" />
                        <span>All Projects</span>
                    </h2>
                    <div className="grid md:grid-cols-2 lg:grid-cols-3 gap-6">
                        {projects.filter(p => !p.featured).map((project, index) => (
                            <motion.div
                                key={project.id}
                                initial={{ opacity: 0, y: 20 }}
                                whileInView={{ opacity: 1, y: 0 }}
                                transition={{ duration: 0.5, delay: index * 0.1 }}
                                viewport={{ once: true }}
                            >
                                <div className="glass-card h-full flex flex-col">
                                    <div className={`h-1.5 bg-gradient-to-r ${categoryColors[project.category]}`} />
                                    <div className="p-5 flex-1 flex flex-col">
                                        <div className="flex items-start justify-between mb-3">
                                            <span className="text-sm text-gray-500">{project.category}</span>
                                            <span className={`px-2 py-0.5 rounded-full text-xs font-medium ${levelColors[project.level]}`}>
                                                {project.level}
                                            </span>
                                        </div>

                                        <h3 className="font-semibold text-lg mb-2">{project.title}</h3>
                                        <p className="text-sm text-gray-400 mb-4 flex-1">{project.description}</p>

                                        {/* Skills */}
                                        <div className="flex flex-wrap gap-1.5 mb-4">
                                            {project.skills.slice(0, 3).map((skill) => (
                                                <span key={skill} className="px-2 py-0.5 text-xs rounded-full bg-white/10 text-gray-300">
                                                    {skill}
                                                </span>
                                            ))}
                                            {project.skills.length > 3 && (
                                                <span className="px-2 py-0.5 text-xs rounded-full bg-white/5 text-gray-500">
                                                    +{project.skills.length - 3}
                                                </span>
                                            )}
                                        </div>

                                        {/* Footer */}
                                        <div className="flex items-center justify-between pt-4 border-t border-white/10">
                                            <span className="text-xs text-gray-500">{project.duration}</span>
                                            <a
                                                href={`https://github.com/Balaji91221/ai-ml-genai-roadmap/tree/main/${project.path}`}
                                                target="_blank"
                                                rel="noopener noreferrer"
                                                className="text-primary text-sm hover:underline flex items-center space-x-1"
                                            >
                                                <span>View</span>
                                                <ExternalLink className="h-3 w-3" />
                                            </a>
                                        </div>
                                    </div>
                                </div>
                            </motion.div>
                        ))}
                    </div>
                </div>

                {/* Contribute CTA */}
                <motion.div
                    initial={{ opacity: 0, y: 20 }}
                    whileInView={{ opacity: 1, y: 0 }}
                    transition={{ duration: 0.6 }}
                    viewport={{ once: true }}
                    className="mt-16"
                >
                    <div className="glass-card p-8 text-center">
                        <Users className="h-12 w-12 text-primary mx-auto mb-4" />
                        <h3 className="text-2xl font-bold mb-2">Contribute Your Project</h3>
                        <p className="text-gray-400 max-w-xl mx-auto mb-6">
                            Have a great AI/ML project? Contribute to our repository and help others learn.
                            We welcome projects at all levels.
                        </p>
                        <div className="flex flex-col sm:flex-row items-center justify-center gap-4">
                            <a
                                href="https://github.com/Balaji91221/ai-ml-genai-roadmap/blob/main/CONTRIBUTING.md"
                                target="_blank"
                                rel="noopener noreferrer"
                                className="btn-primary flex items-center space-x-2"
                            >
                                <Github className="h-5 w-5" />
                                <span>Contribution Guide</span>
                            </a>
                            <Link
                                href="/resources"
                                className="px-6 py-3 rounded-xl border border-white/20 text-white hover:bg-white/10 transition-all flex items-center space-x-2"
                            >
                                <BookOpen className="h-5 w-5" />
                                <span>View Resources</span>
                            </Link>
                        </div>
                    </div>
                </motion.div>
            </div>
        </div>
    );
}
