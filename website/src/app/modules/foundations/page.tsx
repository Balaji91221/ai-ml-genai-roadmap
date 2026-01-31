"use client";

import Link from "next/link";
import { motion } from "framer-motion";
import { ArrowLeft, Code2, Clock, FileCode, CheckCircle2, BookOpen } from "lucide-react";

export default function FoundationsModulePage() {
    return (
        <div className="min-h-screen pt-24 pb-16">
            <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8">
                <Link href="/modules" className="inline-flex items-center space-x-2 text-gray-400 hover:text-white mb-8 transition-colors">
                    <ArrowLeft className="h-4 w-4" />
                    <span>Back to Modules</span>
                </Link>

                <motion.div initial={{ opacity: 0, y: 20 }} animate={{ opacity: 1, y: 0 }} transition={{ duration: 0.6 }}>
                    <div className="flex items-start gap-6 mb-8">
                        <div className="w-20 h-20 rounded-2xl bg-gradient-to-r from-blue-500 to-cyan-500 flex items-center justify-center">
                            <Code2 className="h-10 w-10 text-white" />
                        </div>
                        <div>
                            <span className="text-sm text-gray-500">Build Your Core Skills</span>
                            <h1 className="text-4xl font-bold mb-2">Foundations</h1>
                            <p className="text-gray-400 max-w-2xl">Master Python programming and essential mathematics for AI/ML including linear algebra, probability, statistics, and calculus.</p>
                        </div>
                    </div>

                    <div className="flex flex-wrap gap-6 mb-8">
                        <div className="flex items-center space-x-2 text-gray-400">
                            <Clock className="h-5 w-5" />
                            <span>4-6 weeks</span>
                        </div>
                        <div className="flex items-center space-x-2 text-gray-400">
                            <FileCode className="h-5 w-5" />
                            <span>4 Notebooks</span>
                        </div>
                    </div>

                    <div className="grid md:grid-cols-2 gap-6">
                        {[
                            { title: "Python Essentials", topics: ["Data Types", "Functions", "OOP", "File I/O"] },
                            { title: "Linear Algebra", topics: ["Vectors", "Matrices", "Eigenvalues", "SVD"] },
                            { title: "Probability & Statistics", topics: ["Distributions", "Bayes Theorem", "Hypothesis Testing"] },
                            { title: "Data Manipulation", topics: ["NumPy", "Pandas", "Data Cleaning"] },
                        ].map((section, i) => (
                            <div key={i} className="glass-card p-6">
                                <h3 className="font-semibold text-lg mb-3">{section.title}</h3>
                                <div className="flex flex-wrap gap-2">
                                    {section.topics.map((t) => (
                                        <span key={t} className="px-2 py-1 text-xs rounded-full bg-white/10 text-gray-300">{t}</span>
                                    ))}
                                </div>
                            </div>
                        ))}
                    </div>

                    <div className="mt-8 text-center">
                        <Link href="/notebooks" className="btn-primary inline-flex items-center space-x-2">
                            <BookOpen className="h-5 w-5" />
                            <span>View Notebooks</span>
                        </Link>
                    </div>
                </motion.div>
            </div>
        </div>
    );
}
