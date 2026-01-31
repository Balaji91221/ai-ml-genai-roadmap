"use client";

import { useState, useEffect } from "react";
import { motion } from "framer-motion";
import { Prism as SyntaxHighlighter } from "react-syntax-highlighter";
import { oneDark } from "react-syntax-highlighter/dist/esm/styles/prism";
import {
    Play,
    Code2,
    FileText,
    ChevronDown,
    ChevronRight,
    Copy,
    Check,
    ExternalLink,
    Download,
} from "lucide-react";

interface NotebookCell {
    cell_type: "code" | "markdown";
    source: string[];
    outputs?: Array<{
        output_type: string;
        text?: string[];
        data?: Record<string, string[]>;
    }>;
    execution_count?: number | null;
}

interface NotebookViewerProps {
    notebookUrl: string;
    title: string;
    githubUrl: string;
}

export function NotebookViewer({ notebookUrl, title, githubUrl }: NotebookViewerProps) {
    const [notebook, setNotebook] = useState<{ cells: NotebookCell[] } | null>(null);
    const [loading, setLoading] = useState(true);
    const [error, setError] = useState<string | null>(null);
    const [expandedCells, setExpandedCells] = useState<Set<number>>(new Set());
    const [copiedCell, setCopiedCell] = useState<number | null>(null);

    useEffect(() => {
        async function fetchNotebook() {
            try {
                setLoading(true);
                const response = await fetch(notebookUrl);
                if (!response.ok) throw new Error("Failed to fetch notebook");
                const data = await response.json();
                setNotebook(data);
                // Expand all cells by default
                setExpandedCells(new Set(data.cells.map((_: NotebookCell, i: number) => i)));
            } catch (err) {
                setError(err instanceof Error ? err.message : "Failed to load notebook");
            } finally {
                setLoading(false);
            }
        }
        fetchNotebook();
    }, [notebookUrl]);

    const toggleCell = (index: number) => {
        setExpandedCells((prev) => {
            const newSet = new Set(prev);
            if (newSet.has(index)) {
                newSet.delete(index);
            } else {
                newSet.add(index);
            }
            return newSet;
        });
    };

    const copyCode = (code: string, index: number) => {
        navigator.clipboard.writeText(code);
        setCopiedCell(index);
        setTimeout(() => setCopiedCell(null), 2000);
    };

    const renderMarkdown = (source: string[]) => {
        const text = source.join("");
        // Simple markdown rendering (you could use react-markdown for better support)
        return (
            <div
                className="prose prose-invert prose-sm max-w-none"
                dangerouslySetInnerHTML={{
                    __html: text
                        .replace(/^### (.*$)/gim, '<h3 class="text-lg font-semibold text-white mt-4 mb-2">$1</h3>')
                        .replace(/^## (.*$)/gim, '<h2 class="text-xl font-bold text-white mt-6 mb-3">$1</h2>')
                        .replace(/^# (.*$)/gim, '<h1 class="text-2xl font-bold gradient-text mt-8 mb-4">$1</h1>')
                        .replace(/\*\*(.*?)\*\*/g, '<strong class="text-white">$1</strong>')
                        .replace(/\*(.*?)\*/g, '<em>$1</em>')
                        .replace(/`([^`]+)`/g, '<code class="px-1.5 py-0.5 rounded bg-white/10 text-primary text-sm">$1</code>')
                        .replace(/\n/g, "<br/>"),
                }}
            />
        );
    };

    const renderOutput = (outputs: NotebookCell["outputs"]) => {
        if (!outputs || outputs.length === 0) return null;

        return (
            <div className="mt-2 border-t border-white/10 pt-2">
                {outputs.map((output, i) => {
                    if (output.output_type === "stream" && output.text) {
                        return (
                            <pre key={i} className="text-sm text-gray-300 bg-black/40 p-3 rounded-lg overflow-x-auto">
                                {output.text.join("")}
                            </pre>
                        );
                    }
                    if (output.output_type === "execute_result" && output.data) {
                        const text = output.data["text/plain"];
                        if (text) {
                            return (
                                <pre key={i} className="text-sm text-green-400 bg-black/40 p-3 rounded-lg overflow-x-auto">
                                    {text.join("")}
                                </pre>
                            );
                        }
                    }
                    if (output.output_type === "error") {
                        return (
                            <pre key={i} className="text-sm text-red-400 bg-red-500/10 p-3 rounded-lg overflow-x-auto">
                                Error in execution
                            </pre>
                        );
                    }
                    return null;
                })}
            </div>
        );
    };

    if (loading) {
        return (
            <div className="flex items-center justify-center py-20">
                <div className="animate-spin rounded-full h-12 w-12 border-t-2 border-b-2 border-primary"></div>
            </div>
        );
    }

    if (error) {
        return (
            <div className="glass-card p-8 text-center">
                <p className="text-red-400 mb-4">{error}</p>
                <a
                    href={githubUrl}
                    target="_blank"
                    rel="noopener noreferrer"
                    className="btn-primary inline-flex items-center space-x-2"
                >
                    <ExternalLink className="h-4 w-4" />
                    <span>View on GitHub</span>
                </a>
            </div>
        );
    }

    if (!notebook) return null;

    return (
        <div className="space-y-4">
            {/* Header */}
            <div className="flex items-center justify-between mb-6">
                <h2 className="text-xl font-bold">{title}</h2>
                <div className="flex items-center space-x-2">
                    <a
                        href={githubUrl}
                        target="_blank"
                        rel="noopener noreferrer"
                        className="p-2 rounded-lg bg-white/5 text-gray-400 hover:text-white hover:bg-white/10 transition-all"
                        title="View on GitHub"
                    >
                        <ExternalLink className="h-5 w-5" />
                    </a>
                    <a
                        href={notebookUrl}
                        download
                        className="p-2 rounded-lg bg-white/5 text-gray-400 hover:text-white hover:bg-white/10 transition-all"
                        title="Download Notebook"
                    >
                        <Download className="h-5 w-5" />
                    </a>
                </div>
            </div>

            {/* Cells */}
            {notebook.cells.map((cell, index) => (
                <motion.div
                    key={index}
                    initial={{ opacity: 0, y: 10 }}
                    animate={{ opacity: 1, y: 0 }}
                    transition={{ duration: 0.3, delay: index * 0.02 }}
                    className="glass-card overflow-hidden"
                >
                    {/* Cell Header */}
                    <button
                        onClick={() => toggleCell(index)}
                        className="w-full flex items-center justify-between p-3 hover:bg-white/5 transition-colors"
                    >
                        <div className="flex items-center space-x-3">
                            {expandedCells.has(index) ? (
                                <ChevronDown className="h-4 w-4 text-gray-400" />
                            ) : (
                                <ChevronRight className="h-4 w-4 text-gray-400" />
                            )}
                            {cell.cell_type === "code" ? (
                                <Code2 className="h-4 w-4 text-primary" />
                            ) : (
                                <FileText className="h-4 w-4 text-blue-400" />
                            )}
                            <span className="text-sm text-gray-400">
                                {cell.cell_type === "code" ? `Code Cell [${cell.execution_count || " "}]` : "Markdown"}
                            </span>
                        </div>
                        {cell.cell_type === "code" && (
                            <button
                                onClick={(e) => {
                                    e.stopPropagation();
                                    copyCode(cell.source.join(""), index);
                                }}
                                className="p-1 rounded hover:bg-white/10 transition-colors"
                                title="Copy code"
                            >
                                {copiedCell === index ? (
                                    <Check className="h-4 w-4 text-green-400" />
                                ) : (
                                    <Copy className="h-4 w-4 text-gray-400" />
                                )}
                            </button>
                        )}
                    </button>

                    {/* Cell Content */}
                    {expandedCells.has(index) && (
                        <div className="px-4 pb-4">
                            {cell.cell_type === "code" ? (
                                <>
                                    <SyntaxHighlighter
                                        language="python"
                                        style={oneDark}
                                        customStyle={{
                                            margin: 0,
                                            borderRadius: "0.5rem",
                                            fontSize: "0.875rem",
                                        }}
                                    >
                                        {cell.source.join("")}
                                    </SyntaxHighlighter>
                                    {renderOutput(cell.outputs)}
                                </>
                            ) : (
                                <div className="py-2">{renderMarkdown(cell.source)}</div>
                            )}
                        </div>
                    )}
                </motion.div>
            ))}
        </div>
    );
}
