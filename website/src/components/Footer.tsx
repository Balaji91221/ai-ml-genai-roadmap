import Link from "next/link";
import {
    Brain,
    Github,
    Linkedin,
    Mail,
    Heart,
    ExternalLink
} from "lucide-react";

const footerLinks = {
    learning: [
        { name: "Roadmap", href: "/roadmap" },
        { name: "All Modules", href: "/modules" },
        { name: "Notebooks", href: "/notebooks" },
        { name: "Projects", href: "/projects" },
    ],
    modules: [
        { name: "Foundations", href: "/modules/foundations" },
        { name: "Machine Learning", href: "/modules/machine-learning" },
        { name: "Deep Learning", href: "/modules/deep-learning" },
        { name: "Generative AI", href: "/modules/generative-ai" },
    ],
    resources: [
        { name: "Cheatsheets", href: "/resources#cheatsheets" },
        { name: "Reading List", href: "/resources#reading-list" },
        { name: "Best Practices", href: "/resources#best-practices" },
        { name: "GitHub Repo", href: "https://github.com/Balaji91221/ai-ml-genai-roadmap", external: true },
    ],
};

export function Footer() {
    return (
        <footer className="border-t border-white/10 bg-black/40">
            <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-12">
                <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-5 gap-8">
                    {/* Brand Section */}
                    <div className="lg:col-span-2">
                        <Link href="/" className="flex items-center space-x-2 mb-4">
                            <Brain className="h-8 w-8 text-primary" />
                            <span className="font-bold text-xl gradient-text">AI/ML Roadmap</span>
                        </Link>
                        <p className="text-gray-400 text-sm mb-6 max-w-md">
                            A comprehensive, industry-level learning path designed to take you from
                            beginner to advanced AI/ML practitioner. Master Machine Learning, Deep Learning,
                            and Generative AI with hands-on projects.
                        </p>
                        <div className="flex items-center space-x-4">
                            <a
                                href="https://github.com/Balaji91221"
                                target="_blank"
                                rel="noopener noreferrer"
                                className="p-2 rounded-lg bg-white/5 text-gray-400 hover:text-white hover:bg-white/10 transition-all"
                            >
                                <Github className="h-5 w-5" />
                            </a>
                            <a
                                href="https://linkedin.com/in/kelavath-balaji-naik"
                                target="_blank"
                                rel="noopener noreferrer"
                                className="p-2 rounded-lg bg-white/5 text-gray-400 hover:text-white hover:bg-white/10 transition-all"
                            >
                                <Linkedin className="h-5 w-5" />
                            </a>
                            <a
                                href="mailto:kelavathbalaji@example.com"
                                className="p-2 rounded-lg bg-white/5 text-gray-400 hover:text-white hover:bg-white/10 transition-all"
                            >
                                <Mail className="h-5 w-5" />
                            </a>
                        </div>
                    </div>

                    {/* Learning Links */}
                    <div>
                        <h3 className="font-semibold text-white mb-4">Learning</h3>
                        <ul className="space-y-3">
                            {footerLinks.learning.map((link) => (
                                <li key={link.name}>
                                    <Link
                                        href={link.href}
                                        className="text-gray-400 hover:text-white text-sm transition-colors"
                                    >
                                        {link.name}
                                    </Link>
                                </li>
                            ))}
                        </ul>
                    </div>

                    {/* Modules Links */}
                    <div>
                        <h3 className="font-semibold text-white mb-4">Modules</h3>
                        <ul className="space-y-3">
                            {footerLinks.modules.map((link) => (
                                <li key={link.name}>
                                    <Link
                                        href={link.href}
                                        className="text-gray-400 hover:text-white text-sm transition-colors"
                                    >
                                        {link.name}
                                    </Link>
                                </li>
                            ))}
                        </ul>
                    </div>

                    {/* Resources Links */}
                    <div>
                        <h3 className="font-semibold text-white mb-4">Resources</h3>
                        <ul className="space-y-3">
                            {footerLinks.resources.map((link) => (
                                <li key={link.name}>
                                    {link.external ? (
                                        <a
                                            href={link.href}
                                            target="_blank"
                                            rel="noopener noreferrer"
                                            className="text-gray-400 hover:text-white text-sm transition-colors inline-flex items-center space-x-1"
                                        >
                                            <span>{link.name}</span>
                                            <ExternalLink className="h-3 w-3" />
                                        </a>
                                    ) : (
                                        <Link
                                            href={link.href}
                                            className="text-gray-400 hover:text-white text-sm transition-colors"
                                        >
                                            {link.name}
                                        </Link>
                                    )}
                                </li>
                            ))}
                        </ul>
                    </div>
                </div>

                {/* Bottom Section */}
                <div className="mt-12 pt-8 border-t border-white/10">
                    <div className="flex flex-col md:flex-row justify-between items-center space-y-4 md:space-y-0">
                        <p className="text-gray-400 text-sm">
                            © {new Date().getFullYear()} AI/ML/GenAI Learning Roadmap. All rights reserved.
                        </p>
                        <p className="text-gray-400 text-sm flex items-center">
                            Made with <Heart className="h-4 w-4 mx-1 text-red-500" /> by{" "}
                            <a
                                href="https://github.com/Balaji91221"
                                target="_blank"
                                rel="noopener noreferrer"
                                className="ml-1 text-primary hover:underline"
                            >
                                Kelavath Balaji Naik
                            </a>
                        </p>
                    </div>
                </div>
            </div>
        </footer>
    );
}
