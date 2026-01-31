import type { Metadata } from "next";
import { Inter } from "next/font/google";
import "./globals.css";
import { Navbar } from "@/components/Navbar";
import { Footer } from "@/components/Footer";

const inter = Inter({ subsets: ["latin"] });

export const metadata: Metadata = {
  title: "AI/ML/GenAI Learning Roadmap | KBN",
  description: "A comprehensive, industry-level learning path from beginner to advanced AI/ML practitioner. Master Machine Learning, Deep Learning, and Generative AI with hands-on projects.",
  keywords: ["AI", "Machine Learning", "Deep Learning", "Generative AI", "LLM", "RAG", "Python", "PyTorch", "TensorFlow"],
  authors: [{ name: "Kelavath Balaji Naik" }],
  openGraph: {
    title: "AI/ML/GenAI Learning Roadmap",
    description: "Complete learning path from beginner to advanced AI/ML practitioner",
    type: "website",
  },
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en" className="dark">
      <body className={`${inter.className} antialiased min-h-screen flex flex-col`}>
        <Navbar />
        <main className="flex-1">
          {children}
        </main>
        <Footer />
      </body>
    </html>
  );
}
