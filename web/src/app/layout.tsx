import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "Research Intelligence RAG",
  description: "Search research documents with grounded answers and verifiable citations.",
};

export default function RootLayout({ children }: Readonly<{ children: React.ReactNode }>) {
  return <html lang="en"><body>{children}</body></html>;
}
