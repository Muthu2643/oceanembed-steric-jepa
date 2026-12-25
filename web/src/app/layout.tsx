import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "OceanEmbed · STERIC-JEPA | SIH26066 North Indian Ocean Subsurface AI",
  description:
    "Steric-disentangled Joint-Embedding Predictive Architecture for North Indian Ocean subsurface ocean temperature reconstruction (5N-30N, 45E-105E).",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
