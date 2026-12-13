import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "GridSense AI | Energy Intelligence",
  description: "Grid demand forecasting, live telemetry and battery optimisation dashboard.",
};

export default function RootLayout({ children }: Readonly<{ children: React.ReactNode }>) {
  return <html lang="en"><body>{children}</body></html>;
}
