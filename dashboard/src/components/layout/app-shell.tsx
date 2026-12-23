"use client";

import { AuthProvider, useAuth } from "@/lib/auth";
import { Sidebar } from "@/components/layout/sidebar";
import { Footer } from "@/components/layout/footer";
import { AirMindChat } from "@/components/awair/airmind-chat";
import { airmindContext } from "@/lib/airmind-context";
import { PageTracker } from "@/components/tracking/page-tracker";
import { AlertBanner } from "@/components/layout/alert-banner";

function GlobalAirMind() {
  const { user } = useAuth();
  if (!user) return null;
  return <AirMindChat getContext={() => airmindContext.get()} />;
}

export function AppShell({ children }: { children: React.ReactNode }) {
  return (
    <AuthProvider>
      <div className="flex min-h-screen">
        <Sidebar />
        <div className="flex flex-1 flex-col pl-64">
          <AlertBanner />
          <main className="flex-1 p-6">{children}</main>
          <Footer />
        </div>
        <GlobalAirMind />
        <PageTracker />
      </div>
    </AuthProvider>
  );
}
