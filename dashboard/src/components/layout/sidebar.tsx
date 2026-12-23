"use client";

import Link from "next/link";
import { usePathname, useRouter } from "next/navigation";
import { LayoutGrid, Brain, Zap, Radio, Activity, SlidersHorizontal, LogOut, ClipboardList, BarChart3, FileText } from "lucide-react";
import { cn } from "@/lib/utils";
import { useAuth } from "@/lib/auth";
import { useStudyMe } from "@/lib/use-study";

const baseNavItems = [
  { href: "/overview", label: "Overview", icon: LayoutGrid },
  { href: "/live-sensors", label: "Sensors", icon: Radio },
  { href: "/bc4/predictions", label: "What-If Engine", icon: Brain },
  { href: "/bc4/setpoints", label: "Setpoint Advisor", icon: SlidersHorizontal },
  { href: "/bc1", label: "Energy Dashboard", icon: Zap },
  { href: "/awair", label: "Comfort Forecast", icon: Activity },
];

const energyNavItem = { href: "/energy", label: "Energy Data", icon: Zap };
const voteNavItem = { href: "/vote", label: "Vote", icon: ClipboardList };
const votesNavItem = { href: "/votes", label: "Votes", icon: BarChart3 };
const reportsNavItem = { href: "/reports", label: "Reports", icon: FileText };
// ML pages currently run BC4-trained models — flagged "soon" for BC1 accounts.
const bc1SoonHrefs = new Set(["/bc4/predictions", "/bc4/setpoints", "/awair"]);

export function Sidebar() {
  const pathname = usePathname();
  const router = useRouter();
  const { user, logout } = useAuth();
  const { me: study } = useStudyMe();

  // BC1 energy dashboard is building-level data — BC1 FM + admins only.
  const canSeeEnergy = !!study && (study.roles.includes("admin") ||
    (study.roles.includes("facility_manager") && study.bc === "BC1"));
  const staffOk = !!study && (study.roles.includes("admin") || study.roles.includes("facility_manager"));
  let navItems = baseNavItems.filter(item => item.href !== "/bc1" || canSeeEnergy);
  if (staffOk) navItems = [...navItems, energyNavItem, reportsNavItem];
  if (study?.roles.includes("occupant")) navItems = [...navItems, voteNavItem];
  if (study && study.roles.length > 0) navItems = [...navItems, votesNavItem];
  const bc1Scoped = !!study && study.bc === "BC1" && !study.roles.includes("admin");

  function handleLogout() {
    logout();
    fetch("/api/auth/logout", { method: "POST" }).catch(() => {});
    router.push("/");
  }

  return (
    <aside className="fixed left-0 top-0 z-30 flex h-screen w-64 flex-col bg-[var(--sidebar-bg)]">
      <div className="flex items-center justify-center border-b border-slate-700 px-4 py-5">
        <Link href="/overview">
          {/* eslint-disable-next-line @next/next/no-img-element */}
          <img src="/assets/logo.svg" alt="LiveBetter" className="h-10 w-auto" />
        </Link>
      </div>

      {(user || study) && (
        <div className="border-b border-slate-700 px-4 py-2 text-xs text-slate-400">
          Signed in as{" "}
          <span className="font-semibold text-slate-300">
            {user?.username ?? study?.display_name}
          </span>
        </div>
      )}

      <nav className="flex-1 px-3 py-4">
        <ul className="space-y-1">
          {navItems.map((item) => {
            const Icon = item.icon;
            const active = pathname === item.href || pathname.startsWith(item.href);
            return (
              <li key={item.href}>
                <Link
                  href={item.href}
                  className={cn(
                    "sidebar-link flex items-center gap-3 rounded-lg px-3 py-2.5 transition-colors",
                    active
                      ? "bg-[var(--sidebar-active)] text-white"
                      : "text-[var(--sidebar-fg)] hover:bg-slate-700 hover:text-white"
                  )}
                >
                  <Icon className="h-5 w-5 shrink-0" />
                  <span className="flex-1">{item.label}</span>
                  {bc1Scoped && bc1SoonHrefs.has(item.href) && (
                    <span className="rounded-full bg-[var(--c-comfort)]/15 px-2 py-0.5 text-[10px] font-semibold text-[var(--c-comfort)]">
                      Soon
                    </span>
                  )}
                </Link>
              </li>
            );
          })}
        </ul>
      </nav>

      <div className="border-t border-slate-700 px-3 py-3">
        {(study || user) && (
          <div className="mb-2 px-3">
            <p className="truncate text-xs font-medium text-slate-300">
              {study?.display_name || study?.username || user?.username}
            </p>
            <p className="truncate text-[10px] text-slate-500">
              {study
                ? `${study.username} · ${study.bc}${study.roles.length ? ` · ${study.roles.join("+")}` : ""}`
                : user?.username}
            </p>
          </div>
        )}
        <button
          onClick={handleLogout}
          className="sidebar-link flex w-full items-center gap-3 rounded-lg px-3 py-2.5 text-[var(--sidebar-fg)] hover:bg-slate-700 hover:text-white transition-colors"
        >
          <LogOut className="h-5 w-5 shrink-0" />
          <span>Logout</span>
        </button>
      </div>
    </aside>
  );
}
