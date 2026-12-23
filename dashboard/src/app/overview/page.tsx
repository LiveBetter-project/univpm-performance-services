"use client";

import Link from "next/link";
import {
  Home, Zap, Thermometer, Users, Activity, Brain, Radio,
  ClipboardList, BarChart3, LogIn, Building2, FileText,
} from "lucide-react";
import { useStudyMe, type StudyMe } from "@/lib/use-study";
import { OccupantEngagement } from "@/components/overview/occupant-engagement";

function PublicOverview() {
  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-slate-800">Business Cases</h1>
        <p className="mt-1 text-slate-500">Select a business case to explore its data and predictions.</p>
      </div>

      <div className="grid gap-6 md:grid-cols-2">
        <Link
          href="/live-sensors"
          className="group rounded-2xl border-2 border-slate-200 bg-white p-8 shadow-sm transition-all hover:border-[var(--c-comfort)] hover:shadow-lg"
        >
          <div className="flex items-start justify-between">
            <div className="flex h-16 w-16 items-center justify-center rounded-2xl bg-blue-50 text-[var(--c-comfort)]">
              <Thermometer className="h-8 w-8" />
            </div>
            <span className="rounded-full bg-blue-50 px-3 py-1 text-sm font-medium text-[var(--c-comfort)]">
              Residential
            </span>
          </div>

          <h2 className="mt-6 text-slate-800">BC4 — Automated Home Systems</h2>
          <p className="mt-2 text-slate-500">
            Four apartments in Valencia, Spain with environmental sensors, subjective comfort votes,
            and ML-powered thermal comfort prediction.
          </p>

          <div className="mt-6 grid grid-cols-3 gap-4">
            <div className="rounded-lg bg-slate-50 p-3">
              <Users className="h-5 w-5 text-slate-400" />
              <p className="mt-2 metric-value text-[var(--c-comfort)]">4</p>
              <p className="text-xs text-slate-500">Apartments</p>
            </div>
            <div className="rounded-lg bg-slate-50 p-3">
              <Activity className="h-5 w-5 text-slate-400" />
              <p className="mt-2 metric-value text-[var(--c-comfort)]">74K</p>
              <p className="text-xs text-slate-500">Sensor rows</p>
            </div>
            <div className="rounded-lg bg-slate-50 p-3">
              <Brain className="h-5 w-5 text-slate-400" />
              <p className="mt-2 metric-value text-[var(--c-comfort)]">9</p>
              <p className="text-xs text-slate-500">ML models</p>
            </div>
          </div>

          <div className="mt-6 flex gap-3">
            <span className="btn inline-flex items-center gap-2 rounded-lg bg-[var(--c-comfort)] px-4 py-2 text-white transition-colors group-hover:bg-blue-600">
              <Thermometer className="h-4 w-4" /> Sensor Explorer
            </span>
            <span className="btn inline-flex items-center gap-2 rounded-lg border border-slate-200 px-4 py-2 text-slate-600 transition-colors group-hover:border-[var(--c-comfort)] group-hover:text-[var(--c-comfort)]">
              <Brain className="h-4 w-4" /> ML Predictions
            </span>
          </div>
        </Link>

        <Link
          href="/bc1"
          className="group rounded-2xl border-2 border-slate-200 bg-white p-8 shadow-sm transition-all hover:border-[var(--c-savings)] hover:shadow-lg"
        >
          <div className="flex items-start justify-between">
            <div className="flex h-16 w-16 items-center justify-center rounded-2xl bg-orange-50 text-[var(--c-savings)]">
              <Zap className="h-8 w-8" />
            </div>
            <span className="rounded-full bg-orange-50 px-3 py-1 text-sm font-medium text-[var(--c-savings)]">
              Commercial
            </span>
          </div>

          <h2 className="mt-6 text-slate-800">BC1 — Intelligent Facility Management</h2>
          <p className="mt-2 text-slate-500">
            HelloParks PT3 building in Hungary with 56 electricity meters, 20 water meters, and
            6 zones across a full year of data.
          </p>

          <div className="mt-6 grid grid-cols-3 gap-4">
            <div className="rounded-lg bg-slate-50 p-3">
              <Home className="h-5 w-5 text-slate-400" />
              <p className="mt-2 metric-value text-[var(--c-savings)]">6</p>
              <p className="text-xs text-slate-500">Zones</p>
            </div>
            <div className="rounded-lg bg-slate-50 p-3">
              <Zap className="h-5 w-5 text-slate-400" />
              <p className="mt-2 metric-value text-[var(--c-savings)]">56</p>
              <p className="text-xs text-slate-500">E-meters</p>
            </div>
            <div className="rounded-lg bg-slate-50 p-3">
              <Activity className="h-5 w-5 text-slate-400" />
              <p className="mt-2 metric-value text-[var(--c-savings)]">246K</p>
              <p className="text-xs text-slate-500">Hourly rows</p>
            </div>
          </div>

          <div className="mt-6">
            <span className="btn inline-flex items-center gap-2 rounded-lg bg-[var(--c-savings)] px-4 py-2 text-white transition-colors group-hover:bg-orange-600">
              <Zap className="h-4 w-4" /> Energy Dashboard
            </span>
          </div>
        </Link>
      </div>
    </div>
  );
}

interface Module {
  href: string;
  label: string;
  desc: string;
  icon: typeof Radio;
}

function ModuleCard({ href, label, desc, icon: Icon }: Module) {
  return (
    <Link
      href={href}
      className="group rounded-2xl border border-slate-200 bg-white p-6 shadow-sm transition-all hover:border-[var(--c-comfort)] hover:shadow-md"
    >
      <div className="flex items-center gap-3">
        <div className="flex h-11 w-11 items-center justify-center rounded-xl bg-blue-50 text-[var(--c-comfort)]">
          <Icon className="h-5 w-5" />
        </div>
        <h3 className="font-semibold text-slate-800">{label}</h3>
      </div>
      <p className="mt-3 text-sm text-slate-500">{desc}</p>
      <span className="mt-4 inline-flex items-center gap-1 text-sm font-medium text-[var(--c-comfort)]">
        Open <span className="transition-transform group-hover:translate-x-0.5">→</span>
      </span>
    </Link>
  );
}

function PersonalOverview({ me }: { me: StudyMe }) {

  const isAdmin = me.roles.includes("admin");
  const isFM = me.roles.includes("facility_manager");
  const isOccupant = me.roles.includes("occupant");
  const staff = isAdmin || isFM;
  const canSeeEnergy = isAdmin || (isFM && me.bc === "BC1");

  const modules: Module[] = [];
  if (isOccupant) {
    modules.push(
      { href: "/vote", label: "Cast a vote", desc: "Rate thermal, visual, acoustic and air quality comfort for your room.", icon: ClipboardList },
      { href: "/votes", label: "My votes", desc: "History of the comfort votes you submitted.", icon: BarChart3 },
    );
  }
  modules.push({
    href: "/live-sensors",
    label: "Sensors",
    desc: staff ? `Live environmental readings for ${me.bc}.` : "Live environmental readings for your apartment.",
    icon: Radio,
  });
  if (staff) {
    modules.push({ href: "/votes", label: "Votes", desc: "All comfort votes with filters and export.", icon: BarChart3 });
    modules.push({ href: "/reports", label: "Reports", desc: "Auto-generated one-page comfort and environment reports, print-ready in four languages.", icon: FileText });
  }
  if (canSeeEnergy) {
    modules.push({ href: "/bc1", label: "Energy Dashboard", desc: "BC1 building energy and climate data.", icon: Zap });
  }
  if (staff) {
    modules.push({ href: "/energy", label: "Energy Data", desc: "Monthly meter readings for energy consumption.", icon: Zap });
  }

  return (
    <div className="space-y-6">
      <div className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm">
        <div className="flex flex-wrap items-center gap-3">
          <div className="flex h-12 w-12 items-center justify-center rounded-xl bg-[var(--c-comfort)]/10 text-[var(--c-comfort)]">
            <Building2 className="h-6 w-6" />
          </div>
          <div>
            <h1 className="text-xl font-bold text-slate-800">{me.display_name}</h1>
            <p className="text-sm text-slate-500">
              {me.bc}
              {me.rooms.length > 0 && ` · ${me.rooms.map(r => `${r.apartment} — ${r.name}`).join(", ")}`}
            </p>
          </div>
          <div className="ml-auto flex gap-2">
            {me.roles.map(r => (
              <span key={r} className="rounded-full bg-slate-100 px-3 py-1 text-xs font-medium text-slate-600">
                {r.replace("_", " ")}
              </span>
            ))}
          </div>
        </div>
      </div>

      {isOccupant && <OccupantEngagement />}

      <div>
        <h2 className="text-lg font-semibold text-slate-700">Your dashboard</h2>
        <p className="mt-1 text-sm text-slate-500">Modules available for your role.</p>
      </div>

      <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
        {modules.map(m => <ModuleCard key={m.href + m.label} {...m} />)}
      </div>
    </div>
  );
}

export default function OverviewPage() {
  const { me, checked } = useStudyMe();

  if (!checked) {
    return <div className="p-8 text-slate-500">Loading…</div>;
  }
  if (!me) return <PublicOverview />;
  return <PersonalOverview me={me} />;
}
