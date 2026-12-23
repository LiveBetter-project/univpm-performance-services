"use client";

import { useState } from "react";
import { useRouter } from "next/navigation";
import { KeyRound } from "lucide-react";

export default function LoginPage() {
  const router = useRouter();
  const [username, setUsername] = useState("");
  const [password, setPassword] = useState("");
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);

  async function submit(e: React.FormEvent) {
    e.preventDefault();
    setError("");
    setBusy(true);
    try {
      const res = await fetch("/api/auth/login", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ username: username.trim(), password }),
      });
      if (!res.ok) {
        setError("Invalid username or password");
        return;
      }
      router.push("/overview");
    } catch {
      setError("Network error — please try again");
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="flex min-h-screen flex-col items-center justify-center bg-gradient-to-br from-slate-50 via-blue-50 to-slate-100 px-4">
      <div className="w-full max-w-md">
        <div className="mb-8 flex flex-col items-center">
          {/* eslint-disable-next-line @next/next/no-img-element */}
          <img src="/assets/logo.svg" alt="LiveBetter" className="h-16 w-auto" />
          <h1 className="mt-4 text-2xl font-bold text-slate-800">LiveBetter Dashboard</h1>
          <p className="mt-1 text-slate-500">Energy & IEQ Prediction Services</p>
        </div>

        <form
          onSubmit={submit}
          className="rounded-2xl border border-slate-200 bg-white p-8 shadow-sm"
        >
          <div className="flex items-center gap-2">
            <KeyRound className="h-4 w-4 text-[var(--c-comfort)]" />
            <h2 className="text-sm font-semibold text-slate-700">Participant / study access</h2>
          </div>
          <p className="mt-1 text-xs text-slate-400">
            Sign in with the username and password you received for the comfort study.
          </p>
          <div className="mt-4 flex flex-col gap-4">
            <div>
              <label className="mb-1.5 block text-sm font-medium text-slate-700">Username</label>
              <input
                type="text"
                value={username}
                onChange={(e) => setUsername(e.target.value)}
                className="w-full rounded-lg border border-slate-200 bg-slate-50 px-4 py-2.5 text-slate-800 focus:outline-none focus:ring-2 focus:ring-[var(--c-comfort)]"
                placeholder="e.g. bc1_p02"
                autoComplete="username"
                autoFocus
              />
            </div>
            <div>
              <label className="mb-1.5 block text-sm font-medium text-slate-700">Password</label>
              <input
                type="password"
                value={password}
                onChange={(e) => setPassword(e.target.value)}
                className="w-full rounded-lg border border-slate-200 bg-slate-50 px-4 py-2.5 text-slate-800 focus:outline-none focus:ring-2 focus:ring-[var(--c-comfort)]"
                placeholder="Enter password"
                autoComplete="current-password"
              />
            </div>

            {error && (
              <p className="text-sm text-[var(--c-alert)]">{error}</p>
            )}

            <button
              type="submit"
              disabled={busy || !username.trim() || !password}
              className="mt-2 flex items-center justify-center gap-2 rounded-lg bg-[var(--c-comfort)] px-4 py-2.5 font-semibold text-white transition-opacity hover:opacity-90 disabled:opacity-50"
            >
              {busy ? "Signing in…" : "Sign In"}
            </button>
          </div>
        </form>

        <div className="mt-12 flex items-center justify-between gap-4">
          {/* eslint-disable-next-line @next/next/no-img-element */}
          <img src="/assets/life-logo.png" alt="EU LIFE" className="h-14 w-auto" />
          <p className="flex-1 text-center text-xs text-slate-500">
            Grant Agreement No 101215721
          </p>
          {/* eslint-disable-next-line @next/next/no-img-element */}
          <img src="/assets/univpm_logo.png" alt="UNIVPM" className="h-8 w-auto" />
        </div>
      </div>
    </div>
  );
}
