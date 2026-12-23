export function Footer() {
  return (
    <footer className="mt-auto border-t border-slate-200 bg-white px-6 py-4">
      <div className="flex items-center justify-between gap-4">
        {/* EU LIFE logo */}
        <div className="flex-shrink-0">
          {/* eslint-disable-next-line @next/next/no-img-element */}
          <img src="/assets/life-logo.png" alt="EU LIFE Programme" className="h-16 w-auto" />
        </div>

        {/* Grant disclaimer */}
        <div className="flex-1 text-center text-sm text-slate-600">
          <p>
            Co-funded by the European Union. Views and opinions expressed are however those of the
            author(s) only and do not necessarily reflect those of the European Union or CINEA.
          </p>
          <p className="mt-1 font-medium text-slate-700">Grant Agreement No 101215721 — LIFE24 CET LiveBetter</p>
        </div>

        {/* UNIVPM logo */}
        <div className="flex flex-col items-end flex-shrink-0">
          {/* eslint-disable-next-line @next/next/no-img-element */}
          <img src="/assets/univpm_logo.png" alt="UNIVPM" className="h-10 w-auto" />
          <span className="mt-1 text-xs text-slate-500">Developed by UNIVPM-DIISM</span>
        </div>
      </div>
    </footer>
  );
}
