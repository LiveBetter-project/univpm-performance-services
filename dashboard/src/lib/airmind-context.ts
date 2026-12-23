// Mutable holder for the live-data context AirMind answers with.
// Pages (e.g. /awair) register a context builder; AppShell's global
// AirMindChat reads through this so the chat works on every page.
export const airmindContext: { get: () => string } = { get: () => "" };
