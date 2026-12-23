export const COLORS = {
  comfort: "#2196F3",
  balanced: "#4CAF50",
  savings: "#FF9800",
  warn: "#FFC107",
  alert: "#F44336",
  neutral: "#9E9E9E",
  indoor: "#1976D2",
  outdoor: "#78909C",
  band: "rgba(76,175,80,0.15)",
} as const;

export const VOTE_COLORS: Record<number, string> = {
  [-2]: "#1976D2",
  [-1]: "#64B5F6",
  0: "#4CAF50",
  1: "#FF9800",
  2: "#F44336",
  3: "#D32F2F",
};

export const VOTE_LABELS: Record<number, string> = {
  [-2]: "Cold",
  [-1]: "Cool",
  0: "Neutral",
  1: "Warm",
  2: "Hot",
  3: "Very Hot",
};

export const APARTMENTS = [
  { code: "v1_B", name: "Blanca", rooms: ["Bedroom", "Office", "Living Room"] },
  { code: "v2_E", name: "Edward", rooms: ["Kitchen", "Living Room"] },
  { code: "v3_R", name: "Raquel", rooms: ["Living Room", "Office"] },
  { code: "v4_A", name: "Ana", rooms: ["Bedroom", "Living Room"] },
];

export const BC1_ZONES = ["A", "C1", "C2", "E", "H", "Building"];

export const SEASONS = ["Winter", "Spring", "Summer", "Autumn"];
