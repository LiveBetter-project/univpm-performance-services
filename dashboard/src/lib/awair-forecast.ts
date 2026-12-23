import type { AwairDataPoint } from "./awair";

export interface HourlyForecast {
  hour: number;
  label: string;
  temp?: number;
  humid?: number;
  co2?: number;
  voc?: number;
  pm25?: number;
  pm10?: number;
  score?: number;
}

export interface ForecastResult {
  forecast: HourlyForecast[];
  sensorKeys: string[];
}

function extractSensor(point: AwairDataPoint, comp: string): number | undefined {
  const s = point.sensors.find((sn) => sn.comp === comp);
  return s?.value;
}

function getSeasonCode(month: number): number {
  if (month === 12 || month <= 2) return 0;
  if (month <= 5) return 1;
  if (month <= 8) return 2;
  return 3;
}

export function forecastNext24Hours(history: AwairDataPoint[]): ForecastResult {
  if (history.length === 0) {
    return { forecast: [], sensorKeys: [] };
  }

  const sorted = [...history].sort(
    (a, b) => new Date(a.timestamp).getTime() - new Date(b.timestamp).getTime()
  );

  const byHour: { [hour: number]: AwairDataPoint[] } = {};
  for (const point of sorted) {
    const h = new Date(point.timestamp).getHours();
    if (!byHour[h]) byHour[h] = [];
    byHour[h].push(point);
  }

  const tomorrow = new Date();
  tomorrow.setDate(tomorrow.getDate() + 1);
  const tomorrowDow = tomorrow.getDay();
  const tomorrowMonth = tomorrow.getMonth() + 1;

  const sensorKeys = ["temp", "humid", "co2", "voc", "pm25", "pm10"];
  const forecast: HourlyForecast[] = [];

  for (let h = 0; h < 24; h++) {
    const points = byHour[h] || [];
    if (points.length === 0) {
      forecast.push({
        hour: h,
        label: `${h.toString().padStart(2, "0")}:00`,
      });
      continue;
    }

    const avg = (comp: string) => {
      const vals = points
        .map((p) => extractSensor(p, comp))
        .filter((v): v is number => v !== undefined);
      if (vals.length === 0) return undefined;
      return vals.reduce((a, b) => a + b, 0) / vals.length;
    };

    const scores = points.map((p) => p.score).filter((s) => s !== undefined);
    const avgScore = scores.length > 0
      ? scores.reduce((a, b) => a + b, 0) / scores.length
      : undefined;

    forecast.push({
      hour: h,
      label: `${h.toString().padStart(2, "0")}:00`,
      temp: avg("temp"),
      humid: avg("humid"),
      co2: avg("co2"),
      voc: avg("voc"),
      pm25: avg("pm25"),
      pm10: avg("pm10"),
      score: avgScore,
    });
  }

  return { forecast, sensorKeys };
}

export interface BatchPredictionInput {
  indoor_temp: number;
  indoor_rh: number;
  outdoor_temp: number;
  hour: number;
  day_of_week: number;
  season_code: number;
}

export function buildBatchPredictionInputs(
  awairForecast: HourlyForecast[],
  outdoorHourly: { time: string[]; temperature: number[] },
  targetDate: Date
): BatchPredictionInput[] {
  const dow = targetDate.getDay();
  const month = targetDate.getMonth() + 1;
  const seasonCode = getSeasonCode(month);

  const tomorrowStr = targetDate.toISOString().slice(0, 10);

  return awairForecast.map((f) => {
    let outdoorTemp = 20;

    const idx = outdoorHourly.time.findIndex((t) => t.startsWith(tomorrowStr) && parseInt(t.slice(11, 13)) === f.hour);
    if (idx >= 0 && outdoorHourly.temperature[idx] !== undefined) {
      outdoorTemp = outdoorHourly.temperature[idx];
    }

    return {
      indoor_temp: f.temp ?? 22,
      indoor_rh: f.humid ?? 45,
      outdoor_temp: outdoorTemp,
      hour: f.hour,
      day_of_week: dow,
      season_code: seasonCode,
    };
  });
}
