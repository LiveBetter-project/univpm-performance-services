const WEATHER_URL = "https://api.open-meteo.com/v1/forecast";

export interface WeatherCurrent {
  temperature: number;
  humidity: number;
  apparent_temp: number;
  timestamp: string;
}

export interface WeatherHourly {
  time: string[];
  temperature: number[];
  humidity: number[];
  apparent_temp: number[];
}

export interface WeatherData {
  current: WeatherCurrent;
  hourly: WeatherHourly;
  latitude: number;
  longitude: number;
  timezone: string;
}

interface CacheEntry {
  data: WeatherData;
  expiry: number;
}

let cache: CacheEntry | null = null;
const CACHE_TTL = 30 * 60 * 1000;

export async function getWeather(
  latitude: number,
  longitude: number
): Promise<WeatherData> {
  if (cache && Date.now() < cache.expiry) {
    return cache.data;
  }

  const params = new URLSearchParams({
    latitude: String(latitude),
    longitude: String(longitude),
    current: "temperature_2m,relative_humidity_2m,apparent_temperature",
    hourly: "temperature_2m,relative_humidity_2m,apparent_temperature",
    forecast_days: "2",
    timezone: "auto",
  });

  const res = await fetch(`${WEATHER_URL}?${params}`);
  if (!res.ok) {
    const text = await res.text();
    throw new Error(`Weather API failed (${res.status}): ${text}`);
  }

  const json = await res.json();
  const data: WeatherData = {
    current: {
      temperature: json.current.temperature_2m,
      humidity: json.current.relative_humidity_2m,
      apparent_temp: json.current.apparent_temperature,
      timestamp: json.current.time,
    },
    hourly: {
      time: json.hourly.time,
      temperature: json.hourly.temperature_2m,
      humidity: json.hourly.relative_humidity_2m,
      apparent_temp: json.hourly.apparent_temperature,
    },
    latitude: json.latitude,
    longitude: json.longitude,
    timezone: json.timezone,
  };

  cache = { data, expiry: Date.now() + CACHE_TTL };
  return data;
}
