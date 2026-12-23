import { NextResponse } from "next/server";
import { promises as fs } from "fs";
import path from "path";
import { getAllAwairData } from "@/lib/awair";
import { requireAccount } from "@/lib/api-guard";
import { hasRole } from "@/lib/study-auth";

export const dynamic = "force-dynamic";
export const revalidate = 0;

const CSV_DIR = path.join(process.cwd(), "data");
const CSV_FILE = path.join(CSV_DIR, "awair_log.csv");

const CSV_HEADER =
  "timestamp,device_name,device_type,device_id,score,temp,humid,co2,voc,pm25,pm10,co2_index,voc_index,pm25_index,temp_index,humid_index\n";

function extractSensor(sensors: { comp: string; value: number }[], comp: string): string {
  const s = sensors.find((sn) => sn.comp === comp);
  return s ? s.value.toString() : "";
}

function extractIndex(indices: { comp: string; value: number }[], comp: string): string {
  const idx = indices.find((i) => i.comp === comp);
  return idx ? idx.value.toString() : "";
}

export async function GET() {
  const auth = await requireAccount({ bcs: ["BC4"] });
  if (auth instanceof NextResponse) return auth;
  if (!hasRole(auth, "admin") && !hasRole(auth, "facility_manager") &&
      !auth.rooms.some(r => r.apartment === "v4_A")) {
    return NextResponse.json({ error: "access restricted" }, { status: 403 });
  }
  try {
    await fs.mkdir(CSV_DIR, { recursive: true });

    let fileExists = true;
    try {
      await fs.access(CSV_FILE);
    } catch {
      fileExists = false;
    }

    if (!fileExists) {
      await fs.writeFile(CSV_FILE, CSV_HEADER, "utf-8");
    }

    const data = await getAllAwairData();
    const rows: string[] = [];

    for (const device of data.devices) {
      const points = data.latest[device.deviceUUID] || [];
      for (const point of points) {
        const row = [
          point.timestamp,
          device.name,
          device.deviceType,
          device.deviceId.toString(),
          point.score.toString(),
          extractSensor(point.sensors, "temp"),
          extractSensor(point.sensors, "humid"),
          extractSensor(point.sensors, "co2"),
          extractSensor(point.sensors, "voc"),
          extractSensor(point.sensors, "pm25"),
          extractSensor(point.sensors, "pm10"),
          extractIndex(point.indices, "co2"),
          extractIndex(point.indices, "voc"),
          extractIndex(point.indices, "pm25"),
          extractIndex(point.indices, "temp"),
          extractIndex(point.indices, "humid"),
        ].join(",");
        rows.push(row);
      }
    }

    if (rows.length > 0) {
      await fs.appendFile(CSV_FILE, rows.join("\n") + "\n", "utf-8");
    }

    return NextResponse.json({
      logged: rows.length,
      file: CSV_FILE,
      timestamp: new Date().toISOString(),
    });
  } catch (err) {
    const message = err instanceof Error ? err.message : "Unknown error";
    return NextResponse.json({ error: message }, { status: 500 });
  }
}
