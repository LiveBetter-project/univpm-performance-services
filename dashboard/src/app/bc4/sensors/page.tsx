import { redirect } from "next/navigation";

// Sensor History was merged into the unified Sensors dashboard.
export default function SensorHistoryPage() {
  redirect("/live-sensors");
}
