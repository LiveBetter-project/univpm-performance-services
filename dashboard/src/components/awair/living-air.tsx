"use client";

import { useRef, useEffect } from "react";

interface LivingAirProps {
  score: number;
  temp: number;
  humid: number;
  co2: number;
  voc: number;
  pm25: number;
  pm10: number;
}

interface Particle {
  x: number;
  y: number;
  vx: number;
  vy: number;
  size: number;
  opacity: number;
  hue: number;
  life: number;
  maxLife: number;
}

export function LivingAir({ score, temp, humid, co2, voc, pm25, pm10 }: LivingAirProps) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const propsRef = useRef({ score, temp, humid, co2, voc, pm25, pm10 });
  const animRef = useRef<number>(0);

  useEffect(() => {
    propsRef.current = { score, temp, humid, co2, voc, pm25, pm10 };
  }, [score, temp, humid, co2, voc, pm25, pm10]);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    let particles: Particle[] = [];
    let time = 0;
    let breathPhase = 0;

    function resize() {
      const parent = canvas!.parentElement;
      if (!parent) return;
      const w = parent.clientWidth;
      const h = 320;
      canvas!.width = w * window.devicePixelRatio;
      canvas!.height = h * window.devicePixelRatio;
      canvas!.style.width = w + "px";
      canvas!.style.height = h + "px";
      ctx!.scale(window.devicePixelRatio, window.devicePixelRatio);
    }

    resize();
    window.addEventListener("resize", resize);

    function spawnParticle() {
      const p = propsRef.current;
      const w = canvas!.width / window.devicePixelRatio;
      const h = canvas!.height / window.devicePixelRatio;
      const cx = w / 2;
      const cy = h / 2;

      const angle = Math.random() * Math.PI * 2;
      const radius = 40 + Math.random() * 20;
      const speed = 0.3 + (p.co2 / 2000) * 1.5;

      const co2Hue = Math.max(0, 140 - (p.co2 / 1000) * 140);
      const vocHue = Math.max(0, 60 - (p.voc / 2000) * 60);
      const hue = (co2Hue + vocHue) / 2 + (Math.random() - 0.5) * 20;

      const pmDensity = Math.min(1, (p.pm25 + p.pm10) / 50);
      const size = 1 + Math.random() * 3 + pmDensity * 4;

      particles.push({
        x: cx + Math.cos(angle) * radius,
        y: cy + Math.sin(angle) * radius,
        vx: Math.cos(angle) * speed,
        vy: Math.sin(angle) * speed,
        size,
        opacity: 0.3 + Math.random() * 0.4,
        hue,
        life: 0,
        maxLife: 120 + Math.random() * 180,
      });
    }

    function draw() {
      const p = propsRef.current;
      const w = canvas!.width / window.devicePixelRatio;
      const h = canvas!.height / window.devicePixelRatio;
      const cx = w / 2;
      const cy = h / 2;

      time += 0.016;
      breathPhase += 0.016 * (0.5 + (100 - p.score) / 100);

      const breathScale = 1 + Math.sin(breathPhase) * 0.08;
      const coreRadius = 50 * breathScale;

      const scoreHue = Math.max(0, (p.score / 100) * 140);
      const tempWarmth = Math.min(1, Math.max(0, (p.temp - 15) / 25));

      ctx!.clearRect(0, 0, w, h);

      // Background gradient based on score
      const bgGrad = ctx!.createRadialGradient(cx, cy, 0, cx, cy, w * 0.6);
      const bgAlpha = 0.08 + (1 - p.score / 100) * 0.06;
      bgGrad.addColorStop(0, `hsla(${scoreHue}, 70%, 50%, ${bgAlpha})`);
      bgGrad.addColorStop(0.5, `hsla(${scoreHue}, 60%, 30%, ${bgAlpha * 0.5})`);
      bgGrad.addColorStop(1, "hsla(0, 0%, 0%, 0)");
      ctx!.fillStyle = bgGrad;
      ctx!.fillRect(0, 0, w, h);

      // Spawn particles based on PM levels
      const spawnRate = Math.ceil(1 + (p.pm25 + p.pm10) / 10);
      for (let i = 0; i < spawnRate; i++) {
        if (particles.length < 300) spawnParticle();
      }

      // Update + draw particles
      particles = particles.filter((pt) => {
        pt.life++;
        if (pt.life > pt.maxLife) return false;

        pt.x += pt.vx;
        pt.y += pt.vy;

        // Gentle drift toward center (humidity affects pull)
        const dx = cx - pt.x;
        const dy = cy - pt.y;
        const dist = Math.sqrt(dx * dx + dy * dy);
        const pull = 0.002 * (p.humid / 100);
        pt.vx += (dx / dist) * pull;
        pt.vy += (dy / dist) * pull;

        // Damping
        pt.vx *= 0.99;
        pt.vy *= 0.99;

        const lifeRatio = pt.life / pt.maxLife;
        const fade = lifeRatio < 0.1 ? lifeRatio * 10 : lifeRatio > 0.8 ? (1 - lifeRatio) * 5 : 1;

        ctx!.beginPath();
        ctx!.arc(pt.x, pt.y, pt.size, 0, Math.PI * 2);
        ctx!.fillStyle = `hsla(${pt.hue}, 70%, 60%, ${pt.opacity * fade})`;
        ctx!.fill();

        // Glow for larger particles
        if (pt.size > 3) {
          ctx!.beginPath();
          ctx!.arc(pt.x, pt.y, pt.size * 2.5, 0, Math.PI * 2);
          const glow = ctx!.createRadialGradient(pt.x, pt.y, 0, pt.x, pt.y, pt.size * 2.5);
          glow.addColorStop(0, `hsla(${pt.hue}, 70%, 60%, ${pt.opacity * fade * 0.3})`);
          glow.addColorStop(1, `hsla(${pt.hue}, 70%, 60%, 0)`);
          ctx!.fillStyle = glow;
          ctx!.fill();
        }

        return true;
      });

      // Central breathing orb
      const orbGrad = ctx!.createRadialGradient(cx, cy, 0, cx, cy, coreRadius);
      const orbHue = scoreHue;
      const orbSat = 60 + tempWarmth * 30;
      const orbLight = 45 + (p.score / 100) * 15;
      orbGrad.addColorStop(0, `hsla(${orbHue}, ${orbSat}%, ${orbLight + 20}%, 0.9)`);
      orbGrad.addColorStop(0.4, `hsla(${orbHue}, ${orbSat}%, ${orbLight}%, 0.6)`);
      orbGrad.addColorStop(0.8, `hsla(${orbHue}, ${orbSat}%, ${orbLight - 10}%, 0.2)`);
      orbGrad.addColorStop(1, `hsla(${orbHue}, ${orbSat}%, ${orbLight - 10}%, 0)`);
      ctx!.beginPath();
      ctx!.arc(cx, cy, coreRadius, 0, Math.PI * 2);
      ctx!.fillStyle = orbGrad;
      ctx!.fill();

      // Inner pulse ring
      const ringRadius = coreRadius * (0.6 + Math.sin(breathPhase * 2) * 0.1);
      ctx!.beginPath();
      ctx!.arc(cx, cy, ringRadius, 0, Math.PI * 2);
      ctx!.strokeStyle = `hsla(${orbHue}, ${orbSat}%, ${orbLight + 30}%, ${0.4 + Math.sin(breathPhase) * 0.2})`;
      ctx!.lineWidth = 2;
      ctx!.stroke();

      // Humidity ripples — concentric rings that expand outward
      const rippleCount = Math.floor(p.humid / 20);
      for (let i = 0; i < rippleCount; i++) {
        const ripplePhase = (breathPhase * 0.5 + i * 0.8) % 3;
        const rippleR = coreRadius + ripplePhase * 80;
        const rippleAlpha = (1 - ripplePhase / 3) * 0.15;
        ctx!.beginPath();
        ctx!.arc(cx, cy, rippleR, 0, Math.PI * 2);
        ctx!.strokeStyle = `hsla(200, 60%, 70%, ${rippleAlpha})`;
        ctx!.lineWidth = 1;
        ctx!.stroke();
      }

      // Score number in center
      ctx!.fillStyle = `hsla(${orbHue}, 30%, 95%, 0.9)`;
      ctx!.font = "bold 28px Inter, sans-serif";
      ctx!.textAlign = "center";
      ctx!.textBaseline = "middle";
      ctx!.fillText(Math.round(p.score).toString(), cx, cy);

      // Sensor labels around the orb
      const labels = [
        { text: `${p.temp.toFixed(1)}°C`, angle: -Math.PI / 2, color: `hsl(30, 80%, 65%)` },
        { text: `${p.humid.toFixed(0)}%`, angle: 0, color: `hsl(200, 70%, 65%)` },
        { text: `${Math.round(p.co2)}ppm`, angle: Math.PI / 2, color: `hsl(${Math.max(0, 140 - (p.co2 / 1000) * 140)}, 70%, 60%)` },
        { text: `${Math.round(p.voc)}ppb`, angle: Math.PI, color: `hsl(${Math.max(0, 60 - (p.voc / 2000) * 60)}, 70%, 60%)` },
      ];

      const labelRadius = coreRadius + 35 * breathScale;
      ctx!.font = "11px Inter, sans-serif";
      for (const label of labels) {
        const lx = cx + Math.cos(label.angle) * labelRadius;
        const ly = cy + Math.sin(label.angle) * labelRadius;
        ctx!.fillStyle = label.color;
        ctx!.fillText(label.text, lx, ly);
      }

      animRef.current = requestAnimationFrame(draw);
    }

    draw();

    return () => {
      cancelAnimationFrame(animRef.current);
      window.removeEventListener("resize", resize);
    };
  }, []);

  return (
    <div className="relative overflow-hidden rounded-xl border border-slate-200 bg-slate-950 shadow-sm">
      <div className="absolute left-4 top-3 z-10 text-xs font-medium text-slate-400">
        Living Air — your room, breathing
      </div>
      <div className="absolute right-4 top-3 z-10 flex items-center gap-2 text-xs text-slate-500">
        <span className="flex items-center gap-1">
          <span className="h-2 w-2 rounded-full bg-emerald-400 animate-pulse" />
          live
        </span>
      </div>
      <canvas ref={canvasRef} className="block w-full" />
      <div className="absolute bottom-3 left-0 right-0 flex justify-center gap-4 text-[10px] text-slate-500">
        <span>orb = score</span>
        <span>particles = PM</span>
        <span>color = CO₂/TVOC</span>
        <span>ripples = humidity</span>
        <span>breath = air quality</span>
      </div>
    </div>
  );
}
