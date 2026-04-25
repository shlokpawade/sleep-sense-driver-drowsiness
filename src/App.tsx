import { useEffect, useMemo, useRef, useState } from "react";
import {
  FaceLandmarker,
  FilesetResolver,
  type FaceLandmarkerResult,
} from "@mediapipe/tasks-vision";
import "./App.css";

type Status = "alert" | "chill" | "sleepy";

interface SessionStats {
  blinks: number;
  yawns: number;
  focusScore: number;
  sleepySeconds: number;
}

const COOLDOWN_MS = 3500;
const SLEEPY_SCORE_THRESHOLD = 55;
const CHILL_SCORE_THRESHOLD = 30;

function clamp(value: number, min = 0, max = 100): number {
  return Math.min(max, Math.max(min, value));
}

function readShape(result: FaceLandmarkerResult, name: string): number {
  const list = result.faceBlendshapes?.[0]?.categories ?? [];
  const item = list.find((entry) => entry.categoryName === name);
  return item?.score ?? 0;
}

export default function App() {
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const landmarkerRef = useRef<FaceLandmarker | null>(null);
  const rafRef = useRef<number | null>(null);
  const lastClosedRef = useRef<number>(0);
  const sleepySinceRef = useRef<number | null>(null);
  const alarmCtxRef = useRef<AudioContext | null>(null);

  const [ready, setReady] = useState(false);
  const [error, setError] = useState<string>("");
  const [status, setStatus] = useState<Status>("chill");
  const [sleepyScore, setSleepyScore] = useState(0);
  const [lastAdvice, setLastAdvice] = useState("Booting chaos sensors...");
  const [stats, setStats] = useState<SessionStats>({
    blinks: 0,
    yawns: 0,
    focusScore: 100,
    sleepySeconds: 0,
  });

  const statusText = useMemo(() => {
    if (status === "sleepy") return "SLEEP ATTACK";
    if (status === "alert") return "LOCKED IN";
    return "MID ENERGY";
  }, [status]);

  useEffect(() => {
    let cancelled = false;

    async function initCamera(): Promise<void> {
      try {
        const stream = await navigator.mediaDevices.getUserMedia({
          video: { width: 1280, height: 720, facingMode: "user" },
          audio: false,
        });
        if (!videoRef.current || cancelled) return;
        videoRef.current.srcObject = stream;
        await videoRef.current.play();
      } catch (cameraError) {
        setError("Camera permission blocked. Allow webcam, reload.");
        throw cameraError;
      }
    }

    async function initLandmarker(): Promise<void> {
      const vision = await FilesetResolver.forVisionTasks(
        "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@latest/wasm"
      );
      landmarkerRef.current = await FaceLandmarker.createFromOptions(vision, {
        baseOptions: {
          modelAssetPath:
            "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
        },
        runningMode: "VIDEO",
        outputFaceBlendshapes: true,
        numFaces: 1,
      });
    }

    function beep(): void {
      const Ctx = window.AudioContext || (window as typeof window & { webkitAudioContext?: typeof AudioContext }).webkitAudioContext;
      if (!Ctx) return;
      const ctx = alarmCtxRef.current ?? new Ctx();
      alarmCtxRef.current = ctx;

      const oscillator = ctx.createOscillator();
      const gain = ctx.createGain();
      oscillator.connect(gain);
      gain.connect(ctx.destination);
      oscillator.type = "square";
      oscillator.frequency.value = 960;
      gain.gain.value = 0.08;
      oscillator.start();
      oscillator.stop(ctx.currentTime + 0.14);
    }

    function loop(): void {
      if (!videoRef.current || !landmarkerRef.current) return;
      const now = performance.now();
      const result = landmarkerRef.current.detectForVideo(videoRef.current, now);

      if (!result.faceBlendshapes?.length) {
        setLastAdvice("No face tracked. Sit center, better lighting.");
        rafRef.current = requestAnimationFrame(loop);
        return;
      }

      const blinkLeft = readShape(result, "eyeBlinkLeft");
      const blinkRight = readShape(result, "eyeBlinkRight");
      const mouthOpen = readShape(result, "jawOpen");
      const eyeClose = (blinkLeft + blinkRight) / 2;

      const blinkDetected = eyeClose > 0.72 && now - lastClosedRef.current > COOLDOWN_MS;
      if (blinkDetected) {
        lastClosedRef.current = now;
        setStats((prev) => ({ ...prev, blinks: prev.blinks + 1 }));
      }

      if (mouthOpen > 0.55) {
        setStats((prev) => ({ ...prev, yawns: prev.yawns + 1 }));
      }

      const rawScore = eyeClose * 70 + mouthOpen * 30;
      const score = clamp(rawScore);
      setSleepyScore(score);

      const isSleepy = score >= SLEEPY_SCORE_THRESHOLD;
      const isAlert = score <= CHILL_SCORE_THRESHOLD;

      if (isSleepy) {
        if (!sleepySinceRef.current) sleepySinceRef.current = now;
        setStatus("sleepy");
        setLastAdvice("Hydrate + stand 2 min. Sleep risk high.");
        beep();
      } else if (isAlert) {
        sleepySinceRef.current = null;
        setStatus("alert");
        setLastAdvice("Sharp focus detected. Keep momentum.");
      } else {
        sleepySinceRef.current = null;
        setStatus("chill");
        setLastAdvice("Medium drift. Blink reset + deep breath.");
      }

      setStats((prev) => {
        const sleepyInc = isSleepy ? 1 / 60 : 0;
        const focus = clamp(100 - score, 0, 100);
        return {
          ...prev,
          sleepySeconds: prev.sleepySeconds + sleepyInc,
          focusScore: Math.round((prev.focusScore * 0.8) + (focus * 0.2)),
        };
      });

      rafRef.current = requestAnimationFrame(loop);
    }

    async function boot(): Promise<void> {
      try {
        await initCamera();
        await initLandmarker();
        if (cancelled) return;
        setReady(true);
        setError("");
        rafRef.current = requestAnimationFrame(loop);
      } catch {
        setError("Boot failed. Check internet/camera, then reload.");
      }
    }

    void boot();

    return () => {
      cancelled = true;
      if (rafRef.current) cancelAnimationFrame(rafRef.current);
      landmarkerRef.current?.close();
      const stream = videoRef.current?.srcObject as MediaStream | null;
      stream?.getTracks().forEach((track) => track.stop());
    };
  }, []);

  return (
    <div className={`app status-${status}`}>
      <div className="noise" />
      <div className="grid" />
      <header className="top">
        <h1>SleepSense // CHAOS UI</h1>
        <p>Live webcam vigilance engine</p>
      </header>

      <main className="panel-wrap">
        <section className="video-card">
          <video ref={videoRef} muted playsInline />
          {!ready && <div className="overlay">Calibrating sensors...</div>}
          {error && <div className="overlay error">{error}</div>}
          <div className="hud">
            <span className="pill">{statusText}</span>
            <span className="pill">Sleepy Score: {Math.round(sleepyScore)}</span>
          </div>
        </section>

        <section className="metrics">
          <article>
            <h3>Focus Score</h3>
            <p>{stats.focusScore}%</p>
          </article>
          <article>
            <h3>Blinks</h3>
            <p>{stats.blinks}</p>
          </article>
          <article>
            <h3>Yawns</h3>
            <p>{stats.yawns}</p>
          </article>
          <article>
            <h3>Sleepy Time</h3>
            <p>{Math.round(stats.sleepySeconds)}s</p>
          </article>
        </section>

        <section className="advice">
          <h2>AI Coach</h2>
          <p>{lastAdvice}</p>
          <ul>
            <li>20-20-20 eye break timer mentally every 20 min</li>
            <li>Hydrate checkpoint each sleepy alert</li>
            <li>Quick posture reset if neck tilt increases</li>
          </ul>
        </section>
      </main>
    </div>
  );
}
