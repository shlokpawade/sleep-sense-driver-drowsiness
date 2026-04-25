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

const BLINK_REFRACTORY_MS = 40;
const EAR_HISTORY_SIZE = 24;
const EAR_BASELINE_ALPHA = 0.015;
const EAR_CLOSED_RATIO = 0.76;
const EAR_OPEN_RATIO = 0.89;
const SLOW_CLOSE_SPEED_THRESHOLD = 0.00045;

const YAWN_OPEN_THRESHOLD = 0.58;
const YAWN_CLOSE_THRESHOLD = 0.35;
const YAWN_MIN_MS = 420;
const YAWN_REFRACTORY_MS = 1500;

const PERCLOS_WINDOW_MS = 30000;
const SLEEPY_SCORE_THRESHOLD = 46;
const CHILL_SCORE_THRESHOLD = 22;
const SLEEPY_HOLD_MS = 500;
const ALARM_COOLDOWN_MS = 1800;
const MICROSLEEP_TRIGGER_MS = 310;

function clamp(value: number, min = 0, max = 100): number {
  return Math.min(max, Math.max(min, value));
}

function readShape(result: FaceLandmarkerResult, name: string): number {
  const list = result.faceBlendshapes?.[0]?.categories ?? [];
  const item = list.find((entry) => entry.categoryName === name);
  return item?.score ?? 0;
}

function distance(a: { x: number; y: number }, b: { x: number; y: number }): number {
  return Math.hypot(a.x - b.x, a.y - b.y);
}

function eyeAspectRatio(
  points: { x: number; y: number }[],
  i1: number,
  i2: number,
  i3: number,
  i4: number,
  i5: number,
  i6: number
): number {
  const p1 = points[i1];
  const p2 = points[i2];
  const p3 = points[i3];
  const p4 = points[i4];
  const p5 = points[i5];
  const p6 = points[i6];
  if (!p1 || !p2 || !p3 || !p4 || !p5 || !p6) return 0;

  const vertical = distance(p2, p6) + distance(p3, p5);
  const horizontal = 2 * distance(p1, p4);
  return horizontal > 0 ? vertical / horizontal : 0;
}

export default function App() {
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const landmarkerRef = useRef<FaceLandmarker | null>(null);
  const rafRef = useRef<number | null>(null);
  const frameTsRef = useRef<number | null>(null);
  const eyeClosedMsRef = useRef(0);
  const windowElapsedMsRef = useRef(0);
  const sleepyActiveMsRef = useRef(0);
  const smoothedScoreRef = useRef(0);
  const lastAlarmMsRef = useRef(0);
  const prevEarRef = useRef(0);
  const earBaselineRef = useRef(0.29);
  const earSamplesRef = useRef<number[]>([]);
  const slowClosureMsRef = useRef(0);
  const partialClosureMsRef = useRef(0);
  const continuousEyeClosedMsRef = useRef(0);

  const blinkActiveRef = useRef(false);
  const lastBlinkMsRef = useRef(0);

  const yawnActiveRef = useRef(false);
  const yawnStartMsRef = useRef(0);
  const lastYawnMsRef = useRef(0);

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
      const previousFrameTs = frameTsRef.current ?? now;
      const frameDeltaMs = Math.min(200, Math.max(0, now - previousFrameTs));
      frameTsRef.current = now;
      const result = landmarkerRef.current.detectForVideo(videoRef.current, now);

      if (!result.faceBlendshapes?.length) {
        setLastAdvice("No face tracked. Sit center, better lighting.");
        rafRef.current = requestAnimationFrame(loop);
        return;
      }

      const landmarks = result.faceLandmarks?.[0];
      if (!landmarks?.length) {
        setLastAdvice("Face landmarks missing. Keep head steady.");
        rafRef.current = requestAnimationFrame(loop);
        return;
      }

      const leftEar = eyeAspectRatio(landmarks, 33, 160, 158, 133, 153, 144);
      const rightEar = eyeAspectRatio(landmarks, 362, 385, 387, 263, 373, 380);
      const ear = (leftEar + rightEar) / 2;

      const earSamples = earSamplesRef.current;
      earSamples.push(ear);
      if (earSamples.length > EAR_HISTORY_SIZE) earSamples.shift();
      const sorted = [...earSamples].sort((a, b) => a - b);
      const percentileIndex = Math.floor(sorted.length * 0.8);
      const openEarEstimate = sorted[Math.max(0, Math.min(sorted.length - 1, percentileIndex))];
      earBaselineRef.current =
        earBaselineRef.current * (1 - EAR_BASELINE_ALPHA) + openEarEstimate * EAR_BASELINE_ALPHA;

      const earBase = Math.max(0.16, earBaselineRef.current);
      const eyeCloseFromEar = clamp((earBase - ear) / (earBase * 0.55), 0, 1);
      const blinkLeft = readShape(result, "eyeBlinkLeft");
      const blinkRight = readShape(result, "eyeBlinkRight");
      const mouthOpen = readShape(result, "jawOpen");
      const blendEyeClose = (blinkLeft + blinkRight) / 2;
      const eyeClose = clamp(eyeCloseFromEar * 0.72 + blendEyeClose * 0.28, 0, 1);
      const closedThreshold = earBase * EAR_CLOSED_RATIO;
      const openThreshold = earBase * EAR_OPEN_RATIO;
      const eyeClosed = ear <= closedThreshold;
      const eyeOpen = ear >= openThreshold;

      if (eyeClosed) {
        eyeClosedMsRef.current += frameDeltaMs;
        continuousEyeClosedMsRef.current += frameDeltaMs;
      } else {
        continuousEyeClosedMsRef.current = 0;
      }
      if (eyeClose > 0.35) {
        partialClosureMsRef.current += frameDeltaMs;
      }
      windowElapsedMsRef.current += frameDeltaMs;

      if (windowElapsedMsRef.current >= PERCLOS_WINDOW_MS) {
        eyeClosedMsRef.current = 0;
        partialClosureMsRef.current = 0;
        windowElapsedMsRef.current = 1;
      }

      const prevEar = prevEarRef.current || ear;
      const earSpeed = (prevEar - ear) / Math.max(1, frameDeltaMs);
      prevEarRef.current = ear;

      if (earSpeed > 0 && earSpeed < SLOW_CLOSE_SPEED_THRESHOLD && eyeClose > 0.35) {
        slowClosureMsRef.current += frameDeltaMs;
      } else {
        slowClosureMsRef.current = Math.max(0, slowClosureMsRef.current - frameDeltaMs * 0.8);
      }

      if (!blinkActiveRef.current && eyeClosed) {
        blinkActiveRef.current = true;
      }
      if (blinkActiveRef.current && eyeOpen) {
        const canCountBlink = now - lastBlinkMsRef.current > BLINK_REFRACTORY_MS;
        if (canCountBlink) {
          lastBlinkMsRef.current = now;
          setStats((prev) => ({ ...prev, blinks: prev.blinks + 1 }));
        }
        blinkActiveRef.current = false;
      }

      if (!yawnActiveRef.current && mouthOpen >= YAWN_OPEN_THRESHOLD) {
        yawnActiveRef.current = true;
        yawnStartMsRef.current = now;
      }
      if (yawnActiveRef.current && mouthOpen <= YAWN_CLOSE_THRESHOLD) {
        const yawnDuration = now - yawnStartMsRef.current;
        const canCountYawn =
          yawnDuration >= YAWN_MIN_MS &&
          now - lastYawnMsRef.current > YAWN_REFRACTORY_MS;
        if (canCountYawn) {
          lastYawnMsRef.current = now;
          setStats((prev) => ({ ...prev, yawns: prev.yawns + 1 }));
        }
        yawnActiveRef.current = false;
      }

      const perclos =
        windowElapsedMsRef.current > 0
          ? eyeClosedMsRef.current / windowElapsedMsRef.current
          : 0;
      const partialPerclos =
        windowElapsedMsRef.current > 0
          ? partialClosureMsRef.current / windowElapsedMsRef.current
          : 0;
      const yawnIntensity = clamp((mouthOpen - 0.4) / 0.6, 0, 1);
      const eyeIntensity = clamp(eyeClose, 0, 1);
      const slowClosureFactor = clamp(slowClosureMsRef.current / 3000, 0, 1);
      const microSleepFactor = clamp(continuousEyeClosedMsRef.current / MICROSLEEP_TRIGGER_MS, 0, 1);

      const rawScore = clamp(
        perclos * 34 +
          partialPerclos * 18 +
          eyeIntensity * 26 +
          slowClosureFactor * 30 +
          yawnIntensity * 10 +
          microSleepFactor * 52,
        0,
        100
      );
      const smooth = smoothedScoreRef.current * 0.86 + rawScore * 0.14;
      smoothedScoreRef.current = smooth;
      setSleepyScore(smooth);

      const isSleepyNow = smooth >= SLEEPY_SCORE_THRESHOLD;
      const microSleepNow = continuousEyeClosedMsRef.current >= MICROSLEEP_TRIGGER_MS;
      if (isSleepyNow) {
        sleepyActiveMsRef.current += frameDeltaMs * 1.35;
      } else {
        sleepyActiveMsRef.current = Math.max(0, sleepyActiveMsRef.current - frameDeltaMs * 0.9);
      }
      const isSleepy = microSleepNow || sleepyActiveMsRef.current >= SLEEPY_HOLD_MS;
      const isAlert = smooth <= CHILL_SCORE_THRESHOLD;

      if (isSleepy) {
        if (!sleepySinceRef.current) sleepySinceRef.current = now;
        setStatus("sleepy");
        setLastAdvice("DROWSY DETECTED. Pull over / take break now.");
        if (now - lastAlarmMsRef.current > ALARM_COOLDOWN_MS) {
          lastAlarmMsRef.current = now;
          beep();
        }
      } else if (isAlert) {
        sleepySinceRef.current = null;
        setStatus("alert");
        setLastAdvice("Eyes stable. Stay vigilant.");
      } else {
        sleepySinceRef.current = null;
        setStatus("chill");
        setLastAdvice("Attention drop detected. Refocus on road.");
      }

      setStats((prev) => {
        const sleepyInc = isSleepy ? 1 / 60 : 0;
        const focus = clamp(100 - smooth, 0, 100);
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
        <div>
          <h1>SleepSense // CHAOS UI</h1>
          <p>Live webcam vigilance engine</p>
        </div>
        <span className={`status-chip chip-${status}`}>{statusText}</span>
      </header>

      <main className="panel-wrap">
        <section className="video-card">
          <video ref={videoRef} muted playsInline />
          {!ready && <div className="overlay">Calibrating sensors...</div>}
          {error && <div className="overlay error">{error}</div>}
          <div className="hud">
            <span className="pill">Sleepy Score: {Math.round(sleepyScore)}</span>
            <span className="pill">Focus: {stats.focusScore}%</span>
          </div>
          <div className="score-track">
            <div
              className="score-fill"
              style={{ width: `${Math.round(sleepyScore)}%` }}
            />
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
            <li>Driver mode: short eye closure triggers fast warning</li>
            <li>If repeated alerts: stop vehicle and rest immediately</li>
            <li>Use only as assistance, not as sole safety system</li>
          </ul>
        </section>
      </main>
    </div>
  );
}
