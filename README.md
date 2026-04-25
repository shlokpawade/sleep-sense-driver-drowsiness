# SleepSense Chaos UI

Web app detects sleepy state from live webcam in browser using MediaPipe face blendshapes.

## Features

- Live sleepy score from eye blink + jaw open signals
- Alert states: `LOCKED IN`, `MID ENERGY`, `SLEEP ATTACK`
- Sound alarm on sleepy spikes
- Session metrics: focus score, blinks, yawns, sleepy time
- Crazy cyberpunk UI with reactive status styling

## Run

```bash
npm install
npm run dev
```

Open local Vite URL. Allow camera permission.

## Tech

- React + TypeScript + Vite
- MediaPipe Tasks Vision (`FaceLandmarker`)

## Notes

This is heuristic detection, not medical diagnosis.
