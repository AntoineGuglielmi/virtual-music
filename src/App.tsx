import { useCallback, useEffect, useRef, useState, type MouseEvent } from "react";
import { FilesetResolver, HandLandmarker } from "@mediapipe/tasks-vision";

type Point = { x: number; y: number };

const OUTPUT_WIDTH = 1200;
const OUTPUT_HEIGHT = 420;

function solveLinearSystem(matrix: number[][], values: number[]) {
  const size = values.length;
  const rows = matrix.map((row, index) => [...row, values[index]]);

  for (let column = 0; column < size; column += 1) {
    let pivot = column;
    for (let row = column + 1; row < size; row += 1) {
      if (Math.abs(rows[row][column]) > Math.abs(rows[pivot][column])) pivot = row;
    }
    [rows[column], rows[pivot]] = [rows[pivot], rows[column]];

    const divisor = rows[column][column];
    if (Math.abs(divisor) < 1e-10) return null;
    for (let cell = column; cell <= size; cell += 1) rows[column][cell] /= divisor;

    for (let row = 0; row < size; row += 1) {
      if (row === column) continue;
      const factor = rows[row][column];
      for (let cell = column; cell <= size; cell += 1) {
        rows[row][cell] -= factor * rows[column][cell];
      }
    }
  }

  return rows.map((row) => row[size]);
}

function createPerspectiveMapper(points: Point[]) {
  // Normalized coordinates keep the homography solver numerically stable.
  const destination = [
    { x: 0, y: 0 },
    { x: 1, y: 0 },
    { x: 1, y: 1 },
    { x: 0, y: 1 },
  ];
  const area = Math.abs(points.reduce((sum, point, index) => {
    const next = points[(index + 1) % points.length];
    return sum + point.x * next.y - next.x * point.y;
  }, 0)) / 2;
  if (points.length !== 4 || area < 0.0005) return null;
  const equations: number[][] = [];
  const values: number[] = [];

  destination.forEach((point, index) => {
    const source = points[index];
    equations.push([
      point.x, point.y, 1, 0, 0, 0,
      -source.x * point.x, -source.x * point.y,
    ]);
    values.push(source.x);
    equations.push([
      0, 0, 0, point.x, point.y, 1,
      -source.y * point.x, -source.y * point.y,
    ]);
    values.push(source.y);
  });

  const homography = solveLinearSystem(equations, values);
  if (!homography) return null;

  return (x: number, y: number): Point => {
    const denominator = homography[6] * x + homography[7] * y + 1;
    return {
      x: (homography[0] * x + homography[1] * y + homography[2]) / denominator,
      y: (homography[3] * x + homography[4] * y + homography[5]) / denominator,
    };
  };
}


function createCameraToKeyboardMapper(points: Point[]) {
  const destination = [
    { x: 0, y: 0 },
    { x: 1, y: 0 },
    { x: 1, y: 1 },
    { x: 0, y: 1 },
  ];
  const equations: number[][] = [];
  const values: number[] = [];

  points.forEach((source, index) => {
    const target = destination[index];
    equations.push([
      source.x, source.y, 1, 0, 0, 0,
      -target.x * source.x, -target.x * source.y,
    ]);
    values.push(target.x);
    equations.push([
      0, 0, 0, source.x, source.y, 1,
      -target.y * source.x, -target.y * source.y,
    ]);
    values.push(target.y);
  });

  const homography = solveLinearSystem(equations, values);
  if (!homography) return null;

  return (x: number, y: number): Point => {
    const denominator = homography[6] * x + homography[7] * y + 1;
    return {
      x: (homography[0] * x + homography[1] * y + homography[2]) / denominator,
      y: (homography[3] * x + homography[4] * y + homography[5]) / denominator,
    };
  };
}

const FINGERTIP_INDICES = [4, 8, 12, 16, 20];

const HAND_CONNECTIONS: Array<[number, number]> = [
  [0, 1], [1, 2], [2, 3], [3, 4],
  [0, 5], [5, 6], [6, 7], [7, 8],
  [5, 9], [9, 10], [10, 11], [11, 12],
  [9, 13], [13, 14], [14, 15], [15, 16],
  [13, 17], [17, 18], [18, 19], [19, 20],
  [0, 17],
];

function rectifyFrame(
  source: HTMLCanvasElement,
  target: HTMLCanvasElement,
  points: Point[],
) {
  const mapper = createPerspectiveMapper(points);
  if (!mapper) return false;

  const sourceContext = source.getContext("2d", { willReadFrequently: true });
  const targetContext = target.getContext("2d", { willReadFrequently: true });
  if (!sourceContext || !targetContext) return false;

  const sourceImage = sourceContext.getImageData(0, 0, source.width, source.height);
  const output = targetContext.createImageData(OUTPUT_WIDTH, OUTPUT_HEIGHT);
  const sourceData = sourceImage.data;
  const outputData = output.data;

  for (let y = 0; y < OUTPUT_HEIGHT; y += 1) {
    for (let x = 0; x < OUTPUT_WIDTH; x += 1) {
      const sourcePoint = mapper(x / (OUTPUT_WIDTH - 1), y / (OUTPUT_HEIGHT - 1));
      const sx = Math.round(sourcePoint.x * (source.width - 1));
      const sy = Math.round(sourcePoint.y * (source.height - 1));
      const targetIndex = (y * OUTPUT_WIDTH + x) * 4;

      if (sx < 0 || sy < 0 || sx >= source.width || sy >= source.height) {
        outputData[targetIndex + 3] = 255;
        continue;
      }

      const sourceIndex = (sy * source.width + sx) * 4;
      outputData[targetIndex] = sourceData[sourceIndex];
      outputData[targetIndex + 1] = sourceData[sourceIndex + 1];
      outputData[targetIndex + 2] = sourceData[sourceIndex + 2];
      outputData[targetIndex + 3] = 255;
    }
  }

  targetContext.putImageData(output, 0, 0);
  return true;
}

function detectKeyboard(canvas: HTMLCanvasElement) {
  const context = canvas.getContext("2d", { willReadFrequently: true });
  if (!context) return { boundaries: [0, OUTPUT_WIDTH], blackKeys: [] as number[] };

  const { data } = context.getImageData(0, 0, OUTPUT_WIDTH, OUTPUT_HEIGHT);
  const isDark = (x: number, y: number) => {
    const index = (y * OUTPUT_WIDTH + x) * 4;
    const luminance = data[index] * 0.299 + data[index + 1] * 0.587 + data[index + 2] * 0.114;
    return luminance < 135;
  };

  // White-key separators run through most of the lower half. A low ratio
  // tolerates hand-drawn, slightly diagonal strokes without mistaking the
  // two horizontal rails for vertical separators.
  const lowerTop = Math.floor(OUTPUT_HEIGHT * 0.43);
  const lowerBottom = Math.floor(OUTPUT_HEIGHT * 0.96);
  const columnScores = new Array<number>(OUTPUT_WIDTH).fill(0);

  for (let x = 0; x < OUTPUT_WIDTH; x += 1) {
    let dark = 0;
    for (let y = lowerTop; y < lowerBottom; y += 1) {
      if (isDark(x, y)) dark += 1;
    }
    columnScores[x] = dark / (lowerBottom - lowerTop);
  }

  // Smooth the profile to join small gaps caused by pencil texture and glare.
  const smoothed = columnScores.map((_, x) => {
    let total = 0;
    for (let offset = -3; offset <= 3; offset += 1) {
      total += columnScores[Math.min(OUTPUT_WIDTH - 1, Math.max(0, x + offset))];
    }
    return total / 7;
  });

  const rawGroups: Array<{ start: number; end: number }> = [];
  let groupStart = -1;
  for (let x = 12; x < OUTPUT_WIDTH - 12; x += 1) {
    if (smoothed[x] > 0.075) {
      if (groupStart === -1) groupStart = x;
    } else if (groupStart !== -1) {
      if (x - groupStart >= 2) rawGroups.push({ start: groupStart, end: x - 1 });
      groupStart = -1;
    }
  }
  if (groupStart !== -1 && OUTPUT_WIDTH - 12 - groupStart >= 2) {
    rawGroups.push({ start: groupStart, end: OUTPUT_WIDTH - 13 });
  }

  const candidates = rawGroups.map((group) => Math.round((group.start + group.end) / 2));
  const minSpacing = OUTPUT_WIDTH * 0.035;
  const filtered: number[] = [];
  for (const candidate of candidates) {
    if (filtered.length === 0 || candidate - filtered[filtered.length - 1] >= minSpacing) {
      filtered.push(candidate);
    } else {
      const previous = filtered[filtered.length - 1];
      const previousScore = smoothed[previous];
      if (smoothed[candidate] > previousScore) filtered[filtered.length - 1] = candidate;
    }
  }

  const boundaries = [0, ...filtered, OUTPUT_WIDTH];
  const blackKeys: number[] = [];

  // Black keys occupy compact, dark blocks near the upper edge of the keyboard.
  // Evaluate each white-key cell independently, ignoring its outer margins.
  for (let key = 0; key < boundaries.length - 1; key += 1) {
    const left = boundaries[key];
    const right = boundaries[key + 1];
    const innerLeft = Math.floor(left + (right - left) * 0.12);
    const innerRight = Math.ceil(right - (right - left) * 0.12);
    const top = Math.floor(OUTPUT_HEIGHT * 0.06);
    const bottom = Math.floor(OUTPUT_HEIGHT * 0.43);
    let dark = 0;
    let total = 0;

    for (let y = top; y < bottom; y += 2) {
      for (let x = innerLeft; x < innerRight; x += 2) {
        if (isDark(x, y)) dark += 1;
        total += 1;
      }
    }

    if (total > 0 && dark / total > 0.13) blackKeys.push(key);
  }

  return { boundaries, blackKeys };
}

function drawDetection(
  canvas: HTMLCanvasElement,
  boundaries: number[],
  blackKeys: number[],
) {
  const context = canvas.getContext("2d");
  if (!context) return;

  const height = canvas.height;
  context.save();
  context.lineWidth = 3;
  context.strokeStyle = "#8b5cf6";
  context.fillStyle = "#8b5cf6";

  boundaries.forEach((x, index) => {
    if (index === 0 || index === boundaries.length - 1) return;
    context.beginPath();
    context.moveTo(x, height * 0.42);
    context.lineTo(x, height * 0.98);
    context.stroke();
  });

  blackKeys.forEach((keyIndex) => {
    const left = boundaries[keyIndex];
    const right = boundaries[keyIndex + 1];
    context.fillStyle = "rgba(139, 92, 246, 0.18)";
    context.fillRect(left, 0, right - left, height * 0.44);
  });

  const keyCount = boundaries.length - 1;
  for (let key = 0; key < keyCount; key += 1) {
    const center = (boundaries[key] + boundaries[key + 1]) / 2;
    context.font = "600 22px Inter, system-ui, sans-serif";
    context.textAlign = "center";
    context.fillStyle = "#6d28d9";
    context.fillText(String(key + 1), center, height * 0.86);
  }
  context.restore();
}

export default function App() {
  const videoRef = useRef<HTMLVideoElement>(null);
  const liveCanvasRef = useRef<HTMLCanvasElement>(null);
  const warpedCanvasRef = useRef<HTMLCanvasElement>(null);
  const sourceCanvasRef = useRef<HTMLCanvasElement>(null);
  const handCanvasRef = useRef<HTMLCanvasElement>(null);
  const keyboardOverlayRef = useRef<HTMLCanvasElement>(null);
  const handLandmarkerRef = useRef<HandLandmarker | null>(null);
  const boundariesRef = useRef<number[]>([]);
  const cameraToKeyboardRef = useRef<((x: number, y: number) => Point) | null>(null);
  const lastHandVideoTimeRef = useRef(-1);
  const pointsRef = useRef<Point[]>([]);
  const [cameraError, setCameraError] = useState("");
  const [cameraReady, setCameraReady] = useState(false);
  const [points, setPoints] = useState<Point[]>([]);
  const [calibrated, setCalibrated] = useState(false);
  const [keyCount, setKeyCount] = useState(0);
  const [blackKeyCount, setBlackKeyCount] = useState(0);
  const [rectificationError, setRectificationError] = useState("");
  const [handStatus, setHandStatus] = useState("Loading hand tracking…");
  const [hoveredKeys, setHoveredKeys] = useState<number[]>([]);

  pointsRef.current = points;

  useEffect(() => {
    let stream: MediaStream | null = null;
    let active = true;

    async function startCamera() {
      try {
        stream = await navigator.mediaDevices.getUserMedia({
          audio: false,
          video: { width: { ideal: 1280 }, height: { ideal: 720 } },
        });
        if (!active || !videoRef.current) {
          stream.getTracks().forEach((track) => track.stop());
          return;
        }
        videoRef.current.srcObject = stream;
        await videoRef.current.play();
        if (videoRef.current.readyState >= HTMLMediaElement.HAVE_CURRENT_DATA) {
          setCameraReady(true);
        } else {
          await new Promise<void>((resolve, reject) => {
            const video = videoRef.current;
            if (!video) {
              reject(new Error("Camera video element is unavailable."));
              return;
            }
            const onLoaded = () => {
              video.removeEventListener("loadeddata", onLoaded);
              video.removeEventListener("error", onError);
              resolve();
            };
            const onError = () => {
              video.removeEventListener("loadeddata", onLoaded);
              video.removeEventListener("error", onError);
              reject(new Error("The camera stream could not provide video frames."));
            };
            video.addEventListener("loadeddata", onLoaded, { once: true });
            video.addEventListener("error", onError, { once: true });
          });
          setCameraReady(true);
        }
      } catch (error) {
        const message = error instanceof Error ? error.message : "Unknown camera error.";
        setCameraError(`Camera could not start: ${message}`);
      }
    }

    void startCamera();
    return () => {
      active = false;
      stream?.getTracks().forEach((track) => track.stop());
    };
  }, []);

  useEffect(() => {
    const video = videoRef.current;
    const canvas = liveCanvasRef.current;
    const source = sourceCanvasRef.current;
    const warped = warpedCanvasRef.current;
    if (!video || !canvas || !source || !warped) return;

    const context = canvas.getContext("2d");
    const sourceContext = source.getContext("2d");
    if (!context || !sourceContext) return;

    let frame = 0;
    let lastDetection = 0;

    const render = (time: number) => {
      if (video.readyState >= HTMLMediaElement.HAVE_CURRENT_DATA && video.videoWidth > 0) {
        if (source.width !== video.videoWidth || source.height !== video.videoHeight) {
          source.width = video.videoWidth;
          source.height = video.videoHeight;
        }
        if (canvas.width !== video.videoWidth || canvas.height !== video.videoHeight) {
          canvas.width = video.videoWidth;
          canvas.height = video.videoHeight;
        }

        if (calibrated && pointsRef.current.length === 4) {
          sourceContext.drawImage(video, 0, 0, source.width, source.height);
          if (time - lastDetection > 300) {
            const success = rectifyFrame(source, warped, pointsRef.current);
            if (success) {
              setRectificationError("");
              const detected = detectKeyboard(warped);
              boundariesRef.current = detected.boundaries;
              setKeyCount(detected.boundaries.length - 1);
              setBlackKeyCount(detected.blackKeys.length);
              drawDetection(warped, detected.boundaries, detected.blackKeys);
            } else {
              setRectificationError("Perspective correction failed. Please reset the calibration and select four distinct corners around the keyboard.");
            }
            lastDetection = time;
          }
        } else {
          context.clearRect(0, 0, canvas.width, canvas.height);
        }
      }

      frame = requestAnimationFrame(render);
    };

    frame = requestAnimationFrame(render);
    return () => cancelAnimationFrame(frame);
  }, [calibrated]);

  const handleCanvasClick = useCallback((event: MouseEvent<HTMLCanvasElement>) => {
    if (calibrated || points.length >= 4) return;
    const canvas = event.currentTarget;
    const bounds = canvas.getBoundingClientRect();
    const x = (event.clientX - bounds.left) / bounds.width;
    const y = (event.clientY - bounds.top) / bounds.height;
    setPoints((current) => [...current, {
      x: Math.min(1, Math.max(0, x)),
      y: Math.min(1, Math.max(0, y)),
    }]);
  }, [calibrated, points.length]);

  const reset = () => {
    setPoints([]);
    setCalibrated(false);
    setKeyCount(0);
    setBlackKeyCount(0);
    setRectificationError("");
    boundariesRef.current = [];
    cameraToKeyboardRef.current = null;
    setHoveredKeys([]);
    setHandStatus("Show your hand above the keyboard.");
    const overlay = keyboardOverlayRef.current?.getContext("2d");
    if (overlay && keyboardOverlayRef.current) overlay.clearRect(0, 0, OUTPUT_WIDTH, OUTPUT_HEIGHT);
  };

  const startDetection = () => {
    if (points.length === 4) {
      cameraToKeyboardRef.current = createCameraToKeyboardMapper(points);
      setCalibrated(true);
    }
  };

  useEffect(() => {
    if (!cameraReady) return;
    let cancelled = false;
    let animationFrame = 0;
    let lastInference = 0;

    async function initializeHandTracking() {
      try {
        const vision = await FilesetResolver.forVisionTasks(
          "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.4.0/wasm",
        );
        const options = {
          baseOptions: {
            modelAssetPath: "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
          },
          runningMode: "VIDEO" as const,
          numHands: 2,
          minHandDetectionConfidence: 0.55,
          minHandPresenceConfidence: 0.5,
          minTrackingConfidence: 0.5,
        };
        let landmarker: HandLandmarker;
        try {
          landmarker = await HandLandmarker.createFromOptions(vision, {
            ...options,
            baseOptions: { ...options.baseOptions, delegate: "GPU" },
          });
        } catch {
          landmarker = await HandLandmarker.createFromOptions(vision, {
            ...options,
            baseOptions: { ...options.baseOptions, delegate: "CPU" },
          });
        }
        if (cancelled) {
          landmarker.close();
          return;
        }
        handLandmarkerRef.current = landmarker;
        setHandStatus("Hand tracking ready.");
      } catch (error) {
        const message = error instanceof Error ? error.message : "Unknown MediaPipe error.";
        setHandStatus(`Hand tracking unavailable: ${message}`);
        return;
      }

      const renderHands = (time: number) => {
        const video = videoRef.current;
        const canvas = handCanvasRef.current;
        const context = canvas?.getContext("2d");
        const landmarker = handLandmarkerRef.current;

        if (!cancelled && video && canvas && context && landmarker &&
            video.readyState >= HTMLMediaElement.HAVE_CURRENT_DATA && video.videoWidth > 0) {
          if (canvas.width !== video.videoWidth || canvas.height !== video.videoHeight) {
            canvas.width = video.videoWidth;
            canvas.height = video.videoHeight;
          }
          context.clearRect(0, 0, canvas.width, canvas.height);

          if (time - lastInference >= 45 && video.currentTime !== lastHandVideoTimeRef.current) {
            lastInference = time;
            lastHandVideoTimeRef.current = video.currentTime;
            const result = landmarker.detectForVideo(video, time);
            const mapper = cameraToKeyboardRef.current;
            const boundaries = boundariesRef.current;
            const nextHoveredKeys = new Set<number>();
            const mappedTips: Point[] = [];

            result.landmarks.forEach((hand) => {
              context.strokeStyle = "rgba(196, 181, 253, 0.9)";
              context.lineWidth = Math.max(2, canvas.width / 500);
              context.lineCap = "round";
              HAND_CONNECTIONS.forEach(([start, end]) => {
                context.beginPath();
                context.moveTo(hand[start].x * canvas.width, hand[start].y * canvas.height);
                context.lineTo(hand[end].x * canvas.width, hand[end].y * canvas.height);
                context.stroke();
              });
              hand.forEach((landmark, index) => {
                context.beginPath();
                context.fillStyle = FINGERTIP_INDICES.includes(index) ? "#fbbf24" : "#a78bfa";
                context.arc(
                  landmark.x * canvas.width,
                  landmark.y * canvas.height,
                  FINGERTIP_INDICES.includes(index) ? canvas.width * 0.007 : canvas.width * 0.0035,
                  0,
                  Math.PI * 2,
                );
                context.fill();
              });

              if (mapper && boundaries.length > 2) {
                FINGERTIP_INDICES.forEach((tipIndex) => {
                  const tip = mapper(hand[tipIndex].x, hand[tipIndex].y);
                  if (tip.x < 0 || tip.x > 1 || tip.y < 0 || tip.y > 1) return;
                  mappedTips.push(tip);
                  const x = tip.x * OUTPUT_WIDTH;
                  for (let key = 0; key < boundaries.length - 1; key += 1) {
                    if (x >= boundaries[key] && x < boundaries[key + 1]) {
                      nextHoveredKeys.add(key);
                      break;
                    }
                  }
                });
              }
            });

            setHoveredKeys([...nextHoveredKeys]);
            const overlay = keyboardOverlayRef.current;
            const overlayContext = overlay?.getContext("2d");
            if (overlay && overlayContext) {
              overlayContext.clearRect(0, 0, OUTPUT_WIDTH, OUTPUT_HEIGHT);
              nextHoveredKeys.forEach((key) => {
                const left = boundaries[key];
                const right = boundaries[key + 1];
                overlayContext.fillStyle = "rgba(251, 191, 36, 0.28)";
                overlayContext.fillRect(left, 0, right - left, OUTPUT_HEIGHT);
                overlayContext.strokeStyle = "#d97706";
                overlayContext.lineWidth = 5;
                overlayContext.strokeRect(left + 2, 2, right - left - 4, OUTPUT_HEIGHT - 4);
              });
              mappedTips.forEach((tip) => {
                overlayContext.beginPath();
                overlayContext.arc(tip.x * OUTPUT_WIDTH, tip.y * OUTPUT_HEIGHT, 12, 0, Math.PI * 2);
                overlayContext.fillStyle = "#f59e0b";
                overlayContext.fill();
              });
            }
          }
        }
        if (!cancelled) animationFrame = requestAnimationFrame(renderHands);
      };
      animationFrame = requestAnimationFrame(renderHands);
    }

    void initializeHandTracking();
    return () => {
      cancelled = true;
      cancelAnimationFrame(animationFrame);
      handLandmarkerRef.current?.close();
      handLandmarkerRef.current = null;
    };
  }, [cameraReady]);

  return (
    <main className="app-shell">
      <header className="topbar">
        <a className="wordmark" href="/">virtual<span>music</span></a>
        <span className="prototype-label">CAMERA EXPERIMENT / 001</span>
      </header>

      <section className="intro">
        <p className="eyebrow">FIRST EXPERIMENT</p>
        <h1>Make a keyboard.<br /><span>Make some music.</span></h1>
        <p className="intro-copy">
          Show your hand-drawn piano to the camera. We’ll find its keys and map them into a playable surface.
        </p>
      </section>

      <section className="workspace">
        <div className="workspace-heading">
          <div>
            <p className="eyebrow">01 / KEYBOARD DETECTION</p>
            <h2>{calibrated ? "Calibration complete" : "Show us your drawing"}</h2>
          </div>
          <span className={cameraReady ? "status status-live" : "status"}>
            <span />{cameraReady ? "Camera live" : "Waiting for camera"}
          </span>
        </div>

        <div className="camera-layout">
          <div className="preview-column">
            <div className="camera-panel">
              <canvas ref={sourceCanvasRef} className="source-canvas" aria-hidden="true" />
              <video ref={videoRef} className="camera-video" playsInline muted />
              <canvas ref={handCanvasRef} className="hand-overlay" aria-hidden="true" />
              <canvas
                ref={liveCanvasRef}
                className="camera-canvas live-overlay"
                onClick={handleCanvasClick}
                aria-label="Camera preview. Select the four corners of your drawn keyboard."
              />
              <svg className="calibration-overlay" viewBox="0 0 100 100" preserveAspectRatio="none" aria-hidden="true">
                {points.length > 1 && (
                  <polyline
                    points={points.map((point) => `${point.x * 100},${point.y * 100}`).join(" ")}
                    fill="none"
                    stroke="#a78bfa"
                    strokeWidth="0.45"
                    vectorEffect="non-scaling-stroke"
                  />
                )}
                {points.map((point, index) => (
                  <g key={index}>
                    <circle cx={point.x * 100} cy={point.y * 100} r="1.25" fill="#a78bfa" stroke="#17131f" strokeWidth="0.2" vectorEffect="non-scaling-stroke" />
                    <text x={point.x * 100} y={point.y * 100} textAnchor="middle" dominantBaseline="central" fill="#17131f" fontSize="1.2" fontWeight="700">{index + 1}</text>
                  </g>
                ))}
              </svg>
              {!cameraReady && !cameraError && <div className="camera-placeholder">Starting camera…</div>}
              {cameraError && <div className="camera-placeholder camera-error">{cameraError}</div>}
              {!calibrated && cameraReady && (
                <div className="camera-hint">
                  {points.length < 4
                    ? [
                        "1 · Left end of the black-key edge.",
                        "2 · Right end of the black-key edge.",
                        "3 · Right end of the white-key edge.",
                        "4 · Left end of the white-key edge.",
                      ][points.length]
                    : "Four corners selected. Check the purple outline before detecting."}
                </div>
              )}
            </div>
            <div className={calibrated ? "rectified-panel" : "rectified-panel rectified-hidden"}>
              <p className="eyebrow">RECTIFIED KEYBOARD</p>
              {rectificationError && <p className="rectification-error" role="alert">{rectificationError}</p>}
              <div className="rectified-canvas-wrap">
                <canvas
                  ref={warpedCanvasRef}
                  width={OUTPUT_WIDTH}
                  height={OUTPUT_HEIGHT}
                  className="rectified-canvas"
                />
                <canvas
                  ref={keyboardOverlayRef}
                  width={OUTPUT_WIDTH}
                  height={OUTPUT_HEIGHT}
                  className="keyboard-overlay"
                  aria-hidden="true"
                />
              </div>
            </div>
          </div>

          <aside className="controls-panel">
            {calibrated ? (
              <>
                <p className="eyebrow">DETECTION RESULTS</p>
                <div className="stat"><strong>{keyCount}</strong><span>white key sections</span></div>
                <div className="stat"><strong>{blackKeyCount}</strong><span>black keys spotted</span></div>
                <div className="stat">
                  <strong>{hoveredKeys.length === 0 ? "—" : hoveredKeys.map((key) => key + 1).join(" · ")}</strong>
                  <span>keys under fingertips</span>
                </div>
                <p className="helper-copy">
                  The hand skeleton appears over the camera preview. All five fingertips from each detected hand are projected onto the flattened keyboard to estimate the keys underneath them.
                  {handStatus}
                </p>
                <button className="button button-secondary" onClick={reset}>Calibrate again</button>
              </>
            ) : (
              <>
                <p className="eyebrow">CALIBRATION</p>
                <h3>Select the keyboard corners</h3>
                <p className="helper-copy">
                  Keep the black keys on one side of the drawing. Click the four outer corners in the order shown in the camera hint: first the two ends of the black-key edge, then the two ends of the opposite edge. Left and right refer to what you see in the camera preview.
                </p>
                <ol className="corner-list">
                  {[
                    "Left end · black-key edge",
                    "Right end · black-key edge",
                    "Right end · white-key edge",
                    "Left end · white-key edge",
                  ].map((label, index) => (
                    <li className={points.length > index ? "corner-done" : ""} key={label}>
                      <span>{index + 1}</span>{label}
                    </li>
                  ))}
                </ol>
                <button className="button" onClick={startDetection} disabled={points.length !== 4}>
                  Detect keys <span>↗</span>
                </button>
                <button className="text-button" onClick={reset} disabled={points.length === 0}>Clear points</button>
              </>
            )}
          </aside>
        </div>
      </section>

      <footer className="footer">
        <span>VIRTUAL MUSIC / EXPERIMENT 001</span>
        <span>Hand-drawn keyboard recognition</span>
      </footer>
    </main>
  );
}
