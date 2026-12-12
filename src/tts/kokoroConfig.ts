export const KOKORO_MODEL_ID = "onnx-community/Kokoro-82M-v1.0-ONNX";

export const KOKORO_DEFAULT_VOICE = "af_bella" as const;

export const KOKORO_CONFIRMED_ENGLISH_VOICES = [
  { id: "af_bella", label: "Bella (US)" },
  { id: "af_heart", label: "Heart (US)" },
  { id: "am_michael", label: "Michael (US)" },
  { id: "bf_emma", label: "Emma (UK)" },
] as const;

export type KokoroVoiceId = (typeof KOKORO_CONFIRMED_ENGLISH_VOICES)[number]["id"];

export type KokoroDevice = "webgpu" | "wasm";

export type TtsEngine = "kokoro" | "browser_fallback" | "unsupported";

export type TtsPhase = "idle" | "loading_model" | "generating" | "speaking";

export interface ModelLoadProgress {
  status: string;
  file: string | null;
  progress: number | null;
  loaded: number | null;
  total: number | null;
  device: KokoroDevice | null;
}

export type KokoroWorkerRequest =
  | {
      type: "preload";
    }
  | {
      type: "generate";
      requestId: number;
      text: string;
      voice: KokoroVoiceId;
    }
  | {
      type: "cancel";
      requestId: number;
    };

export type KokoroWorkerResponse =
  | {
      type: "stage";
      requestId: number | null;
      stage: "loading_model" | "generating";
      device: KokoroDevice;
    }
  | {
      type: "progress";
      requestId: number | null;
      status: string;
      file: string | null;
      progress: number | null;
      loaded: number | null;
      total: number | null;
      device: KokoroDevice;
    }
  | {
      type: "ready";
      device: KokoroDevice;
    }
  | {
      type: "preload_error";
      message: string;
    }
  | {
      type: "audio";
      requestId: number;
      pcmBuffer: ArrayBuffer;
      sampleRate: number;
      device: KokoroDevice;
      voice: KokoroVoiceId;
    }
  | {
      type: "error";
      requestId: number;
      message: string;
      initFailed: boolean;
    };

export interface ProgressTrackerState {
  files: Map<string, { loaded: number; total: number }>;
  lastPercent: number;
}

export function createProgressTracker(): ProgressTrackerState {
  return {
    files: new Map(),
    lastPercent: 0,
  };
}

export function updateProgressTracker(
  tracker: ProgressTrackerState,
  event: {
    status?: string;
    file?: string;
    progress?: number;
    loaded?: number;
    total?: number;
  },
  device: KokoroDevice,
): ModelLoadProgress {
  const fileName =
    typeof event.file === "string" && event.file.trim().length > 0
      ? event.file.trim()
      : null;

  if (
    fileName &&
    typeof event.loaded === "number" &&
    typeof event.total === "number" &&
    Number.isFinite(event.loaded) &&
    Number.isFinite(event.total) &&
    event.total > 0
  ) {
    tracker.files.set(fileName, {
      loaded: Math.min(event.loaded, event.total),
      total: event.total,
    });
  } else if (fileName && event.status === "done") {
    const existing = tracker.files.get(fileName);
    if (existing) {
      tracker.files.set(fileName, {
        loaded: existing.total,
        total: existing.total,
      });
    }
  }

  let totalLoaded = 0;
  let totalBytes = 0;
  let hasLargeModelFile = false;
  for (const [name, entry] of tracker.files.entries()) {
    totalLoaded += entry.loaded;
    totalBytes += entry.total;
    if (name.endsWith(".onnx") || entry.total >= 50_000) {
      hasLargeModelFile = true;
    }
  }

  let computedPercent: number | null = null;
  if (hasLargeModelFile && totalBytes > 0) {
    computedPercent = Math.round((totalLoaded / totalBytes) * 100);
  } else if (
    hasLargeModelFile &&
    typeof event.progress === "number" &&
    Number.isFinite(event.progress)
  ) {
    computedPercent = Math.round(event.progress);
  }

  if (computedPercent !== null) {
    const clamped = Math.max(0, Math.min(100, computedPercent));
    tracker.lastPercent = Math.max(tracker.lastPercent, clamped);
  }

  return {
    status: event.status || "progress",
    file: fileName,
    progress: hasLargeModelFile ? tracker.lastPercent : null,
    loaded: totalBytes > 0 ? totalLoaded : null,
    total: totalBytes > 0 ? totalBytes : null,
    device,
  };
}
