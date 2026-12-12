import { KokoroTTS } from "kokoro-js";
import {
  createProgressTracker,
  KOKORO_MODEL_ID,
  updateProgressTracker,
  type KokoroDevice,
  type KokoroWorkerRequest,
  type KokoroWorkerResponse,
} from "../tts/kokoroConfig";

interface WorkerScopeLike {
  onmessage: ((event: MessageEvent<KokoroWorkerRequest>) => void) | null;
  postMessage: (message: KokoroWorkerResponse, transfer?: Transferable[]) => void;
}

const workerScope = globalThis as unknown as WorkerScopeLike;

let ttsInstance: KokoroTTS | null = null;
let ttsDevice: KokoroDevice | null = null;
let initPromise: Promise<{ tts: KokoroTTS; device: KokoroDevice }> | null = null;
let latestRequestedId = 0;
const cancelledRequestIds = new Set<number>();
let workQueue: Promise<void> = Promise.resolve();

function post(message: KokoroWorkerResponse, transfer?: Transferable[]) {
  if (transfer && transfer.length > 0) {
    workerScope.postMessage(message, transfer);
  } else {
    workerScope.postMessage(message);
  }
}

function getActiveRequestId(fallback: number | null): number | null {
  if (latestRequestedId > 0 && !cancelledRequestIds.has(latestRequestedId)) {
    return latestRequestedId;
  }
  return fallback;
}

async function hasWebGpuAdapter(): Promise<boolean> {
  try {
    const nav = globalThis.navigator as
      | (Navigator & {
          gpu?: { requestAdapter: () => Promise<unknown | null> };
        })
      | undefined;
    if (!nav?.gpu || typeof nav.gpu.requestAdapter !== "function") {
      return false;
    }
    const adapter = await nav.gpu.requestAdapter();
    return Boolean(adapter);
  } catch {
    return false;
  }
}

async function loadModelWithDevice(
  device: KokoroDevice,
  requestIdProvider: () => number | null,
): Promise<{ tts: KokoroTTS; device: KokoroDevice }> {
  const dtype = device === "webgpu" ? "fp32" : "q8";
  const tracker = createProgressTracker();

  const tts = await KokoroTTS.from_pretrained(KOKORO_MODEL_ID, {
    dtype,
    device,
    progress_callback: (event: {
      status?: string;
      file?: string;
      progress?: number;
      loaded?: number;
      total?: number;
    }) => {
      const normalized = updateProgressTracker(tracker, event, device);
      post({
        type: "progress",
        requestId: requestIdProvider(),
        status: normalized.status,
        file: normalized.file,
        progress: normalized.progress,
        loaded: normalized.loaded,
        total: normalized.total,
        device,
      });
    },
  });

  return { tts, device };
}

async function ensureKokoroInitialized(
  requestId: number | null,
): Promise<{ tts: KokoroTTS; device: KokoroDevice }> {
  if (ttsInstance && ttsDevice) {
    return { tts: ttsInstance, device: ttsDevice };
  }

  if (initPromise) {
    return initPromise;
  }

  initPromise = (async () => {
    const webGpuAvailable = await hasWebGpuAdapter();
    const initialDevice: KokoroDevice = webGpuAvailable ? "webgpu" : "wasm";

    post({
      type: "stage",
      requestId: getActiveRequestId(requestId),
      stage: "loading_model",
      device: initialDevice,
    });

    if (webGpuAvailable) {
      try {
        const loaded = await loadModelWithDevice("webgpu", () =>
          getActiveRequestId(requestId),
        );
        ttsInstance = loaded.tts;
        ttsDevice = loaded.device;
        post({ type: "ready", device: loaded.device });
        return loaded;
      } catch (webGpuError) {
        console.warn(
          "[Kokoro TTS] WebGPU initialization failed; falling back to WASM (q8).",
          webGpuError,
        );
      }
    }

    post({
      type: "stage",
      requestId: getActiveRequestId(requestId),
      stage: "loading_model",
      device: "wasm",
    });

    const loaded = await loadModelWithDevice("wasm", () =>
      getActiveRequestId(requestId),
    );
    ttsInstance = loaded.tts;
    ttsDevice = loaded.device;
    post({ type: "ready", device: loaded.device });
    return loaded;
  })().catch((err) => {
    initPromise = null;
    throw err;
  });

  return initPromise;
}

async function handlePreloadRequest() {
  try {
    await ensureKokoroInitialized(null);
  } catch (err) {
    const message =
      err instanceof Error
        ? err.message
        : "Failed to preload local Kokoro speech model.";
    post({
      type: "preload_error",
      message,
    });
  }
}

function extractTransferableBuffer(audio: Float32Array): ArrayBuffer {
  if (
    audio.buffer instanceof ArrayBuffer &&
    audio.byteOffset === 0 &&
    audio.byteLength === audio.buffer.byteLength
  ) {
    return audio.buffer;
  }
  return audio.slice().buffer;
}

async function handleGenerateRequest(
  request: Extract<KokoroWorkerRequest, { type: "generate" }>,
) {
  if (
    cancelledRequestIds.has(request.requestId) ||
    request.requestId !== latestRequestedId
  ) {
    return;
  }

  let loaded: { tts: KokoroTTS; device: KokoroDevice };
  try {
    loaded = await ensureKokoroInitialized(request.requestId);
  } catch (err) {
    const message =
      err instanceof Error
        ? err.message
        : "Failed to initialize local Kokoro speech model.";
    post({
      type: "error",
      requestId: request.requestId,
      message,
      initFailed: true,
    });
    return;
  }

  if (
    cancelledRequestIds.has(request.requestId) ||
    request.requestId !== latestRequestedId
  ) {
    return;
  }

  post({
    type: "stage",
    requestId: request.requestId,
    stage: "generating",
    device: loaded.device,
  });

  try {
    const rawAudio = await loaded.tts.generate(request.text, {
      voice: request.voice,
    });

    if (
      cancelledRequestIds.has(request.requestId) ||
      request.requestId !== latestRequestedId
    ) {
      return;
    }

    const buffer = extractTransferableBuffer(rawAudio.audio);
    post(
      {
        type: "audio",
        requestId: request.requestId,
        pcmBuffer: buffer,
        sampleRate: rawAudio.sampling_rate || 24000,
        device: loaded.device,
        voice: request.voice,
      },
      [buffer],
    );
  } catch (err) {
    if (
      cancelledRequestIds.has(request.requestId) ||
      request.requestId !== latestRequestedId
    ) {
      return;
    }
    const message =
      err instanceof Error ? err.message : "Speech generation failed.";
    post({
      type: "error",
      requestId: request.requestId,
      message,
      initFailed: false,
    });
  }
}

workerScope.onmessage = (event: MessageEvent<KokoroWorkerRequest>) => {
  const message = event.data;
  if (!message) return;

  if (message.type === "preload") {
    void handlePreloadRequest();
    return;
  }

  if (message.type === "cancel") {
    cancelledRequestIds.add(message.requestId);
    if (cancelledRequestIds.size > 100) {
      const oldest = cancelledRequestIds.values().next().value;
      if (oldest !== undefined) {
        cancelledRequestIds.delete(oldest);
      }
    }
    return;
  }

  if (message.type === "generate") {
    latestRequestedId = Math.max(latestRequestedId, message.requestId);
    workQueue = workQueue.then(() => handleGenerateRequest(message));
  }
};
