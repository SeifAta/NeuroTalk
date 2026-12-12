import { fork, type ChildProcess } from "node:child_process";
import { fileURLToPath } from "node:url";
import type { PhoneticEvidence } from "../src/types/suggestions.ts";

export const PHONEME_MODEL_ID =
  "onnx-community/wav2vec2-lv-60-espeak-cv-ft-ONNX";
export const PHONEME_MODEL_SOURCE = "wav2vec2-lv-60-espeak-cv-ft-onnx-q8";
export const PHONEME_CONFIDENCE_NOTE =
  "Uncalibrated greedy CTC IPA tokens from wav2vec2-lv-60-espeak-cv-ft (q8); supplementary acoustic evidence only, not calibrated for dysarthric speech.";
export const PHONEME_SAMPLE_RATE = 16000;
export const MAX_PHONEME_DURATION_MS = 15000;
export const MAX_PHONEME_SAMPLES =
  (PHONEME_SAMPLE_RATE * MAX_PHONEME_DURATION_MS) / 1000; // 240,000
export const MAX_PHONEME_BYTES = MAX_PHONEME_SAMPLES * 2; // 480,000
export const DEFAULT_PHONEME_TIMEOUT_MS = 6500;
export const DEFAULT_WORKER_INIT_TIMEOUT_MS = 30000;
export const DEFAULT_WORKER_RESTART_COOLDOWN_MS = 1000;
const CHILD_SHUTDOWN_GRACE_MS = 1000;

export type PhonemeFailureCode =
  | "EMPTY_AUDIO"
  | "INVALID_PCM"
  | "INVALID_SAMPLE_RATE"
  | "AUDIO_TOO_LONG"
  | "PHONEME_WORKER_BUSY"
  | "PHONEME_REQUEST_CANCELLED"
  | "PHONEME_TIMEOUT"
  | "PHONEME_WORKER_CRASHED"
  | "PHONEME_UNAVAILABLE"
  | "PHONEME_INFERENCE_FAILED";

export type PhonemeAnalysisResult =
  | {
      ok: true;
      available: true;
      phoneticEvidence: PhoneticEvidence;
      inferenceMs: number;
    }
  | {
      ok: true;
      available: false;
      reason: "empty_output";
      sampleDurationMs: number;
      truncated: boolean;
      inferenceMs: number;
    }
  | {
      ok: false;
      status: number;
      code: PhonemeFailureCode;
      error: string;
    };

export interface PhonemeValidationSuccess {
  ok: true;
  pcmBytes: Uint8Array;
  sampleCount: number;
  sampleDurationMs: number;
}

export interface PhonemeValidationFailure {
  ok: false;
  status: number;
  code: "EMPTY_AUDIO" | "INVALID_PCM" | "INVALID_SAMPLE_RATE" | "AUDIO_TOO_LONG";
  error: string;
}

export function validatePcm16Audio(
  rawPcm: Uint8Array | Buffer | null | undefined,
  sampleRate: number,
): PhonemeValidationSuccess | PhonemeValidationFailure {
  if (!Number.isFinite(sampleRate) || sampleRate !== PHONEME_SAMPLE_RATE) {
    return {
      ok: false,
      status: 400,
      code: "INVALID_SAMPLE_RATE",
      error: `Sample rate must be ${PHONEME_SAMPLE_RATE} Hz.`,
    };
  }

  if (!rawPcm || rawPcm.byteLength === 0) {
    return {
      ok: false,
      status: 400,
      code: "EMPTY_AUDIO",
      error: "Audio payload is empty.",
    };
  }

  if (rawPcm.byteLength % 2 !== 0) {
    return {
      ok: false,
      status: 400,
      code: "INVALID_PCM",
      error: "PCM16 audio payload must contain an even number of bytes.",
    };
  }

  if (rawPcm.byteLength > MAX_PHONEME_BYTES) {
    return {
      ok: false,
      status: 400,
      code: "AUDIO_TOO_LONG",
      error: `Audio exceeds maximum duration of ${MAX_PHONEME_DURATION_MS / 1000} seconds (${MAX_PHONEME_BYTES} bytes).`,
    };
  }

  const sampleCount = rawPcm.byteLength / 2;
  const sampleDurationMs = Math.round((sampleCount / PHONEME_SAMPLE_RATE) * 1000);
  return {
    ok: true,
    pcmBytes: rawPcm,
    sampleCount,
    sampleDurationMs,
  };
}

export function normalizeIpaSequence(rawIpa: string): {
  ipaSequence: string;
  tokenCount: number;
} {
  const cleaned = rawIpa
    .replace(/<\/?s>|<pad>|<unk>|\|/gi, " ")
    .replace(/\s+/g, " ")
    .trim();
  if (!cleaned) {
    return { ipaSequence: "", tokenCount: 0 };
  }
  const tokens = cleaned.split(" ").filter(Boolean);
  return {
    ipaSequence: tokens.join(" "),
    tokenCount: tokens.length,
  };
}

export interface WorkerMessageFromChild {
  type: "ready" | "init_error" | "result" | "error";
  loadMs?: number;
  vocabSize?: number;
  jobId?: number;
  ipaSequence?: string;
  tokenCount?: number;
  sampleDurationMs?: number;
  truncated?: boolean;
  inferenceMs?: number;
  error?: string;
}

export interface PhonemeWorkerLike {
  pid?: number;
  connected?: boolean;
  send?(message: unknown): boolean;
  postMessage?(
    value: unknown,
    transferList?: ReadonlyArray<ArrayBuffer>,
  ): void;
  on(event: "message", listener: (msg: WorkerMessageFromChild) => void): this;
  on(event: "error", listener: (err: Error) => void): this;
  on(
    event: "exit",
    listener: (code: number | null, signal?: NodeJS.Signals | null) => void,
  ): this;
  once?(
    event: "exit",
    listener: (code: number | null, signal?: NodeJS.Signals | null) => void,
  ): this;
  kill?(signal?: NodeJS.Signals | number): boolean;
  disconnect?(): void;
  terminate?(): Promise<number>;
}

export interface PhonemeServiceOptions {
  modelId?: string;
  timeoutMs?: number;
  initTimeoutMs?: number;
  restartCooldownMs?: number;
  workerFactory?: (modelId: string) => PhonemeWorkerLike;
}

export interface AnalyzePcmOptions {
  sampleRate?: number;
  truncated?: boolean;
  timeoutMs?: number;
  signal?: AbortSignal;
}

export interface PhonemeServiceStats {
  workerSpawns: number;
  workerReady: boolean;
  workerPid: number | null;
  busy: boolean;
  completedJobs: number;
  discardedCancelledJobs: number;
  busyRejections: number;
  crashCount: number;
}

export interface PhonemeService {
  analyzePcm(
    rawPcm: Uint8Array | Buffer | null | undefined,
    options?: AnalyzePcmOptions,
  ): Promise<PhonemeAnalysisResult>;
  warmup(): Promise<boolean>;
  shutdown(): Promise<void>;
  getStats(): PhonemeServiceStats;
}

function defaultWorkerFactory(modelId: string): PhonemeWorkerLike {
  const workerPath = fileURLToPath(
    new URL("./phonemeWorker.mjs", import.meta.url),
  );
  const child: ChildProcess = fork(workerPath, [], {
    execArgv: [],
    serialization: "advanced",
    stdio: ["ignore", "pipe", "pipe", "ipc"],
    env: {
      ...process.env,
      NEUROTALK_PHONEME_MODEL_ID: modelId,
    },
  });

  // Forward child process stderr diagnostics (e.g. OOM / bad_alloc) without affecting IPC
  child.stderr?.on("data", (chunk: Buffer) => {
    const text = chunk.toString("utf8").trim();
    if (text) {
      console.error("[phoneme-child stderr]", text.slice(0, 600));
    }
  });

  // Drain stdout if anything writes to it so the pipe never stalls
  child.stdout?.on("data", () => {});

  return child as unknown as PhonemeWorkerLike;
}

function sendToChild(child: PhonemeWorkerLike, payload: unknown): void {
  if (typeof child.send === "function") {
    const accepted = child.send(payload);
    if (!accepted && child.connected === false) {
      throw new Error("Phonetic child process IPC channel is disconnected.");
    }
    return;
  }
  if (typeof child.postMessage === "function") {
    child.postMessage(payload);
    return;
  }
  throw new Error("Phonetic worker transport does not support IPC messaging.");
}

async function terminateChildProcess(child: PhonemeWorkerLike): Promise<void> {
  if (typeof child.terminate === "function") {
    try {
      await child.terminate();
    } catch {
      // Ignore termination errors during cleanup
    }
    return;
  }

  if (typeof child.kill !== "function") {
    return;
  }

  const exitPromise = new Promise<void>((resolve) => {
    let settled = false;
    const finish = () => {
      if (settled) return;
      settled = true;
      clearTimeout(graceTimer);
      resolve();
    };

    const graceTimer = setTimeout(() => {
      try {
        child.kill?.("SIGKILL");
      } catch {
        // Ignore if already exited
      }
      finish();
    }, CHILD_SHUTDOWN_GRACE_MS);
    graceTimer.unref?.();

    if (typeof child.once === "function") {
      child.once("exit", finish);
    } else {
      child.on("exit", finish);
    }
  });

  try {
    if (child.connected && typeof child.disconnect === "function") {
      child.disconnect();
    }
  } catch {
    // Ignore disconnect errors
  }

  try {
    const signaled = child.kill("SIGTERM");
    if (!signaled) {
      return;
    }
  } catch {
    return;
  }

  await exitPromise;
}

function waitForPromiseWithAbortAndTimeout<T>(
  promise: Promise<T>,
  timeoutMs: number,
  signal?: AbortSignal,
): Promise<T> {
  // Prevent unhandled rejection if caller aborts or times out first
  promise.catch(() => {});

  if (signal?.aborted) {
    return Promise.reject(
      Object.assign(new Error("Phonetic request was cancelled."), {
        kind: "cancelled",
      }),
    );
  }

  return new Promise<T>((resolve, reject) => {
    let settled = false;
    let timer: ReturnType<typeof setTimeout> | undefined;

    const cleanup = () => {
      if (timer !== undefined) {
        clearTimeout(timer);
        timer = undefined;
      }
      if (signal) {
        signal.removeEventListener("abort", onAbort);
      }
    };

    const onAbort = () => {
      if (settled) return;
      settled = true;
      cleanup();
      reject(
        Object.assign(new Error("Phonetic request was cancelled."), {
          kind: "cancelled",
        }),
      );
    };

    if (Number.isFinite(timeoutMs) && timeoutMs > 0) {
      timer = setTimeout(() => {
        if (settled) return;
        settled = true;
        cleanup();
        reject(
          Object.assign(new Error("Phonetic inference timed out."), {
            kind: "timeout",
          }),
        );
      }, timeoutMs);
    }

    signal?.addEventListener("abort", onAbort, { once: true });

    promise.then(
      (value) => {
        if (settled) return;
        settled = true;
        cleanup();
        resolve(value);
      },
      (err) => {
        if (settled) return;
        settled = true;
        cleanup();
        reject(err);
      },
    );
  });
}

export function createPhonemeService(
  options?: PhonemeServiceOptions,
): PhonemeService {
  const modelId = options?.modelId ?? PHONEME_MODEL_ID;
  const defaultTimeoutMs = options?.timeoutMs ?? DEFAULT_PHONEME_TIMEOUT_MS;
  const initTimeoutMs = options?.initTimeoutMs ?? DEFAULT_WORKER_INIT_TIMEOUT_MS;
  const restartCooldownMs =
    options?.restartCooldownMs ?? DEFAULT_WORKER_RESTART_COOLDOWN_MS;
  const workerFactory = options?.workerFactory ?? defaultWorkerFactory;

  let worker: PhonemeWorkerLike | null = null;
  let workerReady = false;
  let shuttingDown = false;
  let lastFailureAt = 0;
  let nextJobId = 1;

  let initPromise: Promise<void> | null = null;
  let resolveInit: (() => void) | null = null;
  let rejectInit: ((err: Error) => void) | null = null;

  let activeJob: {
    jobId: number;
    truncated: boolean;
    sampleDurationMs: number;
    callerSettled: boolean;
    finishCaller: (res: PhonemeAnalysisResult) => void;
    cleanup: () => void;
  } | null = null;

  const stats = {
    workerSpawns: 0,
    completedJobs: 0,
    discardedCancelledJobs: 0,
    busyRejections: 0,
    crashCount: 0,
  };

  function teardownWorkerState(reason: string, isCrash: boolean): void {
    if (isCrash) {
      stats.crashCount += 1;
      lastFailureAt = Date.now();
    }

    workerReady = false;
    worker = null;

    if (rejectInit) {
      const reject = rejectInit;
      resolveInit = null;
      rejectInit = null;
      initPromise = null;
      reject(new Error(reason));
    } else {
      initPromise = null;
    }

    if (activeJob) {
      const job = activeJob;
      activeJob = null;
      job.cleanup();
      if (!job.callerSettled) {
        job.callerSettled = true;
        job.finishCaller({
          ok: false,
          status: 503,
          code: isCrash ? "PHONEME_WORKER_CRASHED" : "PHONEME_UNAVAILABLE",
          error: reason,
        });
      }
    }
  }

  function spawnPersistentWorker(): PhonemeWorkerLike {
    const child = workerFactory(modelId);
    stats.workerSpawns += 1;
    worker = child;
    workerReady = false;

    child.on("message", (msg) => {
      if (worker !== child || !msg || typeof msg !== "object") {
        return;
      }

      if (msg.type === "ready") {
        workerReady = true;
        if (resolveInit) {
          const resolve = resolveInit;
          resolveInit = null;
          rejectInit = null;
          resolve();
        }
        return;
      }

      if (msg.type === "init_error") {
        const message =
          typeof msg.error === "string" && msg.error.trim()
            ? msg.error.trim()
            : "Failed to initialize phonetic model.";
        lastFailureAt = Date.now();
        // Terminate partially initialized child so native/V8 allocations are released
        teardownWorkerState(message, false);
        void terminateChildProcess(child);
        return;
      }

      if (msg.type === "result" || msg.type === "error") {
        if (!activeJob || activeJob.jobId !== msg.jobId) {
          return;
        }

        const job = activeJob;
        activeJob = null;
        job.cleanup();

        if (job.callerSettled) {
          // Caller timed out or cancelled while synchronous ORT inference was running.
          // Preserve the warm child process and silently discard the stale result.
          return;
        }

        job.callerSettled = true;
        if (msg.type === "error") {
          job.finishCaller({
            ok: false,
            status: 500,
            code: "PHONEME_INFERENCE_FAILED",
            error:
              typeof msg.error === "string" && msg.error.trim()
                ? msg.error.trim()
                : "Phonetic inference failed.",
          });
          return;
        }

        stats.completedJobs += 1;
        const normalized = normalizeIpaSequence(
          typeof msg.ipaSequence === "string" ? msg.ipaSequence : "",
        );
        const inferenceMs =
          typeof msg.inferenceMs === "number" && Number.isFinite(msg.inferenceMs)
            ? Math.max(0, Math.round(msg.inferenceMs))
            : 0;
        const sampleDurationMs =
          typeof msg.sampleDurationMs === "number" &&
          Number.isFinite(msg.sampleDurationMs)
            ? Math.max(0, Math.round(msg.sampleDurationMs))
            : job.sampleDurationMs;

        if (!normalized.ipaSequence || normalized.tokenCount === 0) {
          job.finishCaller({
            ok: true,
            available: false,
            reason: "empty_output",
            sampleDurationMs,
            truncated: job.truncated,
            inferenceMs,
          });
          return;
        }

        job.finishCaller({
          ok: true,
          available: true,
          phoneticEvidence: {
            ipaSequence: normalized.ipaSequence,
            tokenCount: normalized.tokenCount,
            sampleDurationMs,
            truncated: job.truncated,
            source: PHONEME_MODEL_SOURCE,
            confidenceNote: PHONEME_CONFIDENCE_NOTE,
          },
          inferenceMs,
        });
      }
    });

    child.on("error", (err) => {
      if (worker !== child) return;
      teardownWorkerState(
        err?.message || "Phonetic child process encountered an unexpected error.",
        true,
      );
      void terminateChildProcess(child);
    });

    child.on("exit", (code, exitSignal) => {
      if (worker !== child) return;
      if (shuttingDown) {
        teardownWorkerState("Phonetic child process shut down.", false);
        return;
      }
      const exitDetail = exitSignal
        ? `signal ${exitSignal}`
        : `code ${code}`;
      teardownWorkerState(
        `Phonetic child process exited unexpectedly (${exitDetail}).`,
        true,
      );
    });

    return child;
  }

  function ensureWorkerInitialized(): Promise<void> {
    if (shuttingDown) {
      return Promise.reject(new Error("Phonetic service is shutting down."));
    }
    if (worker && workerReady) {
      return Promise.resolve();
    }
    if (initPromise) {
      return initPromise;
    }

    if (
      lastFailureAt > 0 &&
      restartCooldownMs > 0 &&
      Date.now() - lastFailureAt < restartCooldownMs
    ) {
      return Promise.reject(
        new Error("Phonetic child process is cooling down after a recent failure."),
      );
    }

    const child = worker ?? spawnPersistentWorker();
    initPromise = new Promise<void>((resolve, reject) => {
      resolveInit = resolve;
      rejectInit = reject;
    });
    initPromise.catch(() => {});

    try {
      sendToChild(child, { type: "init" });
    } catch (err) {
      teardownWorkerState(
        err instanceof Error ? err.message : "Failed to message child process.",
        true,
      );
      void terminateChildProcess(child);
    }

    return initPromise;
  }

  async function warmup(): Promise<boolean> {
    try {
      await waitForPromiseWithAbortAndTimeout(
        ensureWorkerInitialized(),
        initTimeoutMs,
      );
      return true;
    } catch {
      return false;
    }
  }

  async function analyzePcm(
    rawPcm: Uint8Array | Buffer | null | undefined,
    reqOptions?: AnalyzePcmOptions,
  ): Promise<PhonemeAnalysisResult> {
    const sampleRate = reqOptions?.sampleRate ?? PHONEME_SAMPLE_RATE;
    const truncated = Boolean(reqOptions?.truncated);
    const signal = reqOptions?.signal;
    const timeoutMs =
      typeof reqOptions?.timeoutMs === "number" &&
      Number.isFinite(reqOptions.timeoutMs) &&
      reqOptions.timeoutMs > 0
        ? Math.min(reqOptions.timeoutMs, defaultTimeoutMs)
        : defaultTimeoutMs;

    const validation = validatePcm16Audio(rawPcm, sampleRate);
    if (!validation.ok) {
      return validation;
    }

    if (signal?.aborted) {
      stats.discardedCancelledJobs += 1;
      return {
        ok: false,
        status: 499,
        code: "PHONEME_REQUEST_CANCELLED",
        error: "Phonetic analysis request was cancelled before start.",
      };
    }

    if (shuttingDown) {
      return {
        ok: false,
        status: 503,
        code: "PHONEME_UNAVAILABLE",
        error: "Phonetic service is shutting down.",
      };
    }

    if (activeJob !== null) {
      stats.busyRejections += 1;
      return {
        ok: false,
        status: 503,
        code: "PHONEME_WORKER_BUSY",
        error: "Phonetic worker is busy with another utterance.",
      };
    }

    const startTime = Date.now();
    try {
      await waitForPromiseWithAbortAndTimeout(
        ensureWorkerInitialized(),
        Math.min(timeoutMs, initTimeoutMs),
        signal,
      );
    } catch (err) {
      const kind = (err as { kind?: string })?.kind;
      if (kind === "cancelled") {
        stats.discardedCancelledJobs += 1;
        return {
          ok: false,
          status: 499,
          code: "PHONEME_REQUEST_CANCELLED",
          error: "Phonetic analysis request was cancelled before inference.",
        };
      }
      if (kind === "timeout") {
        return {
          ok: false,
          status: 504,
          code: "PHONEME_TIMEOUT",
          error: "Phonetic model initialization did not finish within budget.",
        };
      }
      return {
        ok: false,
        status: 503,
        code: "PHONEME_UNAVAILABLE",
        error:
          err instanceof Error ? err.message : "Phonetic worker unavailable.",
      };
    }

    // Re-check cancellation and single-flight occupancy after awaiting init
    if (signal?.aborted) {
      stats.discardedCancelledJobs += 1;
      return {
        ok: false,
        status: 499,
        code: "PHONEME_REQUEST_CANCELLED",
        error: "Phonetic analysis request was cancelled before dispatch.",
      };
    }

    if (activeJob !== null || !worker || !workerReady) {
      if (activeJob !== null) {
        stats.busyRejections += 1;
        return {
          ok: false,
          status: 503,
          code: "PHONEME_WORKER_BUSY",
          error: "Phonetic worker is busy with another utterance.",
        };
      }
      return {
        ok: false,
        status: 503,
        code: "PHONEME_UNAVAILABLE",
        error: "Phonetic worker is unavailable.",
      };
    }

    const elapsedMs = Date.now() - startTime;
    const remainingMs = timeoutMs - elapsedMs;
    if (remainingMs <= 10) {
      return {
        ok: false,
        status: 504,
        code: "PHONEME_TIMEOUT",
        error: "Phonetic analysis budget expired before inference.",
      };
    }

    const jobId = nextJobId++;

    return await new Promise<PhonemeAnalysisResult>((resolve) => {
      let timer: ReturnType<typeof setTimeout> | undefined;

      const cleanup = () => {
        if (timer !== undefined) {
          clearTimeout(timer);
          timer = undefined;
        }
        if (signal) {
          signal.removeEventListener("abort", onAbort);
        }
      };

      const onAbort = () => {
        if (!activeJob || activeJob.jobId !== jobId || activeJob.callerSettled) {
          return;
        }
        activeJob.callerSettled = true;
        stats.discardedCancelledJobs += 1;
        cleanup();
        // Keep activeJob assigned until child replies so child isn't double-booked
        // or killed/reloaded for an ordinary cancellation.
        resolve({
          ok: false,
          status: 499,
          code: "PHONEME_REQUEST_CANCELLED",
          error: "Phonetic analysis request was cancelled.",
        });
      };

      timer = setTimeout(() => {
        if (!activeJob || activeJob.jobId !== jobId || activeJob.callerSettled) {
          return;
        }
        activeJob.callerSettled = true;
        stats.discardedCancelledJobs += 1;
        cleanup();
        resolve({
          ok: false,
          status: 504,
          code: "PHONEME_TIMEOUT",
          error: "Phonetic analysis exceeded timeout budget.",
        });
      }, remainingMs);

      signal?.addEventListener("abort", onAbort, { once: true });

      activeJob = {
        jobId,
        truncated,
        sampleDurationMs: validation.sampleDurationMs,
        callerSettled: false,
        finishCaller: resolve,
        cleanup,
      };

      try {
        // Sent via V8 structured clone IPC (serialization: "advanced") without JSON expansion
        sendToChild(worker!, {
          type: "infer",
          jobId,
          pcmBuffer: validation.pcmBytes,
          sampleRate,
          truncated,
        });
      } catch (err) {
        const failedChild = worker;
        teardownWorkerState(
          err instanceof Error
            ? err.message
            : "Failed to dispatch phonetic inference to child process.",
          true,
        );
        if (failedChild) {
          void terminateChildProcess(failedChild);
        }
      }
    });
  }

  async function shutdown(): Promise<void> {
    shuttingDown = true;
    const child = worker;
    teardownWorkerState("Phonetic service shut down.", false);
    if (child) {
      await terminateChildProcess(child);
    }
  }

  return {
    analyzePcm,
    warmup,
    shutdown,
    getStats: () => ({
      workerSpawns: stats.workerSpawns,
      workerReady,
      workerPid: typeof worker?.pid === "number" ? worker.pid : null,
      busy: activeJob !== null,
      completedJobs: stats.completedJobs,
      discardedCancelledJobs: stats.discardedCancelledJobs,
      busyRejections: stats.busyRejections,
      crashCount: stats.crashCount,
    }),
  };
}

let sharedPhonemeService: PhonemeService | null = null;

export function getSharedPhonemeService(): PhonemeService {
  if (!sharedPhonemeService) {
    sharedPhonemeService = createPhonemeService();
  }
  return sharedPhonemeService;
}
