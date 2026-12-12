import test from "node:test";
import assert from "node:assert/strict";
import { fork } from "node:child_process";
import { EventEmitter } from "node:events";
import fs from "node:fs";
import type { AddressInfo } from "node:net";
import os from "node:os";
import path from "node:path";
import { createApiApp } from "../server.ts";
import {
  createPhonemeService,
  MAX_PHONEME_BYTES,
  normalizeIpaSequence,
  PHONEME_CONFIDENCE_NOTE,
  PHONEME_MODEL_SOURCE,
  PHONEME_SAMPLE_RATE,
  validatePcm16Audio,
  type PhonemeWorkerLike,
  type WorkerMessageFromChild,
} from "../server/phonemeService.ts";
import {
  buildGeminiRequestConfig,
  formatAcousticEvidenceForPrompt,
  formatConversationForPrompt,
} from "../server/suggestionService.ts";
import {
  buildPhonemeCacheKey,
  CLIENT_SUGGESTION_TOTAL_BUDGET_MS,
  computePhonemeWaitBudgetMs,
  MAX_PHONEME_CLIENT_WAIT_MS,
  MIN_GEMINI_RESERVE_MS,
  resolvePhoneticEvidenceForTurn,
} from "../src/hooks/useResponseSuggestions.ts";
import type { ContinuationAudioResult } from "../src/hooks/useSpeechTranscription.ts";
import type {
  ConversationTurn,
  PhoneticEvidence,
  SuggestionTargetTurn,
} from "../src/types/suggestions.ts";

class MockPhonemeWorker extends EventEmitter implements PhonemeWorkerLike {
  terminated = false;
  postedMessages: unknown[] = [];
  onMessageReceived?: (msg: { type: string; jobId?: number; truncated?: boolean }) => void;

  postMessage(value: unknown): void {
    const msg = value as { type: string; jobId?: number; truncated?: boolean };
    this.postedMessages.push(msg);
    this.onMessageReceived?.(msg);
  }

  emitWorkerMessage(msg: WorkerMessageFromChild): void {
    this.emit("message", msg);
  }

  async terminate(): Promise<number> {
    this.terminated = true;
    return 0;
  }
}

function toBody(buf: Buffer): ArrayBuffer {
  return new Uint8Array(buf).buffer;
}

function makeSyntheticSpeechPcm16(durationMs = 2000): Buffer {
  const sampleCount = Math.round((PHONEME_SAMPLE_RATE * durationMs) / 1000);
  const buf = Buffer.alloc(sampleCount * 2);
  for (let i = 0; i < sampleCount; i += 1) {
    const t = i / PHONEME_SAMPLE_RATE;
    const env = Math.sin(Math.PI * 2 * t * 2.5) > 0 ? 1 : 0.05;
    const f0 = 130 + 40 * Math.sin(2 * Math.PI * 1.2 * t);
    const sig =
      env *
      (0.4 * Math.sin(2 * Math.PI * f0 * t) +
        0.25 * Math.sin(2 * Math.PI * 550 * t) +
        0.15 * Math.sin(2 * Math.PI * 1450 * t));
    const clamped = Math.max(-32767, Math.min(32767, Math.round(sig * 20000)));
    buf.writeInt16LE(clamped, i * 2);
  }
  return buf;
}

function makeSampleTurn(text = "I want water please."): ConversationTurn {
  return {
    turnKey: "1:0",
    role: "user",
    text,
    timestamp: "12:00:00",
    isFinal: true,
    acousticMetadata: {
      wordCount: 4,
      durationMs: 2000,
      avgWordConfidence: 0.58,
      minWordConfidence: 0.42,
      lowConfidenceWords: ["water"],
    },
  };
}

function makeSampleTargetTurn(overrides?: Partial<SuggestionTargetTurn>): SuggestionTargetTurn {
  return {
    turnKey: "1:0",
    turnNumber: 1,
    contributingTurnKeys: ["1:0"],
    text: "I want waiter.",
    timestamp: "12:00:00",
    ...overrides,
  };
}

function makePhoneticEvidence(overrides?: Partial<PhoneticEvidence>): PhoneticEvidence {
  return {
    ipaSequence: "aɪ w ɑː n t w ɔː t ɚ",
    tokenCount: 9,
    sampleDurationMs: 2000,
    truncated: false,
    source: PHONEME_MODEL_SOURCE,
    confidenceNote: PHONEME_CONFIDENCE_NOTE,
    ...overrides,
  };
}

// ---------------------------------------------------------------------------
// 1. Real child_process + ONNX model loading, output, silence & non-blocking
// ---------------------------------------------------------------------------

test("3C-2.1 Real persistent child process loads q8 model once, extracts IPA, handles silence, does not block Express, and terminates on shutdown", async () => {
  const phonemeService = createPhonemeService();
  const app = createApiApp({ phonemeService });
  const server = await new Promise<ReturnType<typeof app.listen>>((resolve) => {
    const s = app.listen(0, "127.0.0.1", () => resolve(s));
  });

  try {
    const { port } = server.address() as AddressInfo;
    const baseUrl = `http://127.0.0.1:${port}`;

    // Health check responds immediately even before model load
    const health0 = await fetch(`${baseUrl}/api/health`);
    assert.equal(health0.status, 200);

    // Real speech-like 16 kHz PCM16 through POST /api/phonemes
    const speechPcm = makeSyntheticSpeechPcm16(2000);
    const phonemePromise = fetch(`${baseUrl}/api/phonemes`, {
      method: "POST",
      headers: {
        "Content-Type": "application/octet-stream",
        "X-Turn-Key": "1:0",
        "X-Utterance-Ids": "1:0",
        "X-Audio-Sample-Rate": "16000",
        "X-Audio-Truncated": "false",
      },
      body: toBody(speechPcm),
    });

    // While worker initializes & runs inference, Express /api/health must remain non-blocking
    const healthDuringT0 = Date.now();
    const healthDuring = await fetch(`${baseUrl}/api/health`);
    const healthElapsedMs = Date.now() - healthDuringT0;
    assert.equal(healthDuring.status, 200);
    assert.ok(
      healthElapsedMs < 500,
      `Expected non-blocking /api/health during ONNX work, took ${healthElapsedMs}ms`,
    );

    const speechRes = await phonemePromise;
    assert.equal(speechRes.status, 200);
    const speechJson = (await speechRes.json()) as {
      available: boolean;
      turnKey: string;
      utteranceIds: string[];
      phoneticEvidence: PhoneticEvidence | null;
    };
    assert.equal(speechJson.available, true);
    assert.equal(speechJson.turnKey, "1:0");
    assert.deepEqual(speechJson.utteranceIds, ["1:0"]);
    assert.ok(speechJson.phoneticEvidence);
    assert.ok(speechJson.phoneticEvidence.ipaSequence.length > 0);
    assert.ok(speechJson.phoneticEvidence.tokenCount >= 1);
    assert.equal(speechJson.phoneticEvidence.sampleDurationMs, 2000);
    assert.equal(speechJson.phoneticEvidence.truncated, false);
    assert.equal(speechJson.phoneticEvidence.source, PHONEME_MODEL_SOURCE);
    assert.match(
      speechJson.phoneticEvidence.confidenceNote,
      /not calibrated for dysarthric speech/i,
    );

    // Silence must cleanly return available: false, reason: "empty_output"
    const silencePcm = Buffer.alloc(PHONEME_SAMPLE_RATE * 2);
    const silenceRes = await fetch(`${baseUrl}/api/phonemes`, {
      method: "POST",
      headers: {
        "Content-Type": "application/octet-stream",
        "X-Turn-Key": "1:1",
        "X-Audio-Sample-Rate": "16000",
        "X-Audio-Truncated": "true",
      },
      body: toBody(silencePcm),
    });
    assert.equal(silenceRes.status, 200);
    const silenceJson = (await silenceRes.json()) as {
      available: boolean;
      reason: string;
      truncated: boolean;
      phoneticEvidence: null;
    };
    assert.equal(silenceJson.available, false);
    assert.equal(silenceJson.reason, "empty_output");
    assert.equal(silenceJson.truncated, true);
    assert.equal(silenceJson.phoneticEvidence, null);

    // Model loaded strictly once across multiple inferences in an isolated OS child process
    const stats = phonemeService.getStats();
    assert.equal(stats.workerSpawns, 1);
    assert.equal(stats.workerReady, true);
    assert.equal(stats.busy, false);
    assert.equal(typeof stats.workerPid, "number");
    assert.notEqual(stats.workerPid, process.pid);

    const spawnedPid = stats.workerPid!;
    await phonemeService.shutdown();
    assert.equal(phonemeService.getStats().workerPid, null);
    assert.throws(() => process.kill(spawnedPid, 0), /ESRCH|EPERM/);
  } finally {
    await phonemeService.shutdown();
    server.closeAllConnections?.();
    await new Promise<void>((resolve) => server.close(() => resolve()));
  }
});

// ---------------------------------------------------------------------------
// 2. Output normalization & PCM validation & HTTP parser boundaries
// ---------------------------------------------------------------------------

test("3C-2.2 IPA normalization strips CTC special tokens and collapses whitespace", () => {
  const res = normalizeIpaSequence("<s> <pad> aɪ   |  w ɑː n t <unk> </s>");
  assert.equal(res.ipaSequence, "aɪ w ɑː n t");
  assert.equal(res.tokenCount, 5);

  const empty = normalizeIpaSequence("  <pad> <s> </s> | ");
  assert.equal(empty.ipaSequence, "");
  assert.equal(empty.tokenCount, 0);
});

test("3C-2.3 POST /api/phonemes validates PCM, headers, 15s cap, truncation, and preserves /api/suggestions 100kb limit", async () => {
  const mockWorker = new MockPhonemeWorker();
  mockWorker.onMessageReceived = (msg) => {
    if (msg.type === "init") {
      mockWorker.emitWorkerMessage({ type: "ready", loadMs: 10, vocabSize: 392 });
    } else if (msg.type === "infer") {
      mockWorker.emitWorkerMessage({
        type: "result",
        jobId: msg.jobId,
        ipaSequence: "w ɔː t ɚ",
        tokenCount: 4,
        sampleDurationMs: 1000,
        truncated: Boolean(msg.truncated),
        inferenceMs: 5,
      });
    }
  };

  const phonemeService = createPhonemeService({
    workerFactory: () => mockWorker,
  });
  const app = createApiApp({ phonemeService });
  const server = await new Promise<ReturnType<typeof app.listen>>((resolve) => {
    const s = app.listen(0, "127.0.0.1", () => resolve(s));
  });

  try {
    const { port } = server.address() as AddressInfo;
    const baseUrl = `http://127.0.0.1:${port}`;
    const validPcm = Buffer.alloc(PHONEME_SAMPLE_RATE * 2); // 1s

    // Wrong content type -> 415
    const wrongCt = await fetch(`${baseUrl}/api/phonemes`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ audio: "abc" }),
    });
    assert.equal(wrongCt.status, 415);

    // Missing X-Turn-Key -> 400 INVALID_REQUEST_ID
    const missingKey = await fetch(`${baseUrl}/api/phonemes`, {
      method: "POST",
      headers: {
        "Content-Type": "application/octet-stream",
        "X-Audio-Sample-Rate": "16000",
        "X-Audio-Truncated": "false",
      },
      body: toBody(validPcm),
    });
    assert.equal(missingKey.status, 400);
    assert.equal(((await missingKey.json()) as { code: string }).code, "INVALID_REQUEST_ID");

    // Wrong sample rate -> 400 INVALID_SAMPLE_RATE
    const badRate = await fetch(`${baseUrl}/api/phonemes`, {
      method: "POST",
      headers: {
        "Content-Type": "application/octet-stream",
        "X-Turn-Key": "1:0",
        "X-Audio-Sample-Rate": "48000",
        "X-Audio-Truncated": "false",
      },
      body: toBody(validPcm),
    });
    assert.equal(badRate.status, 400);
    assert.equal(((await badRate.json()) as { code: string }).code, "INVALID_SAMPLE_RATE");

    // Missing/invalid truncation metadata -> 400 INVALID_TRUNCATION_METADATA
    const badTrunc = await fetch(`${baseUrl}/api/phonemes`, {
      method: "POST",
      headers: {
        "Content-Type": "application/octet-stream",
        "X-Turn-Key": "1:0",
        "X-Audio-Sample-Rate": "16000",
      },
      body: toBody(validPcm),
    });
    assert.equal(badTrunc.status, 400);
    assert.equal(
      ((await badTrunc.json()) as { code: string }).code,
      "INVALID_TRUNCATION_METADATA",
    );

    // Empty PCM -> 400 EMPTY_AUDIO
    const emptyRes = await fetch(`${baseUrl}/api/phonemes`, {
      method: "POST",
      headers: {
        "Content-Type": "application/octet-stream",
        "X-Turn-Key": "1:0",
        "X-Audio-Sample-Rate": "16000",
        "X-Audio-Truncated": "false",
      },
      body: toBody(Buffer.alloc(0)),
    });
    assert.equal(emptyRes.status, 400);
    assert.equal(((await emptyRes.json()) as { code: string }).code, "EMPTY_AUDIO");

    // Odd byte count PCM -> 400 INVALID_PCM
    const oddPcm = await fetch(`${baseUrl}/api/phonemes`, {
      method: "POST",
      headers: {
        "Content-Type": "application/octet-stream",
        "X-Turn-Key": "1:0",
        "X-Audio-Sample-Rate": "16000",
        "X-Audio-Truncated": "false",
      },
      body: toBody(Buffer.alloc(101)),
    });
    assert.equal(oddPcm.status, 400);
    assert.equal(((await oddPcm.json()) as { code: string }).code, "INVALID_PCM");

    // > 15s PCM (480,002 bytes, under 512kb express.raw cap) -> 400 AUDIO_TOO_LONG
    const over15s = await fetch(`${baseUrl}/api/phonemes`, {
      method: "POST",
      headers: {
        "Content-Type": "application/octet-stream",
        "X-Turn-Key": "1:0",
        "X-Audio-Sample-Rate": "16000",
        "X-Audio-Truncated": "false",
      },
      body: toBody(Buffer.alloc(MAX_PHONEME_BYTES + 2)),
    });
    assert.equal(over15s.status, 400);
    assert.equal(((await over15s.json()) as { code: string }).code, "AUDIO_TOO_LONG");

    // > 512kb -> 413 PAYLOAD_TOO_LARGE
    const overParserCap = await fetch(`${baseUrl}/api/phonemes`, {
      method: "POST",
      headers: {
        "Content-Type": "application/octet-stream",
        "X-Turn-Key": "1:0",
        "X-Audio-Sample-Rate": "16000",
        "X-Audio-Truncated": "false",
      },
      body: toBody(Buffer.alloc(520 * 1024)),
    });
    assert.equal(overParserCap.status, 413);

    // Truncated audio flag preserved in response
    const truncRes = await fetch(`${baseUrl}/api/phonemes`, {
      method: "POST",
      headers: {
        "Content-Type": "application/octet-stream",
        "X-Turn-Key": "1:0",
        "X-Utterance-Ids": "1:0,1:1",
        "X-Audio-Sample-Rate": "16000",
        "X-Audio-Truncated": "true",
      },
      body: toBody(validPcm),
    });
    assert.equal(truncRes.status, 200);
    const truncJson = (await truncRes.json()) as {
      available: boolean;
      phoneticEvidence: PhoneticEvidence;
    };
    assert.equal(truncJson.available, true);
    assert.equal(truncJson.phoneticEvidence.truncated, true);

    // /api/suggestions 100kb limit remains intact
    const largeSuggestionRes = await fetch(`${baseUrl}/api/suggestions`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ padding: "x".repeat(120 * 1024) }),
    });
    assert.equal(largeSuggestionRes.status, 413);
  } finally {
    await phonemeService.shutdown();
    server.closeAllConnections?.();
    await new Promise<void>((resolve) => server.close(() => resolve()));
  }

  assert.equal(validatePcm16Audio(Buffer.alloc(0), 16000).ok, false);
  assert.equal(validatePcm16Audio(Buffer.alloc(10), 8000).ok, false);
});

// ---------------------------------------------------------------------------
// 3. Worker failure modes: init error, crash + recovery, busy fallback, cancel
// ---------------------------------------------------------------------------

test("3C-2.4 Worker initialization failure returns unavailable without crashing Express and permits retry", async () => {
  let initAttempt = 0;
  const phonemeService = createPhonemeService({
    restartCooldownMs: 0,
    workerFactory: () => {
      const w = new MockPhonemeWorker();
      w.onMessageReceived = (msg) => {
        if (msg.type === "init") {
          initAttempt += 1;
          if (initAttempt === 1) {
            w.emitWorkerMessage({
              type: "init_error",
              error: "Model download failed",
            });
          } else {
            w.emitWorkerMessage({ type: "ready", loadMs: 5, vocabSize: 392 });
          }
        } else if (msg.type === "infer") {
          w.emitWorkerMessage({
            type: "result",
            jobId: msg.jobId,
            ipaSequence: "h ɛ l oʊ",
            tokenCount: 4,
            sampleDurationMs: 500,
            truncated: false,
            inferenceMs: 3,
          });
        }
      };
      return w;
    },
  });

  const pcm = Buffer.alloc(16000);
  const first = await phonemeService.analyzePcm(pcm, { sampleRate: 16000 });
  assert.equal(first.ok, false);
  if (!first.ok) {
    assert.equal(first.code, "PHONEME_UNAVAILABLE");
    assert.equal(first.status, 503);
  }

  // Subsequent attempt retries init on the same worker and succeeds
  const second = await phonemeService.analyzePcm(pcm, { sampleRate: 16000 });
  assert.equal(second.ok, true);
  if (second.ok && second.available) {
    assert.equal(second.phoneticEvidence.ipaSequence, "h ɛ l oʊ");
  }
  await phonemeService.shutdown();
});

test("3C-2.5 Worker crash mid-inference settles caller cleanly and recovers on next request", async () => {
  let spawnCount = 0;
  const phonemeService = createPhonemeService({
    restartCooldownMs: 0,
    workerFactory: () => {
      spawnCount += 1;
      const currentSpawn = spawnCount;
      const w = new MockPhonemeWorker();
      w.onMessageReceived = (msg) => {
        if (msg.type === "init") {
          w.emitWorkerMessage({ type: "ready", loadMs: 5, vocabSize: 392 });
        } else if (msg.type === "infer") {
          if (currentSpawn === 1) {
            setTimeout(() => {
              w.emit("exit", 137);
            }, 15);
          } else {
            w.emitWorkerMessage({
              type: "result",
              jobId: msg.jobId,
              ipaSequence: "w ɔː t ɚ",
              tokenCount: 4,
              sampleDurationMs: 500,
              truncated: false,
              inferenceMs: 4,
            });
          }
        }
      };
      return w;
    },
  });

  const pcm = Buffer.alloc(16000);
  const crashedRes = await phonemeService.analyzePcm(pcm, { sampleRate: 16000 });
  assert.equal(crashedRes.ok, false);
  if (!crashedRes.ok) {
    assert.equal(crashedRes.code, "PHONEME_WORKER_CRASHED");
    assert.equal(crashedRes.status, 503);
  }
  assert.equal(phonemeService.getStats().crashCount, 1);

  // Controlled recovery spawns a fresh worker and succeeds
  const recoveredRes = await phonemeService.analyzePcm(pcm, { sampleRate: 16000 });
  assert.equal(recoveredRes.ok, true);
  if (recoveredRes.ok && recoveredRes.available) {
    assert.equal(recoveredRes.phoneticEvidence.ipaSequence, "w ɔː t ɚ");
  }
  assert.equal(phonemeService.getStats().workerSpawns, 2);
  await phonemeService.shutdown();
});

test("3C-2.6 Busy worker immediately rejects concurrent requests without unbounded queueing", async () => {
  const workerHolder: { current: MockPhonemeWorker | null } = { current: null };
  let inferCount = 0;

  const phonemeService = createPhonemeService({
    workerFactory: () => {
      const w = new MockPhonemeWorker();
      workerHolder.current = w;
      w.onMessageReceived = (msg) => {
        if (msg.type === "init") {
          w.emitWorkerMessage({ type: "ready", loadMs: 5, vocabSize: 392 });
        } else if (msg.type === "infer") {
          inferCount += 1;
          setTimeout(() => {
            w.emitWorkerMessage({
              type: "result",
              jobId: msg.jobId,
              ipaSequence: "j ɛ s",
              tokenCount: 3,
              sampleDurationMs: 500,
              truncated: false,
              inferenceMs: 40,
            });
          }, 60);
        }
      };
      return w;
    },
  });

  const pcm = Buffer.alloc(16000);
  const firstPromise = phonemeService.analyzePcm(pcm, { sampleRate: 16000 });
  // Yield one tick so init completes and first job enters active inference
  await new Promise((r) => setTimeout(r, 15));
  assert.equal(phonemeService.getStats().busy, true);

  const concurrentRes = await phonemeService.analyzePcm(pcm, { sampleRate: 16000 });
  assert.equal(concurrentRes.ok, false);
  if (!concurrentRes.ok) {
    assert.equal(concurrentRes.code, "PHONEME_WORKER_BUSY");
    assert.equal(concurrentRes.status, 503);
  }

  const firstRes = await firstPromise;
  assert.equal(firstRes.ok, true);
  assert.equal(inferCount, 1);
  assert.equal(phonemeService.getStats().busyRejections, 1);
  assert.equal(workerHolder.current?.terminated, false);
  await phonemeService.shutdown();
});

test("3C-2.7 Cancellation during init skips inference; active cancellation preserves worker and discards stale result", async () => {
  let inferCalls = 0;
  const workerHolder: { current: MockPhonemeWorker | null } = { current: null };
  const initResolver: { fn: (() => void) | null } = { fn: null };

  const phonemeService = createPhonemeService({
    workerFactory: () => {
      const w = new MockPhonemeWorker();
      workerHolder.current = w;
      w.onMessageReceived = (msg) => {
        if (msg.type === "init") {
          initResolver.fn = () =>
            w.emitWorkerMessage({ type: "ready", loadMs: 20, vocabSize: 392 });
        } else if (msg.type === "infer") {
          inferCalls += 1;
          const jobId = msg.jobId;
          setTimeout(() => {
            w.emitWorkerMessage({
              type: "result",
              jobId,
              ipaSequence: "n oʊ",
              tokenCount: 2,
              sampleDurationMs: 500,
              truncated: false,
              inferenceMs: 50,
            });
          }, 50);
        }
      };
      return w;
    },
  });

  const pcm = Buffer.alloc(16000);

  // 1) Request cancelled while waiting for initialization never dispatches `infer`
  const queuedAc = new AbortController();
  const queuedPromise = phonemeService.analyzePcm(pcm, {
    sampleRate: 16000,
    signal: queuedAc.signal,
  });
  await new Promise((r) => setTimeout(r, 10));
  queuedAc.abort();
  const queuedRes = await queuedPromise;
  assert.equal(queuedRes.ok, false);
  if (!queuedRes.ok) {
    assert.equal(queuedRes.code, "PHONEME_REQUEST_CANCELLED");
  }
  initResolver.fn?.();
  await new Promise((r) => setTimeout(r, 10));
  assert.equal(inferCalls, 0, "Cancelled pre-dispatch request must not run inference");

  // 2) Active cancellation unblocks caller without terminating warm worker
  const activeAc = new AbortController();
  const activePromise = phonemeService.analyzePcm(pcm, {
    sampleRate: 16000,
    signal: activeAc.signal,
  });
  await new Promise((r) => setTimeout(r, 15));
  activeAc.abort();
  const activeRes = await activePromise;
  assert.equal(activeRes.ok, false);
  if (!activeRes.ok) {
    assert.equal(activeRes.code, "PHONEME_REQUEST_CANCELLED");
  }
  assert.equal(
    workerHolder.current?.terminated,
    false,
    "Worker must not be killed on cancellation",
  );

  // Wait for in-flight mock inference to settle & discard stale result
  await new Promise((r) => setTimeout(r, 70));
  assert.equal(phonemeService.getStats().busy, false);
  assert.equal(phonemeService.getStats().workerSpawns, 1);

  // Next request succeeds on the same preserved worker
  const followUp = await phonemeService.analyzePcm(pcm, { sampleRate: 16000 });
  assert.equal(followUp.ok, true);
  assert.equal(phonemeService.getStats().workerSpawns, 1);
  await phonemeService.shutdown();
});

test("3C-2.8 HTTP client disconnect on POST /api/phonemes aborts request signal without killing worker", async () => {
  let observedAbort = false;
  let spawned = 0;

  const phonemeService = createPhonemeService({
    workerFactory: () => {
      spawned += 1;
      const w = new MockPhonemeWorker();
      w.onMessageReceived = (msg) => {
        if (msg.type === "init") {
          w.emitWorkerMessage({ type: "ready", loadMs: 5, vocabSize: 392 });
        } else if (msg.type === "infer") {
          setTimeout(() => {
            w.emitWorkerMessage({
              type: "result",
              jobId: msg.jobId,
              ipaSequence: "t ɛ s t",
              tokenCount: 4,
              sampleDurationMs: 500,
              truncated: false,
              inferenceMs: 80,
            });
          }, 90);
        }
      };
      return w;
    },
  });

  const wrappedService: typeof phonemeService = {
    ...phonemeService,
    analyzePcm: async (raw, opts) => {
      opts?.signal?.addEventListener(
        "abort",
        () => {
          observedAbort = true;
        },
        { once: true },
      );
      return phonemeService.analyzePcm(raw, opts);
    },
  };

  const app = createApiApp({ phonemeService: wrappedService });
  const server = await new Promise<ReturnType<typeof app.listen>>((resolve) => {
    const s = app.listen(0, "127.0.0.1", () => resolve(s));
  });

  try {
    const { port } = server.address() as AddressInfo;
    const clientAc = new AbortController();
    setTimeout(() => clientAc.abort(), 30);

    await assert.rejects(
      () =>
        fetch(`http://127.0.0.1:${port}/api/phonemes`, {
          method: "POST",
          headers: {
            "Content-Type": "application/octet-stream",
            "X-Turn-Key": "1:0",
            "X-Audio-Sample-Rate": "16000",
            "X-Audio-Truncated": "false",
          },
          body: toBody(Buffer.alloc(16000)),
          signal: clientAc.signal,
        }),
      (err: unknown) => (err as { name?: string })?.name === "AbortError",
    );

    await new Promise((r) => setTimeout(r, 120));
    assert.equal(observedAbort, true);
    assert.equal(spawned, 1);
    assert.equal(phonemeService.getStats().busy, false);
  } finally {
    await phonemeService.shutdown();
    await new Promise<void>((resolve) => server.close(() => resolve()));
  }
});

// ---------------------------------------------------------------------------
// 4. Client integration: budget, caching, fallback, Reply isolation, utterance binding
// ---------------------------------------------------------------------------

test("3C-2.9 Client phonetic helper enforces 6.5s/12s deadline, caches per turn, isolates Reply mode, and falls back gracefully", async () => {
  // Deadline budget math
  const now = 100000;
  assert.equal(
    computePhonemeWaitBudgetMs(now + CLIENT_SUGGESTION_TOTAL_BUDGET_MS, now),
    MAX_PHONEME_CLIENT_WAIT_MS,
  );
  assert.equal(
    computePhonemeWaitBudgetMs(now + MIN_GEMINI_RESERVE_MS + 1200, now),
    1200,
  );
  assert.equal(computePhonemeWaitBudgetMs(now + MIN_GEMINI_RESERVE_MS, now), 0);

  const samplePcm = new Int16Array(16000).fill(500);
  const requestedIds: string[][] = [];
  const getContinuationGroupAudio = (
    utteranceIds: readonly string[],
  ): ContinuationAudioResult => {
    requestedIds.push([...utteranceIds]);
    return {
      available: true,
      pcm: samplePcm,
      sampleRate: 16000,
      durationMs: 1000,
      includedUtteranceIds: [...utteranceIds],
      missingUtteranceIds: [],
      truncated: false,
    };
  };

  // Reply mode isolation: never touches audio or fetch
  let fetchCalls = 0;
  const replyResult = await resolvePhoneticEvidenceForTurn({
    mode: "reply",
    targetTurn: makeSampleTargetTurn({ contributingTurnKeys: ["1:0", "1:1"] }),
    getContinuationGroupAudio,
    fetchFn: async () => {
      fetchCalls += 1;
      throw new Error("Should not fetch in reply mode");
    },
  });
  assert.equal(replyResult, undefined);
  assert.equal(requestedIds.length, 0);
  assert.equal(fetchCalls, 0);

  // Missing audio -> returns undefined gracefully (text-only fallback)
  const missingResult = await resolvePhoneticEvidenceForTurn({
    mode: "reconstruct",
    targetTurn: makeSampleTargetTurn(),
    getContinuationGroupAudio: () => ({
      available: false,
      reason: "audio_unavailable",
      includedUtteranceIds: [],
      missingUtteranceIds: ["1:0"],
    }),
    fetchFn: async () => {
      fetchCalls += 1;
      throw new Error("Should not fetch when audio unavailable");
    },
  });
  assert.equal(missingResult, undefined);
  assert.equal(fetchCalls, 0);

  // Busy worker 503 -> returns undefined gracefully without caching error
  const cache = new Map<string, PhoneticEvidence | null>();
  const busyResult = await resolvePhoneticEvidenceForTurn({
    mode: "reconstruct",
    targetTurn: makeSampleTargetTurn(),
    getContinuationGroupAudio,
    cache,
    fetchFn: async () =>
      new Response(JSON.stringify({ code: "PHONEME_WORKER_BUSY" }), {
        status: 503,
        headers: { "Content-Type": "application/json" },
      }),
  });
  assert.equal(busyResult, undefined);
  assert.equal(cache.size, 0);

  // Successful retrieval with multi-utterance continuation binding & per-turn caching
  const expectedEvidence = makePhoneticEvidence({ sampleDurationMs: 1000 });
  let capturedHeaders: Record<string, string> = {};
  const successTarget = makeSampleTargetTurn({
    turnKey: "1:0",
    contributingTurnKeys: ["1:0", "1:1"],
  });
  const okResult1 = await resolvePhoneticEvidenceForTurn({
    mode: "reconstruct",
    targetTurn: successTarget,
    getContinuationGroupAudio,
    cache,
    fetchFn: async (_url, init) => {
      fetchCalls += 1;
      capturedHeaders = (init?.headers ?? {}) as Record<string, string>;
      return new Response(
        JSON.stringify({ available: true, phoneticEvidence: expectedEvidence }),
        {
          status: 200,
          headers: { "Content-Type": "application/json" },
        },
      );
    },
  });
  assert.deepEqual(okResult1, expectedEvidence);
  assert.deepEqual(requestedIds.at(-1), ["1:0", "1:1"]);
  assert.equal(capturedHeaders["X-Turn-Key"], "1:0");
  assert.equal(capturedHeaders["X-Utterance-Ids"], "1:0,1:1");
  assert.equal(fetchCalls, 1);

  // Second request for identical turn & audio hits cache (no extra fetch)
  const okResult2 = await resolvePhoneticEvidenceForTurn({
    mode: "reconstruct",
    targetTurn: successTarget,
    cache,
    getContinuationGroupAudio,
    fetchFn: async () => {
      fetchCalls += 1;
      throw new Error("Should hit cache");
    },
  });
  assert.deepEqual(okResult2, expectedEvidence);
  assert.equal(fetchCalls, 1);

  // Timeout against remaining overall deadline falls back to undefined
  const timeoutResult = await resolvePhoneticEvidenceForTurn({
    mode: "reconstruct",
    targetTurn: makeSampleTargetTurn({ turnKey: "1:9" }),
    getContinuationGroupAudio,
    cache,
    overallDeadlineMs: Date.now() + MIN_GEMINI_RESERVE_MS + 250,
    fetchFn: (_url, init) =>
      new Promise<Response>((_resolve, reject) => {
        init?.signal?.addEventListener(
          "abort",
          () => reject(new DOMException("Aborted", "AbortError")),
          { once: true },
        );
      }),
  });
  assert.equal(timeoutResult, undefined);

  assert.notEqual(
    buildPhonemeCacheKey("1:0", ["1:0"], 32000, false),
    buildPhonemeCacheKey("1:0", ["1:0", "1:1"], 64000, false),
  );
});

// ---------------------------------------------------------------------------
// 5. Gemini prompt grounding, immutable ASR transcript, & Reply isolation
// ---------------------------------------------------------------------------

test("3C-2.10 Gemini reconstruction prompt treats IPA as uncertain supplementary evidence, preserves immutable ASR, and isolates Reply mode", () => {
  const turn = makeSampleTurn("I want waiter.");
  const evidence = makePhoneticEvidence({ truncated: true });

  const acousticBlockWithPhonemes = formatAcousticEvidenceForPrompt(turn, evidence);
  assert.match(acousticBlockWithPhonemes, /Supplementary phonetic evidence \(IPA, uncertain\):/);
  assert.match(acousticBlockWithPhonemes, /truncated=true/);
  assert.match(acousticBlockWithPhonemes, /not calibrated for dysarthric speech/i);

  // Reconstruct config with phonetic evidence
  const reqWithPhonemes = buildGeminiRequestConfig({
    mode: "reconstruct",
    history: [turn],
    latestFinalUtterance: turn,
    phoneticEvidence: evidence,
    forceSuggest: true,
  });
  const sysWith = reqWithPhonemes.config.systemInstruction;
  assert.match(reqWithPhonemes.contents, /I want waiter\./);
  assert.match(reqWithPhonemes.contents, /aɪ w ɑː n t w ɔː t ɚ/);
  assert.match(sysWith, /uncertain acoustic evidence, NOT ground truth/i);
  assert.match(sysWith, /Do NOT enforce rigid phoneme-count-to-word-count matching/i);
  assert.match(sysWith, /Return 1 candidate when intent is clear/i);
  assert.match(sysWith, /Set requiresClarification: true/i);

  // Reconstruct config without phonetic evidence keeps text-only prompt intact
  const reqTextOnly = buildGeminiRequestConfig({
    mode: "reconstruct",
    history: [turn],
    latestFinalUtterance: turn,
    forceSuggest: true,
  });
  assert.match(
    reqTextOnly.config.systemInstruction,
    /You do NOT receive raw audio waveforms or phonetic alignments/i,
  );
  assert.doesNotMatch(reqTextOnly.contents, /Supplementary phonetic evidence/);

  // Reply mode prompt completely ignores phoneticEvidence
  const replyPrompt = formatConversationForPrompt(
    [turn],
    turn,
    undefined,
    null,
    "reply",
    evidence,
  );
  assert.doesNotMatch(replyPrompt, /Supplementary phonetic evidence/);
  const replyReq = buildGeminiRequestConfig({
    mode: "reply",
    history: [turn],
    latestFinalUtterance: turn,
    phoneticEvidence: evidence,
  });
  assert.doesNotMatch(replyReq.contents, /Supplementary phonetic evidence/);
});

// ---------------------------------------------------------------------------
// 6. Real child_process crash isolation, Express continuity, cooldown, shutdown
// ---------------------------------------------------------------------------

test("3C-2.11 Real child process crash keeps Express & suggestions alive, enforces restart cooldown, recovers, and terminates on shutdown", async () => {
  const tmpScript = path.join(
    os.tmpdir(),
    `neurotalk-crash-child-${process.pid}-${Date.now()}.mjs`,
  );
  const markerFile = path.join(
    os.tmpdir(),
    `neurotalk-crash-count-${process.pid}-${Date.now()}.txt`,
  );

  // Script crashes fatally on first spawn during `infer`, succeeds on second spawn
  fs.writeFileSync(
    tmpScript,
    `
import fs from "node:fs";
const markerFile = ${JSON.stringify(markerFile)};
let spawnNum = 1;
if (fs.existsSync(markerFile)) {
  spawnNum = Number(fs.readFileSync(markerFile, "utf8")) + 1;
}
fs.writeFileSync(markerFile, String(spawnNum));

process.on("message", (msg) => {
  if (!msg || typeof msg !== "object") return;
  if (msg.type === "init") {
    process.send({ type: "ready", loadMs: 5, vocabSize: 392 });
    return;
  }
  if (msg.type === "infer") {
    if (spawnNum === 1) {
      // Simulate fatal OOM / std::bad_alloc crash terminating child process
      process.exit(134);
    }
    process.send({
      type: "result",
      jobId: msg.jobId,
      ipaSequence: "w ɔː t ɚ",
      tokenCount: 4,
      sampleDurationMs: 1000,
      truncated: Boolean(msg.truncated),
      inferenceMs: 4,
    });
  }
});
process.on("disconnect", () => process.exit(0));
process.on("SIGTERM", () => process.exit(0));
`,
    "utf8",
  );

  let suggestionCalls = 0;
  const originalGeminiKey = process.env.GEMINI_API_KEY;
  process.env.GEMINI_API_KEY = "test-key-for-crash-test";

  const phonemeService = createPhonemeService({
    restartCooldownMs: 250,
    workerFactory: () =>
      fork(tmpScript, [], {
        execArgv: [],
        serialization: "advanced",
        stdio: ["ignore", "pipe", "pipe", "ipc"],
      }) as unknown as PhonemeWorkerLike,
  });

  const app = createApiApp({
    phonemeService,
    suggestionGenerator: async (_apiKey, payload) => {
      suggestionCalls += 1;
      return {
        mode: "reconstruct",
        opportunity: { shouldSuggest: true, reason: "Text-only fallback works." },
        context: {
          currentTopic: "Needs",
          summaryLine: "User expressed a need.",
          discussionPoints: [],
        },
        suggestions: [
          {
            id: `${payload.latestFinalUtterance.turnKey}:cand:1`,
            rank: 1,
            text: "I want water.",
            intentLabel: "Suggested reconstruction",
            candidateKind: "reconstruction",
            relevanceScore: 0.9,
          },
        ],
        uncertaintyLevel: "clear",
        requiresClarification: false,
      };
    },
  });

  const server = await new Promise<ReturnType<typeof app.listen>>((resolve) => {
    const s = app.listen(0, "127.0.0.1", () => resolve(s));
  });

  try {
    const { port } = server.address() as AddressInfo;
    const baseUrl = `http://127.0.0.1:${port}`;
    const validPcm = toBody(Buffer.alloc(PHONEME_SAMPLE_RATE * 2));

    // Warm up child #1 and verify distinct child PID
    const warmed = await phonemeService.warmup();
    assert.equal(warmed, true);
    const firstPid = phonemeService.getStats().workerPid;
    assert.ok(typeof firstPid === "number" && firstPid !== process.pid);

    // 1. Trigger fatal crash inside child #1 during POST /api/phonemes
    const crashRes = await fetch(`${baseUrl}/api/phonemes`, {
      method: "POST",
      headers: {
        "Content-Type": "application/octet-stream",
        "X-Turn-Key": "1:0",
        "X-Audio-Sample-Rate": "16000",
        "X-Audio-Truncated": "false",
      },
      body: validPcm,
    });
    assert.equal(crashRes.status, 503);
    const crashJson = (await crashRes.json()) as { code: string };
    assert.equal(crashJson.code, "PHONEME_WORKER_CRASHED");
    assert.equal(phonemeService.getStats().crashCount, 1);

    // 2. Main Express server remains alive for /api/health and /api/suggestions
    const healthRes = await fetch(`${baseUrl}/api/health`);
    assert.equal(healthRes.status, 200);

    const turn = makeSampleTurn("Want water.");
    const sugRes = await fetch(`${baseUrl}/api/suggestions`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        mode: "reconstruct",
        history: [turn],
        latestFinalUtterance: turn,
        forceSuggest: true,
      }),
    });
    assert.equal(sugRes.status, 200);
    assert.equal(suggestionCalls, 1);

    // 3. Immediate request within restartCooldownMs (250 ms) is blocked without spawning child #2
    const cooldownRes = await fetch(`${baseUrl}/api/phonemes`, {
      method: "POST",
      headers: {
        "Content-Type": "application/octet-stream",
        "X-Turn-Key": "1:1",
        "X-Audio-Sample-Rate": "16000",
        "X-Audio-Truncated": "false",
      },
      body: validPcm,
    });
    assert.equal(cooldownRes.status, 503);
    const cooldownJson = (await cooldownRes.json()) as { code: string };
    assert.equal(cooldownJson.code, "PHONEME_UNAVAILABLE");
    assert.equal(phonemeService.getStats().workerSpawns, 1);

    // 4. After cooldown elapses, request respawns child #2 and succeeds
    await new Promise((r) => setTimeout(r, 280));
    const recoveredRes = await fetch(`${baseUrl}/api/phonemes`, {
      method: "POST",
      headers: {
        "Content-Type": "application/octet-stream",
        "X-Turn-Key": "1:2",
        "X-Audio-Sample-Rate": "16000",
        "X-Audio-Truncated": "false",
      },
      body: validPcm,
    });
    assert.equal(recoveredRes.status, 200);
    const recoveredJson = (await recoveredRes.json()) as {
      available: boolean;
      phoneticEvidence: PhoneticEvidence;
    };
    assert.equal(recoveredJson.available, true);
    assert.equal(recoveredJson.phoneticEvidence.ipaSequence, "w ɔː t ɚ");
    assert.equal(phonemeService.getStats().workerSpawns, 2);

    const secondPid = phonemeService.getStats().workerPid;
    assert.ok(typeof secondPid === "number" && secondPid !== firstPid);

    // 5. Shutdown terminates child #2 cleanly
    await phonemeService.shutdown();
    assert.equal(phonemeService.getStats().workerPid, null);
    assert.throws(() => process.kill(secondPid, 0), /ESRCH|EPERM/);
  } finally {
    if (originalGeminiKey === undefined) {
      delete process.env.GEMINI_API_KEY;
    } else {
      process.env.GEMINI_API_KEY = originalGeminiKey;
    }
    await phonemeService.shutdown();
    server.closeAllConnections?.();
    await new Promise<void>((resolve) => server.close(() => resolve()));
    try {
      fs.unlinkSync(tmpScript);
    } catch {}
    try {
      fs.unlinkSync(markerFile);
    } catch {}
  }
});

