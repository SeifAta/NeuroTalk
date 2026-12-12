import { useCallback, useEffect, useRef, useState } from "react";
import { StreamingTranscriber, type TurnEvent } from "assemblyai/streaming";
import {
  PCM_WORKLET_PROCESSOR_NAME,
  pcmWorkletSource,
  type PcmWorkletMessage,
} from "../audio/pcmWorklet";
import type {
  FinalizedUtterance,
  ListeningStatus,
  TranscriptionError,
  UtteranceAcousticMetadata,
  UtteranceWordTiming,
} from "../types/transcription";

const TARGET_SAMPLE_RATE = 16000;
const CHUNK_MS = 100;
const LOW_WORD_CONFIDENCE_THRESHOLD = 0.75;
const MAX_STORED_WORD_TIMINGS = 64;

export const AUDIO_SAMPLES_PER_MS = TARGET_SAMPLE_RATE / 1000;
export const AUDIO_BYTES_PER_SAMPLE = 2;
export const MAX_ROLLING_AUDIO_SAMPLES = 30 * TARGET_SAMPLE_RATE; // 480,000 (~960 KB)
export const MAX_CACHED_UTTERANCES = 10;
export const MAX_CACHED_AUDIO_BYTES = 2 * 1024 * 1024; // 2 MB
export const UTTERANCE_AUDIO_PADDING_MS = 250;
export const FALLBACK_LEADING_PADDING_MS = 250;
export const MAX_NO_PARTIAL_FALLBACK_MS = 3000;
export const MAX_UTTERANCE_AUDIO_SAMPLES = 15 * TARGET_SAMPLE_RATE; // 240,000 (15s)
export const MAX_CONTINUATION_AUDIO_SAMPLES = 15 * TARGET_SAMPLE_RATE; // 240,000 (15s)

export interface RetainedUtteranceAudio {
  utteranceId: string;
  pcm: Int16Array;
  sampleRate: number;
  startSample: number;
  endSample: number;
  hasWordTimings: boolean;
  truncated: boolean;
  byteLength: number;
}

export type ContinuationAudioResult =
  | {
      available: true;
      pcm: Int16Array;
      sampleRate: number;
      durationMs: number;
      includedUtteranceIds: string[];
      missingUtteranceIds: string[];
      truncated: boolean;
    }
  | {
      available: false;
      reason: "empty_keys" | "audio_unavailable" | "reply_mode_isolated";
      includedUtteranceIds: [];
      missingUtteranceIds: string[];
    };

export interface UtteranceAudioRetainerStats {
  totalSamplesSent: number;
  rollingSamples: number;
  rollingChunkCount: number;
  cachedUtteranceCount: number;
  cachedAudioBytes: number;
}

interface RollingPcmChunk {
  startSample: number;
  endSample: number;
  pcm: Int16Array;
}

function getValidWordSampleBounds(
  words: TurnEvent["words"] | undefined,
): {
  startSample: number;
  endSample: number;
  unpaddedStartSample: number;
  unpaddedEndSample: number;
} | null {
  if (!Array.isArray(words) || words.length === 0) {
    return null;
  }

  let minStartMs = Infinity;
  let maxEndMs = -Infinity;
  let validCount = 0;

  for (const w of words) {
    if (!w || typeof w.text !== "string" || !w.text.trim()) continue;
    if (
      typeof w.start !== "number" ||
      !Number.isFinite(w.start) ||
      typeof w.end !== "number" ||
      !Number.isFinite(w.end) ||
      w.start < 0 ||
      w.end < w.start
    ) {
      continue;
    }
    validCount += 1;
    if (w.start < minStartMs) minStartMs = w.start;
    if (w.end > maxEndMs) maxEndMs = w.end;
  }

  if (validCount === 0 || !Number.isFinite(minStartMs) || !Number.isFinite(maxEndMs)) {
    return null;
  }

  const unpaddedStartSample = Math.max(
    0,
    Math.floor(minStartMs * AUDIO_SAMPLES_PER_MS),
  );
  const unpaddedEndSample = Math.ceil(maxEndMs * AUDIO_SAMPLES_PER_MS);
  const startSample = Math.max(
    0,
    Math.floor((minStartMs - UTTERANCE_AUDIO_PADDING_MS) * AUDIO_SAMPLES_PER_MS),
  );
  const endSample = Math.ceil(
    (maxEndMs + UTTERANCE_AUDIO_PADDING_MS) * AUDIO_SAMPLES_PER_MS,
  );
  return { startSample, endSample, unpaddedStartSample, unpaddedEndSample };
}

function sliceRollingPcm(
  chunks: RollingPcmChunk[],
  requestedStartSample: number,
  requestedEndSample: number,
  maxSamples: number = MAX_UTTERANCE_AUDIO_SAMPLES,
  requiredSpeechBounds?: { startSample: number; endSample: number } | null,
): {
  pcm: Int16Array;
  startSample: number;
  endSample: number;
  truncated: boolean;
} | null {
  if (chunks.length === 0) return null;

  const availableStart = chunks[0].startSample;
  const availableEnd = chunks[chunks.length - 1].endSample;

  if (requiredSpeechBounds) {
    const reqStart = Math.max(0, Math.floor(requiredSpeechBounds.startSample));
    const reqEnd = Math.max(
      reqStart + 1,
      Math.ceil(requiredSpeechBounds.endSample),
    );
    if (Math.min(availableEnd, reqEnd) <= Math.max(availableStart, reqStart)) {
      return null;
    }
  }

  let clampedStart = Math.max(availableStart, Math.floor(requestedStartSample));
  let clampedEnd = Math.min(availableEnd, Math.ceil(requestedEndSample));

  if (
    !Number.isFinite(clampedStart) ||
    !Number.isFinite(clampedEnd) ||
    clampedEnd <= clampedStart
  ) {
    return null;
  }

  const truncated = clampedEnd - clampedStart > maxSamples;
  if (truncated) {
    clampedStart = clampedEnd - maxSamples;
  }

  const out = new Int16Array(clampedEnd - clampedStart);
  for (const chunk of chunks) {
    if (chunk.endSample <= clampedStart) continue;
    if (chunk.startSample >= clampedEnd) break;
    const overlapStart = Math.max(chunk.startSample, clampedStart);
    const overlapEnd = Math.min(chunk.endSample, clampedEnd);
    const srcOffset = overlapStart - chunk.startSample;
    const dstOffset = overlapStart - clampedStart;
    out.set(
      chunk.pcm.subarray(srcOffset, srcOffset + (overlapEnd - overlapStart)),
      dstOffset,
    );
  }

  return {
    pcm: out,
    startSample: clampedStart,
    endSample: clampedEnd,
    truncated,
  };
}

export interface UtteranceAudioRetainerOptions {
  maxRollingSamples?: number;
  maxCachedUtterances?: number;
  maxCachedBytes?: number;
  maxUtteranceSamples?: number;
  maxContinuationSamples?: number;
}

/**
 * Volatile in-memory retainer for mono 16 kHz PCM16 microphone audio.
 * Maintains a rolling session ring buffer and a bounded per-utterance cache
 * without mutating or detaching buffers transmitted to AssemblyAI.
 */
export function createUtteranceAudioRetainer(
  options?: UtteranceAudioRetainerOptions,
) {
  const maxRollingSamples =
    options?.maxRollingSamples ?? MAX_ROLLING_AUDIO_SAMPLES;
  const maxCachedUtterances =
    options?.maxCachedUtterances ?? MAX_CACHED_UTTERANCES;
  const maxCachedBytes = options?.maxCachedBytes ?? MAX_CACHED_AUDIO_BYTES;
  const maxUtteranceSamples =
    options?.maxUtteranceSamples ?? MAX_UTTERANCE_AUDIO_SAMPLES;
  const maxContinuationSamples =
    options?.maxContinuationSamples ?? MAX_CONTINUATION_AUDIO_SAMPLES;

  let totalSamplesSent = 0;
  let rollingSamples = 0;
  let rollingChunks: RollingPcmChunk[] = [];
  const turnStartSamples = new Map<number, number>();
  let lastFinalizedUnpaddedEndSample = 0;

  const utteranceCache = new Map<string, RetainedUtteranceAudio>();
  let cachedAudioBytes = 0;

  function resetActiveCaptureState(): void {
    totalSamplesSent = 0;
    rollingSamples = 0;
    rollingChunks = [];
    turnStartSamples.clear();
    lastFinalizedUnpaddedEndSample = 0;
  }

  function evictCacheToLimits(): void {
    while (
      utteranceCache.size > maxCachedUtterances ||
      cachedAudioBytes > maxCachedBytes
    ) {
      const oldestKey = utteranceCache.keys().next().value as string | undefined;
      if (oldestKey === undefined) break;
      const oldest = utteranceCache.get(oldestKey);
      utteranceCache.delete(oldestKey);
      if (oldest) {
        cachedAudioBytes = Math.max(0, cachedAudioBytes - oldest.byteLength);
      }
    }
  }

  function storeUtteranceEntry(entry: RetainedUtteranceAudio): void {
    if (entry.byteLength <= 0 || entry.byteLength > maxCachedBytes) {
      return;
    }
    const existing = utteranceCache.get(entry.utteranceId);
    if (existing) {
      cachedAudioBytes = Math.max(0, cachedAudioBytes - existing.byteLength);
      utteranceCache.set(entry.utteranceId, entry);
      cachedAudioBytes += entry.byteLength;
    } else {
      utteranceCache.set(entry.utteranceId, entry);
      cachedAudioBytes += entry.byteLength;
    }
    evictCacheToLimits();
  }

  return {
    appendChunk(pcmBuffer: ArrayBufferLike, retainAudio = true): void {
      const sampleCount = Math.floor(
        pcmBuffer.byteLength / AUDIO_BYTES_PER_SAMPLE,
      );
      if (sampleCount <= 0) return;

      const startSample = totalSamplesSent;
      const endSample = startSample + sampleCount;
      totalSamplesSent = endSample;

      if (!retainAudio) {
        return;
      }

      const pcmCopy = new Int16Array(pcmBuffer.slice(0));
      rollingChunks.push({ startSample, endSample, pcm: pcmCopy });
      rollingSamples += pcmCopy.length;

      while (rollingSamples > maxRollingSamples && rollingChunks.length > 0) {
        const evicted = rollingChunks.shift()!;
        rollingSamples -= evicted.pcm.length;
      }
    },

    recordTurnActivity(
      turn: Pick<TurnEvent, "turn_order" | "transcript" | "end_of_turn">,
    ): void {
      if (turn.end_of_turn) return;
      const text = turn.transcript?.trim() ?? "";
      if (!text) return;
      if (!turnStartSamples.has(turn.turn_order)) {
        turnStartSamples.set(
          turn.turn_order,
          Math.max(lastFinalizedUnpaddedEndSample, totalSamplesSent),
        );
      }
    },

    discardTurnTracking(turnOrder: number): void {
      turnStartSamples.delete(turnOrder);
    },

    finalizeTurnAudio(
      utteranceId: string,
      turn: Pick<TurnEvent, "turn_order" | "transcript" | "end_of_turn"> & {
        words?: TurnEvent["words"];
      },
      retainAudio = true,
    ): RetainedUtteranceAudio | null {
      const text = turn.transcript?.trim() ?? "";
      const trackedStart = turnStartSamples.get(turn.turn_order);
      turnStartSamples.delete(turn.turn_order);

      if (!turn.end_of_turn || !text || !retainAudio) {
        return null;
      }

      const wordBounds = getValidWordSampleBounds(turn.words);
      const hasWordTimings = wordBounds !== null;
      const existing = utteranceCache.get(utteranceId);

      if (existing) {
        if (existing.hasWordTimings || !hasWordTimings) {
          return existing;
        }
        const upgraded = sliceRollingPcm(
          rollingChunks,
          wordBounds.startSample,
          wordBounds.endSample,
          maxUtteranceSamples,
          {
            startSample: wordBounds.unpaddedStartSample,
            endSample: wordBounds.unpaddedEndSample,
          },
        );
        if (!upgraded) {
          return existing;
        }
        const updatedEntry: RetainedUtteranceAudio = {
          utteranceId,
          pcm: upgraded.pcm,
          sampleRate: TARGET_SAMPLE_RATE,
          startSample: upgraded.startSample,
          endSample: upgraded.endSample,
          hasWordTimings: true,
          truncated: upgraded.truncated,
          byteLength: upgraded.pcm.byteLength,
        };
        storeUtteranceEntry(updatedEntry);
        return updatedEntry;
      }

      let requestedStart: number;
      let requestedEnd: number;

      if (wordBounds) {
        requestedStart = wordBounds.startSample;
        requestedEnd = wordBounds.endSample;
        lastFinalizedUnpaddedEndSample = Math.max(
          lastFinalizedUnpaddedEndSample,
          wordBounds.unpaddedEndSample,
        );
      } else {
        const leadingPadSamples =
          FALLBACK_LEADING_PADDING_MS * AUDIO_SAMPLES_PER_MS;
        const noPartialWindowSamples =
          MAX_NO_PARTIAL_FALLBACK_MS * AUDIO_SAMPLES_PER_MS;
        const fallbackFloor = Math.max(
          0,
          lastFinalizedUnpaddedEndSample,
        );
        requestedStart =
          trackedStart !== undefined
            ? Math.max(fallbackFloor, trackedStart - leadingPadSamples)
            : Math.max(fallbackFloor, totalSamplesSent - noPartialWindowSamples);
        requestedEnd = totalSamplesSent;
        lastFinalizedUnpaddedEndSample = Math.max(
          lastFinalizedUnpaddedEndSample,
          totalSamplesSent,
        );
      }

      const sliced = sliceRollingPcm(
        rollingChunks,
        requestedStart,
        requestedEnd,
        maxUtteranceSamples,
        wordBounds
          ? {
              startSample: wordBounds.unpaddedStartSample,
              endSample: wordBounds.unpaddedEndSample,
            }
          : null,
      );
      if (!sliced) {
        return null;
      }

      const entry: RetainedUtteranceAudio = {
        utteranceId,
        pcm: sliced.pcm,
        sampleRate: TARGET_SAMPLE_RATE,
        startSample: sliced.startSample,
        endSample: sliced.endSample,
        hasWordTimings,
        truncated: sliced.truncated,
        byteLength: sliced.pcm.byteLength,
      };
      storeUtteranceEntry(entry);
      return entry;
    },

    getUtteranceAudio(utteranceId: string): Int16Array | null {
      return utteranceCache.get(utteranceId)?.pcm ?? null;
    },

    getUtteranceEntry(utteranceId: string): RetainedUtteranceAudio | null {
      return utteranceCache.get(utteranceId) ?? null;
    },

    getContinuationGroupAudio(
      utteranceIds: readonly string[],
    ): ContinuationAudioResult {
      const seen = new Set<string>();
      const orderedIds: string[] = [];
      for (const id of utteranceIds) {
        if (typeof id !== "string" || !id || seen.has(id)) continue;
        seen.add(id);
        orderedIds.push(id);
      }

      if (orderedIds.length === 0) {
        return {
          available: false,
          reason: "empty_keys",
          includedUtteranceIds: [],
          missingUtteranceIds: [],
        };
      }

      const found: RetainedUtteranceAudio[] = [];
      const missingUtteranceIds: string[] = [];

      for (const id of orderedIds) {
        const entry = utteranceCache.get(id);
        if (entry && entry.pcm.length > 0) {
          found.push(entry);
        } else {
          missingUtteranceIds.push(id);
        }
      }

      if (found.length === 0) {
        return {
          available: false,
          reason: "audio_unavailable",
          includedUtteranceIds: [],
          missingUtteranceIds,
        };
      }

      let totalSamples = 0;
      for (const item of found) {
        totalSamples += item.pcm.length;
      }

      const truncated =
        totalSamples > maxContinuationSamples ||
        found.some((item) => item.truncated);
      const targetLength = Math.min(totalSamples, maxContinuationSamples);
      const combined = new Int16Array(targetLength);
      const includedUtteranceIds: string[] = [];

      let offset = 0;
      for (const item of found) {
        if (offset >= targetLength) {
          missingUtteranceIds.push(item.utteranceId);
          continue;
        }
        const remaining = targetLength - offset;
        const copyCount = Math.min(item.pcm.length, remaining);
        combined.set(item.pcm.subarray(0, copyCount), offset);
        offset += copyCount;
        includedUtteranceIds.push(item.utteranceId);
      }

      return {
        available: true,
        pcm: combined,
        sampleRate: TARGET_SAMPLE_RATE,
        durationMs: Math.round(combined.length / AUDIO_SAMPLES_PER_MS),
        includedUtteranceIds,
        missingUtteranceIds,
        truncated,
      };
    },

    getStats(): UtteranceAudioRetainerStats {
      return {
        totalSamplesSent,
        rollingSamples,
        rollingChunkCount: rollingChunks.length,
        cachedUtteranceCount: utteranceCache.size,
        cachedAudioBytes,
      };
    },

    resetActiveCapture(): void {
      resetActiveCaptureState();
    },

    clear(): void {
      resetActiveCaptureState();
      utteranceCache.clear();
      cachedAudioBytes = 0;
    },
  };
}

export type UtteranceAudioRetainer = ReturnType<typeof createUtteranceAudioRetainer>;

export interface UseSpeechTranscriptionOptions {
  shouldRetainUtteranceAudio?: () => boolean;
}

function roundConfidence(value: number): number {
  return Math.round(Math.max(0, Math.min(1, value)) * 1000) / 1000;
}

/**
 * Extracts genuine timing and ASR confidence metadata exposed on an AssemblyAI
 * Universal Streaming v3 `TurnEvent`. Never fabricates acoustic values when fields
 * are absent.
 */
export function extractTurnAcousticMetadata(
  turn: Pick<TurnEvent, "transcript" | "words" | "end_of_turn_confidence">,
): UtteranceAcousticMetadata | undefined {
  const rawWords = Array.isArray(turn.words) ? turn.words : [];
  const validWords: UtteranceWordTiming[] = [];

  for (const w of rawWords) {
    if (!w || typeof w.text !== "string") continue;
    const text = w.text.trim();
    if (!text) continue;
    if (
      typeof w.start !== "number" ||
      !Number.isFinite(w.start) ||
      typeof w.end !== "number" ||
      !Number.isFinite(w.end) ||
      typeof w.confidence !== "number" ||
      !Number.isFinite(w.confidence)
    ) {
      continue;
    }
    const startMs = Math.max(0, Math.round(w.start));
    const endMs = Math.max(startMs, Math.round(w.end));
    validWords.push({
      text,
      startMs,
      endMs,
      confidence: roundConfidence(w.confidence),
    });
  }

  const endOfTurnConfidence =
    typeof turn.end_of_turn_confidence === "number" &&
    Number.isFinite(turn.end_of_turn_confidence)
      ? roundConfidence(turn.end_of_turn_confidence)
      : undefined;

  const transcriptWords = (turn.transcript ?? "")
    .trim()
    .split(/\s+/)
    .filter(Boolean);

  if (validWords.length === 0) {
    if (transcriptWords.length === 0 && endOfTurnConfidence === undefined) {
      return undefined;
    }
    return {
      wordCount: transcriptWords.length,
      ...(endOfTurnConfidence !== undefined ? { endOfTurnConfidence } : {}),
    };
  }

  const firstStart = validWords[0].startMs;
  const lastEnd = validWords[validWords.length - 1].endMs;
  const durationMs = Math.max(0, lastEnd - firstStart);

  let confidenceSum = 0;
  let minConfidence = 1;
  const lowConfidenceSeen = new Set<string>();
  const lowConfidenceWords: string[] = [];

  for (const word of validWords) {
    confidenceSum += word.confidence;
    if (word.confidence < minConfidence) {
      minConfidence = word.confidence;
    }
    if (word.confidence < LOW_WORD_CONFIDENCE_THRESHOLD) {
      const normalized = word.text.trim();
      if (normalized && !lowConfidenceSeen.has(normalized.toLowerCase())) {
        lowConfidenceSeen.add(normalized.toLowerCase());
        if (lowConfidenceWords.length < 12) {
          lowConfidenceWords.push(normalized);
        }
      }
    }
  }

  return {
    durationMs,
    wordCount: validWords.length,
    avgWordConfidence: roundConfidence(confidenceSum / validWords.length),
    minWordConfidence: roundConfidence(minConfidence),
    ...(endOfTurnConfidence !== undefined ? { endOfTurnConfidence } : {}),
    ...(lowConfidenceWords.length > 0 ? { lowConfidenceWords } : {}),
    words: validWords.slice(0, MAX_STORED_WORD_TIMINGS),
  };
}

/**
 * Experimental AssemblyAI turn-detection configuration tuned to reduce
 * premature turn finalization during natural mid-sentence pauses.
 * Easy to adjust independently of audio capture and AudioWorklet streaming.
 */
export const EXPERIMENTAL_ENDPOINTING_CONFIG = {
  minTurnSilence: 700,
  maxTurnSilence: 2200,
  endOfTurnConfidenceThreshold: 0.7,
} as const;

export function buildStreamingTranscriberParams(token: string) {
  return {
    token,
    sampleRate: TARGET_SAMPLE_RATE,
    encoding: "pcm_s16le" as const,
    speechModel: "assemblyai-stt-3-7-realtime" as const,
    languageCodes: ["en"],
    connectTimeout: 8000,
    ...EXPERIMENTAL_ENDPOINTING_CONFIG,
  };
}

interface TokenApiResponse {
  token?: string;
  error?: string;
  code?: string;
}

function formatClockTime(date: Date): string {
  return date.toLocaleTimeString([], {
    hour: "2-digit",
    minute: "2-digit",
    second: "2-digit",
    hour12: false,
  });
}

function isFrameMicPolicyBlocked(): boolean {
  if (typeof document === "undefined") return false;
  const doc = document as Document & {
    permissionsPolicy?: { allowsFeature?: (feature: string) => boolean };
    featurePolicy?: { allowsFeature?: (feature: string) => boolean };
  };
  const policy = doc.permissionsPolicy ?? doc.featurePolicy;
  if (!policy || typeof policy.allowsFeature !== "function") {
    return false;
  }
  try {
    return !policy.allowsFeature("microphone");
  } catch {
    return false;
  }
}

function mapMicrophoneError(err: unknown): TranscriptionError {
  const domErr = err as { name?: string; message?: string } | undefined;
  const name = domErr?.name ?? "UnknownError";
  const message = domErr?.message ?? String(err);

  console.warn("getUserMedia unavailable:", { name, message });

  if (
    name === "NotAllowedError" ||
    name === "PermissionDeniedError" ||
    name === "SecurityError"
  ) {
    const inIframe =
      typeof window !== "undefined" && window.self !== window.top;
    const policyBlocked = isFrameMicPolicyBlocked();

    if (policyBlocked) {
      return {
        category: "permission",
        title: `Microphone Blocked by Frame Policy (${name})`,
        message:
          "The embedding frame's Permissions Policy blocked microphone access. Open the app directly in a standalone browser tab to allow microphone capture.",
      };
    }

    return {
      category: "permission",
      title: `Microphone Permission Denied (${name})`,
      message: inIframe
        ? `Browser or preview frame denied microphone access ("${message}"). Allow microphone access in your browser's site permissions or open the app in a standalone tab and try again.`
        : `Browser denied microphone access ("${message}"). Click the site settings / lock icon in your browser address bar to allow microphone access, then try again.`,
    };
  }

  if (name === "NotFoundError" || name === "DevicesNotFoundError") {
    return {
      category: "audio",
      title: `No Microphone Detected (${name})`,
      message: `System reports no microphone devices: "${message}".`,
    };
  }

  if (name === "NotReadableError" || name === "TrackStartError") {
    return {
      category: "audio",
      title: `Microphone Hardware Busy (${name})`,
      message: `Microphone is currently in use by another app or tab: "${message}".`,
    };
  }

  return {
    category: "audio",
    title: `Microphone Access Error (${name})`,
    message: `getUserMedia failed with "${name}": ${message}`,
  };
}

function mapStreamingError(message: string, code?: number): TranscriptionError {
  const lower = message.toLowerCase();

  if (
    code === 4001 ||
    code === 4002 ||
    code === 4003 ||
    lower.includes("not authorized") ||
    lower.includes("unauthorized") ||
    lower.includes("authentication") ||
    lower.includes("token") ||
    lower.includes("insufficient funds") ||
    lower.includes("credit card")
  ) {
    return {
      category: "auth",
      title: "AssemblyAI authentication error",
      message,
    };
  }

  return {
    category: "connection",
    title: "Streaming connection interrupted",
    message:
      message ||
      "The live transcription WebSocket disconnected unexpectedly.",
  };
}

export function useSpeechTranscription(
  options?: UseSpeechTranscriptionOptions,
) {
  const [status, setStatus] = useState<ListeningStatus>("idle");
  const [isMicActive, setIsMicActive] = useState(false);
  const [micLevel, setMicLevel] = useState(0);
  const [partialTranscript, setPartialTranscript] = useState("");
  const [utterances, setUtterances] = useState<FinalizedUtterance[]>([]);
  const [error, setError] = useState<TranscriptionError | null>(null);

  const statusRef = useRef<ListeningStatus>("idle");
  const sessionIdRef = useRef(0);
  const streamRef = useRef<MediaStream | null>(null);
  const audioContextRef = useRef<AudioContext | null>(null);
  const sourceNodeRef = useRef<MediaStreamAudioSourceNode | null>(null);
  const workletNodeRef = useRef<AudioWorkletNode | null>(null);
  const transcriberRef = useRef<StreamingTranscriber | null>(null);
  const intentionalCloseRef = useRef(false);
  const audioInputPausedRef = useRef(false);
  const partialTranscriptRef = useRef("");
  const utterancesRef = useRef<FinalizedUtterance[]>([]);
  const flushWaiterRef = useRef<(() => void) | null>(null);
  const turnEventSeqRef = useRef(0);
  const endOfTurnWaitersRef = useRef<
    Array<{ minSeq: number; resolve: (receivedFinalTurn: boolean) => void }>
  >([]);
  const audioRetainerRef = useRef<UtteranceAudioRetainer>(
    createUtteranceAudioRetainer(),
  );
  const shouldRetainUtteranceAudioRef = useRef<() => boolean>(
    options?.shouldRetainUtteranceAudio ?? (() => true),
  );
  shouldRetainUtteranceAudioRef.current =
    options?.shouldRetainUtteranceAudio ?? (() => true);

  const settlePendingTurnWaiters = useCallback((receivedFinalTurn: boolean) => {
    const flushWaiter = flushWaiterRef.current;
    flushWaiterRef.current = null;
    flushWaiter?.();

    const waiters = endOfTurnWaitersRef.current.splice(0);
    for (const waiter of waiters) {
      waiter.resolve(receivedFinalTurn);
    }
  }, []);

  const updatePartialTranscript = useCallback((text: string) => {
    partialTranscriptRef.current = text;
    setPartialTranscript(text);
  }, []);

  const updateStatus = useCallback((next: ListeningStatus) => {
    statusRef.current = next;
    setStatus(next);
  }, []);

  const releaseAudioCapture = useCallback(async () => {
    setIsMicActive(false);
    setMicLevel(0);

    const worklet = workletNodeRef.current;
    workletNodeRef.current = null;
    if (worklet) {
      worklet.port.onmessage = null;
      try {
        worklet.port.close();
        worklet.disconnect();
      } catch {
        // Ignore already-disconnected AudioWorkletNode errors
      }
    }

    const source = sourceNodeRef.current;
    sourceNodeRef.current = null;
    if (source) {
      try {
        source.disconnect();
      } catch {
        // Ignore already-disconnected source errors
      }
    }

    const context = audioContextRef.current;
    audioContextRef.current = null;
    if (context && context.state !== "closed") {
      try {
        await context.close();
      } catch {
        // Ignore close errors during teardown
      }
    }

    const stream = streamRef.current;
    streamRef.current = null;
    if (stream) {
      for (const track of stream.getTracks()) {
        track.onended = null;
        track.stop();
      }
    }
  }, []);

  const stopListening = useCallback(async () => {
    if (
      statusRef.current === "idle" ||
      statusRef.current === "stopping"
    ) {
      return;
    }

    intentionalCloseRef.current = true;
    audioInputPausedRef.current = false;
    sessionIdRef.current += 1;
    updateStatus("stopping");

    await releaseAudioCapture();

    const transcriber = transcriberRef.current;
    if (transcriber) {
      try {
        await transcriber.close(true, 2000);
      } catch {
        // Ignore errors while closing an already closed socket
      } finally {
        if (transcriberRef.current === transcriber) {
          transcriberRef.current = null;
        }
      }
    }

    settlePendingTurnWaiters(false);
    audioRetainerRef.current.resetActiveCapture();
    updatePartialTranscript("");
    updateStatus("idle");
  }, [releaseAudioCapture, settlePendingTurnWaiters, updatePartialTranscript, updateStatus]);

  const startListening = useCallback(async () => {
    if (statusRef.current !== "idle" && statusRef.current !== "error") {
      return;
    }

    if (
      typeof navigator === "undefined" ||
      !navigator.mediaDevices?.getUserMedia ||
      typeof window === "undefined" ||
      typeof window.AudioContext === "undefined"
    ) {
      setError({
        category: "audio",
        title: "Browser audio capture unsupported",
        message:
          "Your browser does not support microphone capture or Web Audio API streaming.",
      });
      updateStatus("error");
      return;
    }

    const mySessionId = ++sessionIdRef.current;
    intentionalCloseRef.current = false;
    audioInputPausedRef.current = false;
    audioRetainerRef.current.resetActiveCapture();
    setError(null);
    updatePartialTranscript("");
    updateStatus("requesting_permission");

    let mediaStream: MediaStream;
    try {
      mediaStream = await navigator.mediaDevices.getUserMedia({
        audio: {
          channelCount: 1,
          echoCancellation: true,
          noiseSuppression: true,
          autoGainControl: true,
        },
      });
    } catch (err) {
      if (sessionIdRef.current !== mySessionId) return;
      setError(mapMicrophoneError(err));
      updateStatus("error");
      return;
    }

    if (sessionIdRef.current !== mySessionId) {
      for (const track of mediaStream.getTracks()) {
        track.stop();
      }
      return;
    }

    streamRef.current = mediaStream;
    updateStatus("connecting");

    let token: string;
    const tokenAbortController = new AbortController();
    const tokenTimeoutId = window.setTimeout(() => {
      tokenAbortController.abort();
    }, 10000);
    try {
      const response = await fetch("/api/streaming-token", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        cache: "no-store",
        signal: tokenAbortController.signal,
      });

      const payload = (await response.json().catch(() => ({}))) as TokenApiResponse;

      if (!response.ok || !payload.token) {
        const isAuthFailure =
          response.status === 401 ||
          response.status === 402 ||
          response.status === 503 ||
          payload.code === "AUTH_CONFIG_MISSING" ||
          payload.code === "AUTH_FAILED" ||
          payload.code === "BILLING_REQUIRED";

        throw {
          isAuthFailure,
          message:
            payload.error ||
            `Failed to obtain streaming token (HTTP ${response.status}).`,
        };
      }

      token = payload.token;
    } catch (err) {
      await releaseAudioCapture();
      if (sessionIdRef.current !== mySessionId) return;

      const isTimeout = (err as { name?: string })?.name === "AbortError";
      const tokenErr = err as { isAuthFailure?: boolean; message?: string };
      setError({
        category: tokenErr.isAuthFailure ? "auth" : "connection",
        title: tokenErr.isAuthFailure
          ? "API authentication failed"
          : "Unable to reach transcription server",
        message: isTimeout
          ? "Timed out requesting a transcription token. Check your connection and try again."
          : tokenErr.message ||
            "Check your network connection and server configuration, then try again.",
      });
      updateStatus("error");
      return;
    } finally {
      window.clearTimeout(tokenTimeoutId);
    }

    if (sessionIdRef.current !== mySessionId) {
      await releaseAudioCapture();
      return;
    }

    const transcriber = new StreamingTranscriber(
      buildStreamingTranscriberParams(token),
    );

    transcriberRef.current = transcriber;

    transcriber.on("turn", (turn: TurnEvent) => {
      if (transcriberRef.current !== transcriber) return;
      const text = turn.transcript?.trim() ?? "";

      if (!turn.end_of_turn) {
        if (shouldRetainUtteranceAudioRef.current()) {
          audioRetainerRef.current.recordTurnActivity(turn);
        }
        updatePartialTranscript(text);
        return;
      }

      updatePartialTranscript("");
      if (!text) {
        audioRetainerRef.current.discardTurnTracking(turn.turn_order);
        const waiters = endOfTurnWaitersRef.current.splice(0);
        for (const waiter of waiters) {
          waiter.resolve(false);
        }
        return;
      }

      const utteranceId = `${mySessionId}:${turn.turn_order}`;
      audioRetainerRef.current.finalizeTurnAudio(
        utteranceId,
        turn,
        shouldRetainUtteranceAudioRef.current(),
      );
      const acousticMetadata = extractTurnAcousticMetadata(turn);
      setUtterances((prev) => {
        const existingIdx = prev.findIndex((item) => item.id === utteranceId);
        let next: FinalizedUtterance[];
        if (existingIdx !== -1) {
          const updated = [...prev];
          const prevMeta = updated[existingIdx].acousticMetadata;
          const nextMeta =
            acousticMetadata?.words && acousticMetadata.words.length > 0
              ? acousticMetadata
              : prevMeta ?? acousticMetadata;
          updated[existingIdx] = {
            ...updated[existingIdx],
            text,
            ...(nextMeta ? { acousticMetadata: nextMeta } : {}),
          };
          next = updated;
        } else {
          next = [
            ...prev,
            {
              id: utteranceId,
              turnOrder: turn.turn_order,
              text,
              timestamp: formatClockTime(new Date()),
              ...(acousticMetadata ? { acousticMetadata } : {}),
            },
          ];
        }
        utterancesRef.current = next;
        return next;
      });
      turnEventSeqRef.current += 1;
      const seq = turnEventSeqRef.current;
      const remaining: typeof endOfTurnWaitersRef.current = [];
      for (const waiter of endOfTurnWaitersRef.current) {
        if (seq > waiter.minSeq) {
          waiter.resolve(true);
        } else {
          remaining.push(waiter);
        }
      }
      endOfTurnWaitersRef.current = remaining;
    });

    transcriber.on("error", async (streamErr: Error) => {
      if (transcriberRef.current !== transcriber) return;
      const code = (streamErr as Error & { code?: number }).code;
      intentionalCloseRef.current = true;
      audioInputPausedRef.current = false;
      await releaseAudioCapture();
      audioRetainerRef.current.resetActiveCapture();
      try {
        await transcriber.close(false);
      } catch {
        // Ignore close errors
      }
      if (transcriberRef.current === transcriber) {
        transcriberRef.current = null;
      }
      updatePartialTranscript("");
      settlePendingTurnWaiters(false);
      setError(mapStreamingError(streamErr.message, code));
      updateStatus("error");
    });

    transcriber.on("close", async (code: number, reason: string) => {
      if (transcriberRef.current !== transcriber) return;
      transcriberRef.current = null;

      if (intentionalCloseRef.current) {
        settlePendingTurnWaiters(false);
        return;
      }

      audioInputPausedRef.current = false;
      await releaseAudioCapture();
      audioRetainerRef.current.resetActiveCapture();
      updatePartialTranscript("");
      settlePendingTurnWaiters(false);

      if (code !== 1000) {
        setError(
          mapStreamingError(
            reason || `WebSocket connection closed (code ${code}).`,
            code,
          ),
        );
        updateStatus("error");
      } else {
        updateStatus("idle");
      }
    });

    try {
      await transcriber.connect();
    } catch (err) {
      await releaseAudioCapture();
      try {
        await transcriber.close(false);
      } catch {
        // Ignore close errors
      }
      if (transcriberRef.current === transcriber) {
        transcriberRef.current = null;
      }
      if (sessionIdRef.current !== mySessionId) return;

      const connectErr = err as Error & { code?: number };
      setError(
        mapStreamingError(
          connectErr?.message ||
            "Could not connect to AssemblyAI streaming WebSocket.",
          connectErr?.code,
        ),
      );
      updateStatus("error");
      return;
    }

    if (sessionIdRef.current !== mySessionId) {
      await releaseAudioCapture();
      try {
        await transcriber.close(false);
      } catch {
        // Ignore close errors
      }
      if (transcriberRef.current === transcriber) {
        transcriberRef.current = null;
      }
      return;
    }

    try {
      const audioContext = new AudioContext();
      if (audioContext.state === "suspended") {
        await audioContext.resume();
      }
      audioContextRef.current = audioContext;

      const blob = new Blob([pcmWorkletSource], {
        type: "application/javascript",
      });
      const workletUrl = URL.createObjectURL(blob);
      try {
        await audioContext.audioWorklet.addModule(workletUrl);
      } finally {
        URL.revokeObjectURL(workletUrl);
      }

      if (sessionIdRef.current !== mySessionId) {
        await releaseAudioCapture();
        return;
      }

      const sourceNode = audioContext.createMediaStreamSource(mediaStream);
      sourceNodeRef.current = sourceNode;

      const workletNode = new AudioWorkletNode(
        audioContext,
        PCM_WORKLET_PROCESSOR_NAME,
        {
          numberOfInputs: 1,
          numberOfOutputs: 0,
          channelCount: 1,
          channelCountMode: "explicit",
          channelInterpretation: "speakers",
          processorOptions: {
            targetRate: TARGET_SAMPLE_RATE,
            chunkMs: CHUNK_MS,
          },
        },
      );
      workletNodeRef.current = workletNode;

      workletNode.port.onmessage = (event: MessageEvent<PcmWorkletMessage>) => {
        if (
          sessionIdRef.current !== mySessionId ||
          transcriberRef.current !== transcriber
        ) {
          return;
        }
        if (event.data.flushed) {
          if (event.data.pcm) {
            try {
              audioRetainerRef.current.appendChunk(
                event.data.pcm,
                shouldRetainUtteranceAudioRef.current(),
              );
            } catch {
              // Never allow audio retention errors to disrupt streaming transcription
            }
            try {
              transcriber.sendAudio(event.data.pcm);
            } catch {
              // Socket close/error listeners handle stream termination
            }
          }
          setMicLevel(0);
          const resolveFlush = flushWaiterRef.current;
          flushWaiterRef.current = null;
          resolveFlush?.();
          return;
        }
        if (audioInputPausedRef.current || !event.data.pcm) {
          return;
        }
        setMicLevel(event.data.level);
        try {
          audioRetainerRef.current.appendChunk(
            event.data.pcm,
            shouldRetainUtteranceAudioRef.current(),
          );
        } catch {
          // Never allow audio retention errors to disrupt streaming transcription
        }
        try {
          transcriber.sendAudio(event.data.pcm);
        } catch {
          // Socket close/error listeners handle stream termination
        }
      };

      const primaryTrack = mediaStream.getAudioTracks()[0];
      if (primaryTrack) {
        primaryTrack.onended = () => {
          if (sessionIdRef.current !== mySessionId) return;
          void stopListening().then(() => {
            setError({
              category: "audio",
              title: "Microphone disconnected",
              message:
                "Your microphone input stopped unexpectedly. Reconnect your microphone and try again.",
            });
            updateStatus("error");
          });
        };
      }

      sourceNode.connect(workletNode);
      setIsMicActive(true);
      updateStatus("listening");
    } catch (err) {
      intentionalCloseRef.current = true;
      await releaseAudioCapture();
      audioRetainerRef.current.resetActiveCapture();
      try {
        await transcriber.close(false);
      } catch {
        // Ignore close errors
      }
      if (transcriberRef.current === transcriber) {
        transcriberRef.current = null;
      }
      if (sessionIdRef.current !== mySessionId) return;

      setError({
        category: "audio",
        title: "Audio pipeline initialization failed",
        message:
          err instanceof Error
            ? err.message
            : "Could not start the browser AudioWorklet encoder.",
      });
      updateStatus("error");
    }
  }, [releaseAudioCapture, stopListening, updateStatus]);

  const clearTranscript = useCallback(() => {
    audioRetainerRef.current.clear();
    updatePartialTranscript("");
    utterancesRef.current = [];
    setUtterances([]);
  }, [updatePartialTranscript]);

  const dismissError = useCallback(() => {
    setError(null);
    if (statusRef.current === "error") {
      updateStatus("idle");
    }
  }, [updateStatus]);

  const setAudioInputPaused = useCallback((paused: boolean) => {
    audioInputPausedRef.current = paused;
    if (paused) {
      setMicLevel(0);
    }
    const worklet = workletNodeRef.current;
    if (worklet) {
      try {
        worklet.port.postMessage({ type: paused ? "pause" : "resume" });
      } catch {
        // Ignore closed MessagePort errors
      }
    }
  }, []);

  const flushAudioAndFinalizeTurn = useCallback(
    async (options?: {
      timeoutMs?: number;
      stopSessionAfter?: boolean;
    }): Promise<{
      receivedFinalTurn: boolean;
      utterances: FinalizedUtterance[];
      hadError: boolean;
    }> => {
      audioInputPausedRef.current = true;
      setMicLevel(0);

      const worklet = workletNodeRef.current;
      if (worklet) {
        await new Promise<void>((resolve) => {
          let settled = false;
          const finish = () => {
            if (settled) return;
            settled = true;
            window.clearTimeout(timer);
            if (flushWaiterRef.current === finish) {
              flushWaiterRef.current = null;
            }
            resolve();
          };
          flushWaiterRef.current = finish;
          const timer = window.setTimeout(finish, 140);
          try {
            worklet.port.postMessage({ type: "flush_and_pause" });
          } catch {
            finish();
          }
        });
      }

      const transcriber = transcriberRef.current;
      const hadActivePartial = partialTranscriptRef.current.trim().length > 0;
      const waitMs = options?.timeoutMs ?? (hadActivePartial ? 1800 : 450);
      let receivedFinalTurn = false;

      if (transcriber && statusRef.current === "listening") {
        const minSeq = turnEventSeqRef.current;
        try {
          await transcriber.forceEndpoint();
        } catch {
          // Ignore forceEndpoint errors on closing/inactive stream
        }

        if (turnEventSeqRef.current > minSeq) {
          receivedFinalTurn = true;
        } else if (waitMs > 0) {
          receivedFinalTurn = await new Promise<boolean>((resolve) => {
            let settled = false;
            const entry = {
              minSeq,
              resolve: (didReceive: boolean) => {
                if (settled) return;
                settled = true;
                window.clearTimeout(timer);
                resolve(didReceive);
              },
            };
            const timer = window.setTimeout(() => {
              endOfTurnWaitersRef.current = endOfTurnWaitersRef.current.filter(
                (w) => w !== entry,
              );
              entry.resolve(false);
            }, waitMs);
            endOfTurnWaitersRef.current.push(entry);
          });
        }
      }

      if (options?.stopSessionAfter) {
        await stopListening();
      }

      return {
        receivedFinalTurn,
        utterances: utterancesRef.current,
        hadError: statusRef.current === "error",
      };
    },
    [stopListening],
  );

  const getUtteranceAudio = useCallback((utteranceId: string): Int16Array | null => {
    if (!shouldRetainUtteranceAudioRef.current()) {
      return null;
    }
    return audioRetainerRef.current.getUtteranceAudio(utteranceId);
  }, []);

  const getContinuationGroupAudio = useCallback(
    (utteranceIds: readonly string[]): ContinuationAudioResult => {
      if (!shouldRetainUtteranceAudioRef.current()) {
        return {
          available: false,
          reason: "reply_mode_isolated",
          includedUtteranceIds: [],
          missingUtteranceIds: [...utteranceIds],
        };
      }
      return audioRetainerRef.current.getContinuationGroupAudio(utteranceIds);
    },
    [],
  );

  useEffect(() => {
    const retainer = audioRetainerRef.current;
    return () => {
      intentionalCloseRef.current = true;
      sessionIdRef.current += 1;
      settlePendingTurnWaiters(false);
      void releaseAudioCapture();
      retainer.clear();
      const transcriber = transcriberRef.current;
      transcriberRef.current = null;
      if (transcriber) {
        void transcriber.close(false).catch(() => {});
      }
    };
  }, [releaseAudioCapture, settlePendingTurnWaiters]);

  return {
    status,
    isMicActive,
    micLevel,
    partialTranscript,
    utterances,
    error,
    startListening,
    stopListening,
    setAudioInputPaused,
    flushAudioAndFinalizeTurn,
    clearTranscript,
    dismissError,
    getUtteranceAudio,
    getContinuationGroupAudio,
  };
}
