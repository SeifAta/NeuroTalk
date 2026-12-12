import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import type { TurnEvent } from "assemblyai/streaming";
import {
  AUDIO_BYTES_PER_SAMPLE,
  AUDIO_SAMPLES_PER_MS,
  FALLBACK_LEADING_PADDING_MS,
  MAX_CACHED_AUDIO_BYTES,
  MAX_CACHED_UTTERANCES,
  MAX_CONTINUATION_AUDIO_SAMPLES,
  MAX_NO_PARTIAL_FALLBACK_MS,
  MAX_ROLLING_AUDIO_SAMPLES,
  MAX_UTTERANCE_AUDIO_SAMPLES,
  UTTERANCE_AUDIO_PADDING_MS,
  createUtteranceAudioRetainer,
  extractTurnAcousticMetadata,
} from "../src/hooks/useSpeechTranscription.ts";
import {
  retrieveTurnAudioForMode,
  shouldFlushBufferOnListeningTransition,
} from "../src/hooks/useResponseSuggestions.ts";
import {
  assessReconstructionOpportunity,
  assessResponseOpportunity,
  buildTargetTurnFromGroup,
  stepContinuationBuffer,
  type ContinuationBuffer,
} from "../src/utils/transcriptProcessing.ts";
import { buildGeminiRequestConfig } from "../server/suggestionService.ts";
import type { ConversationTurn, SuggestionTargetTurn } from "../src/types/suggestions.ts";
import type { FinalizedUtterance } from "../src/types/transcription.ts";

function makePcmChunk(
  sampleCount: number,
  fillFn: (index: number) => number = (i) => (i % 30000) - 15000,
): ArrayBuffer {
  const arr = new Int16Array(sampleCount);
  for (let i = 0; i < sampleCount; i += 1) {
    arr[i] = fillFn(i);
  }
  return arr.buffer;
}

function appendSequentialChunks(
  retainer: ReturnType<typeof createUtteranceAudioRetainer>,
  chunkCount: number,
  samplesPerChunk = 1600,
  retainAudio = true,
  tagOffset = 0,
): void {
  for (let c = 0; c < chunkCount; c += 1) {
    const base = tagOffset + c * samplesPerChunk;
    const buf = makePcmChunk(samplesPerChunk, (i) => ((base + i) % 30000) - 15000);
    retainer.appendChunk(buf, retainAudio);
  }
}

// ---------------------------------------------------------------------------
// 1. PCM Buffering & Rolling Window
// ---------------------------------------------------------------------------

test("3C-1.1 PCM buffering counts samples across chunks and isolates retained copies from caller mutations", () => {
  const retainer = createUtteranceAudioRetainer();

  const chunkA = makePcmChunk(1600, (i) => 100 + i);
  const chunkB = makePcmChunk(1600, (i) => 2000 + i);

  retainer.appendChunk(chunkA);
  // Simulate WebSocket send / caller zeroing or mutating original ArrayBuffer
  new Int16Array(chunkA).fill(-9999);

  retainer.appendChunk(chunkB);
  new Int16Array(chunkB).fill(0);

  const stats = retainer.getStats();
  assert.equal(stats.totalSamplesSent, 3200);
  assert.equal(stats.rollingSamples, 3200);
  assert.equal(stats.rollingChunkCount, 2);

  // Empty or sub-sample buffers are safely ignored
  retainer.appendChunk(new ArrayBuffer(0));
  retainer.appendChunk(new ArrayBuffer(1));
  assert.equal(retainer.getStats().totalSamplesSent, 3200);

  const entry = retainer.finalizeTurnAudio("1:0", {
    turn_order: 0,
    transcript: "Hello there",
    end_of_turn: true,
    words: [
      { text: "Hello", start: 20, end: 90, confidence: 0.9, word_is_final: true },
      { text: "there", start: 100, end: 180, confidence: 0.92, word_is_final: true },
    ],
  });

  assert.ok(entry);
  assert.equal(entry.startSample, 0);
  assert.equal(entry.endSample, 3200);
  assert.equal(entry.pcm[0], 100);
  assert.equal(entry.pcm[1599], 100 + 1599);
  assert.equal(entry.pcm[1600], 2000);
  assert.equal(entry.pcm[3199], 2000 + 1599);
});

test("3C-1.2 Rolling buffer enforces maximum 30-second (480,000 samples / ~960 KB) history and evicts oldest chunks", () => {
  assert.equal(MAX_ROLLING_AUDIO_SAMPLES, 480000);
  assert.equal(MAX_ROLLING_AUDIO_SAMPLES * AUDIO_BYTES_PER_SAMPLE, 960000);

  const retainer = createUtteranceAudioRetainer();
  // Push 320 chunks of 1600 samples = 512,000 samples (32 seconds)
  appendSequentialChunks(retainer, 320, 1600, true);

  const stats = retainer.getStats();
  assert.equal(stats.totalSamplesSent, 512000);
  assert.equal(stats.rollingSamples, 480000);
  assert.equal(stats.rollingChunkCount, 300);

  // An utterance from 0..500ms (0..8000 samples) has already been evicted from rolling buffer
  const evictedEarly = retainer.finalizeTurnAudio("1:0", {
    turn_order: 0,
    transcript: "Early speech",
    end_of_turn: true,
    words: [
      { text: "Early", start: 100, end: 250, confidence: 0.8, word_is_final: true },
    ],
  });
  assert.equal(evictedEarly, null);

  // An utterance at 31,000..31,500ms is within the retained [32000..512000) window
  const recent = retainer.finalizeTurnAudio("1:1", {
    turn_order: 1,
    transcript: "Recent speech",
    end_of_turn: true,
    words: [
      {
        text: "Recent",
        start: 31000,
        end: 31500,
        confidence: 0.91,
        word_is_final: true,
      },
    ],
  });
  assert.ok(recent);
  assert.equal(recent.startSample, (31000 - UTTERANCE_AUDIO_PADDING_MS) * AUDIO_SAMPLES_PER_MS);
  assert.equal(recent.endSample, (31500 + UTTERANCE_AUDIO_PADDING_MS) * AUDIO_SAMPLES_PER_MS);
});

// ---------------------------------------------------------------------------
// 2. Utterance Extraction, Padding, Clamping, Fallbacks & Duplicates
// ---------------------------------------------------------------------------

test("3C-1.3 Word-timestamp extraction slices 16 samples/ms with +/-250ms padding and boundary clamping", () => {
  const retainer = createUtteranceAudioRetainer({ maxRollingSamples: 16000 }); // 1000ms window
  // Append 15 chunks * 1600 = 24,000 samples (1500ms); rolling window retains [8000, 24000)
  appendSequentialChunks(retainer, 15, 1600, true);

  // Words span [600ms, 1450ms] -> requested [350ms=5600, 1700ms=27200]
  // Must clamp cleanly to [availableStart=8000, availableEnd=24000)
  const clamped = retainer.finalizeTurnAudio("1:2", {
    turn_order: 2,
    transcript: "Water please",
    end_of_turn: true,
    words: [
      { text: "Water", start: 600, end: 900, confidence: 0.72, word_is_final: true },
      { text: "please", start: 950, end: 1450, confidence: 0.85, word_is_final: true },
    ],
  });

  assert.ok(clamped);
  assert.equal(clamped.hasWordTimings, true);
  assert.equal(clamped.startSample, 8000);
  assert.equal(clamped.endSample, 24000);
  assert.equal(clamped.pcm.length, 16000);
  assert.equal(clamped.pcm[0], (8000 % 30000) - 15000);
  assert.equal(clamped.pcm[15999], (23999 % 30000) - 15000);
});

test("3C-1.4 Fallback slicing handles empty words with and without partial activity and ignores invalid/empty turns", () => {
  const retainer = createUtteranceAudioRetainer();

  // Append 10 chunks (1000ms = 16,000 samples)
  appendSequentialChunks(retainer, 10, 1600, true);
  // First turn with word timings ends unpadded at 500ms = 8,000 samples
  const t1 = retainer.finalizeTurnAudio("1:0", {
    turn_order: 0,
    transcript: "Hello",
    end_of_turn: true,
    words: [{ text: "Hello", start: 100, end: 500, confidence: 0.9, word_is_final: true }],
  });
  assert.ok(t1);

  // Append 5 more chunks (total = 24,000 samples = 1500ms); record partial activity at 16,000
  retainer.recordTurnActivity({
    turn_order: 1,
    transcript: "Wa",
    end_of_turn: false,
  });
  appendSequentialChunks(retainer, 5, 1600, true, 16000);

  const fallbackWithPartial = retainer.finalizeTurnAudio("1:1", {
    turn_order: 1,
    transcript: "Water",
    end_of_turn: true,
  });
  assert.ok(fallbackWithPartial);
  assert.equal(fallbackWithPartial.hasWordTimings, false);
  // trackedStart (16000) - 250ms (4000) = 12000 >= floor (8000)
  assert.equal(
    fallbackWithPartial.startSample,
    16000 - FALLBACK_LEADING_PADDING_MS * AUDIO_SAMPLES_PER_MS,
  );
  assert.equal(fallbackWithPartial.endSample, 24000);

  // Empty finalized turn or non-final turn must return null and not store cache entries
  const beforeCount = retainer.getStats().cachedUtteranceCount;
  assert.equal(
    retainer.finalizeTurnAudio("1:2", {
      turn_order: 2,
      transcript: "   ",
      end_of_turn: true,
    }),
    null,
  );
  assert.equal(
    retainer.finalizeTurnAudio("1:2", {
      turn_order: 2,
      transcript: "Partial text",
      end_of_turn: false,
    }),
    null,
  );
  assert.equal(retainer.getStats().cachedUtteranceCount, beforeCount);

  // Fallback without any partial tracking uses bounded MAX_NO_PARTIAL_FALLBACK_MS window
  appendSequentialChunks(retainer, 50, 1600, true, 24000); // +5000ms -> total 104,000
  const fallbackNoPartial = retainer.finalizeTurnAudio("1:3", {
    turn_order: 3,
    transcript: "Help",
    end_of_turn: true,
  });
  assert.ok(fallbackNoPartial);
  assert.equal(
    fallbackNoPartial.startSample,
    104000 - MAX_NO_PARTIAL_FALLBACK_MS * AUDIO_SAMPLES_PER_MS,
  );
  assert.equal(fallbackNoPartial.endSample, 104000);
});

test("3C-1.5 Duplicate finalized TurnEvent does not duplicate cache entries and upgrades fallback only when words arrive", () => {
  const retainer = createUtteranceAudioRetainer();
  appendSequentialChunks(retainer, 20, 1600, true); // 32,000 samples (2000ms)

  // Initial final without words
  const initial = retainer.finalizeTurnAudio("1:4", {
    turn_order: 4,
    transcript: "Call mom",
    end_of_turn: true,
  });
  assert.ok(initial);
  assert.equal(initial.hasWordTimings, false);
  assert.equal(retainer.getStats().cachedUtteranceCount, 1);

  // Formatted duplicate arrives with exact word timings
  const upgraded = retainer.finalizeTurnAudio("1:4", {
    turn_order: 4,
    transcript: "Call Mom.",
    end_of_turn: true,
    words: [
      { text: "Call", start: 500, end: 750, confidence: 0.9, word_is_final: true },
      { text: "Mom.", start: 800, end: 1100, confidence: 0.92, word_is_final: true },
    ],
  });
  assert.ok(upgraded);
  assert.equal(upgraded.hasWordTimings, true);
  assert.equal(retainer.getStats().cachedUtteranceCount, 1);
  assert.equal(upgraded.startSample, (500 - 250) * AUDIO_SAMPLES_PER_MS);
  assert.equal(upgraded.endSample, (1100 + 250) * AUDIO_SAMPLES_PER_MS);

  // Third duplicate without words or with different words preserves existing word-timed entry
  const third = retainer.finalizeTurnAudio("1:4", {
    turn_order: 4,
    transcript: "Call Mom.",
    end_of_turn: true,
    words: [
      { text: "Call", start: 600, end: 700, confidence: 0.9, word_is_final: true },
    ],
  });
  assert.equal(third, upgraded);
  assert.equal(retainer.getStats().cachedUtteranceCount, 1);
});

test("3C-1.6 Cache enforces MAX_CACHED_UTTERANCES (10) and MAX_CACHED_AUDIO_BYTES (2 MB) via FIFO eviction", () => {
  assert.equal(MAX_CACHED_UTTERANCES, 10);
  assert.equal(MAX_CACHED_AUDIO_BYTES, 2 * 1024 * 1024);

  // Test utterance count cap (10)
  const countRetainer = createUtteranceAudioRetainer();
  appendSequentialChunks(countRetainer, 120, 1600, true); // 12 seconds = 192,000 samples

  for (let i = 0; i < 12; i += 1) {
    const startMs = i * 900 + 250;
    const endMs = startMs + 400;
    countRetainer.finalizeTurnAudio(`1:${i}`, {
      turn_order: i,
      transcript: `Utterance ${i}`,
      end_of_turn: true,
      words: [
        { text: "Utterance", start: startMs, end: endMs, confidence: 0.9, word_is_final: true },
      ],
    });
  }

  assert.equal(countRetainer.getStats().cachedUtteranceCount, 10);
  assert.equal(countRetainer.getUtteranceAudio("1:0"), null);
  assert.equal(countRetainer.getUtteranceAudio("1:1"), null);
  assert.ok(countRetainer.getUtteranceAudio("1:2"));
  assert.ok(countRetainer.getUtteranceAudio("1:11"));

  // Test byte budget cap with smaller configured ceiling (100,000 bytes = 50,000 samples max total)
  const byteRetainer = createUtteranceAudioRetainer({
    maxCachedUtterances: 50,
    maxCachedBytes: 100000,
  });
  appendSequentialChunks(byteRetainer, 100, 1600, true); // 10,000ms = 160,000 samples

  // 3 utterances each ~1.25s = 20,000 samples = 40,000 bytes -> 3rd triggers eviction of 1st (80,000 <= 100,000)
  for (let i = 0; i < 3; i += 1) {
    const startMs = i * 2000 + 300;
    const endMs = startMs + 750; // +500ms padding = 1250ms = 20,000 samples = 40,000 bytes
    const res = byteRetainer.finalizeTurnAudio(`2:${i}`, {
      turn_order: i,
      transcript: `Turn ${i}`,
      end_of_turn: true,
      words: [{ text: "Turn", start: startMs, end: endMs, confidence: 0.9, word_is_final: true }],
    });
    assert.ok(res);
  }
  assert.ok(byteRetainer.getStats().cachedAudioBytes <= 100000);
  assert.equal(byteRetainer.getStats().cachedUtteranceCount, 2);
  assert.equal(byteRetainer.getUtteranceAudio("2:0"), null);
  assert.ok(byteRetainer.getUtteranceAudio("2:1"));
  assert.ok(byteRetainer.getUtteranceAudio("2:2"));
});

// ---------------------------------------------------------------------------
// 3. Continuation Group Audio Retrieval
// ---------------------------------------------------------------------------

test("3C-1.7 Continuation group retrieval concatenates single & multi-utterance PCM chronologically without gaps and handles missing/truncated cases", () => {
  assert.equal(MAX_CONTINUATION_AUDIO_SAMPLES, 240000);

  const retainer2 = createUtteranceAudioRetainer({
    maxContinuationSamples: 32000, // 2000ms cap
  });
  appendSequentialChunks(retainer2, 40, 1600, true);

  const a = retainer2.finalizeTurnAudio("1:0", {
    turn_order: 0,
    transcript: "Can you",
    end_of_turn: true,
    words: [{ text: "Can", start: 300, end: 400, confidence: 0.9, word_is_final: true }], // [800, 10400) -> 9600 samples
  });
  const b = retainer2.finalizeTurnAudio("1:1", {
    turn_order: 1,
    transcript: "bring my glasses",
    end_of_turn: true,
    words: [{ text: "glasses", start: 1500, end: 1700, confidence: 0.88, word_is_final: true }], // [20000, 31200) -> 11200 samples
  });
  const c = retainer2.finalizeTurnAudio("1:2", {
    turn_order: 2,
    transcript: "from the table",
    end_of_turn: true,
    words: [{ text: "table", start: 2500, end: 3000, confidence: 0.9, word_is_final: true }], // [36000, 52000) -> 16000 samples
  });
  assert.ok(a && b && c);

  // Empty keys
  const emptyRes = retainer2.getContinuationGroupAudio([]);
  assert.equal(emptyRes.available, false);
  if (!emptyRes.available) assert.equal(emptyRes.reason, "empty_keys");

  // Single utterance retrieval
  const singleRes = retainer2.getContinuationGroupAudio(["1:0"]);
  assert.equal(singleRes.available, true);
  if (singleRes.available) {
    assert.deepEqual(singleRes.includedUtteranceIds, ["1:0"]);
    assert.deepEqual(singleRes.missingUtteranceIds, []);
    assert.equal(singleRes.truncated, false);
    assert.equal(singleRes.pcm.length, a.pcm.length);
    assert.equal(singleRes.sampleRate, 16000);
  }

  // Two-utterance chronological concatenation (9600 + 11200 = 20800 <= 32000), deduplicating repeated key
  const twoRes = retainer2.getContinuationGroupAudio(["1:0", "1:0", "1:1"]);
  assert.equal(twoRes.available, true);
  if (twoRes.available) {
    assert.deepEqual(twoRes.includedUtteranceIds, ["1:0", "1:1"]);
    assert.deepEqual(twoRes.missingUtteranceIds, []);
    assert.equal(twoRes.truncated, false);
    assert.equal(twoRes.pcm.length, a.pcm.length + b.pcm.length);
    // Exact boundary splice with zero gap
    assert.equal(twoRes.pcm[a.pcm.length - 1], a.pcm[a.pcm.length - 1]);
    assert.equal(twoRes.pcm[a.pcm.length], b.pcm[0]);
  }

  // Partial missing utterance
  const partialMissing = retainer2.getContinuationGroupAudio(["1:99", "1:1"]);
  assert.equal(partialMissing.available, true);
  if (partialMissing.available) {
    assert.deepEqual(partialMissing.includedUtteranceIds, ["1:1"]);
    assert.deepEqual(partialMissing.missingUtteranceIds, ["1:99"]);
  }

  // All missing utterances
  const allMissing = retainer2.getContinuationGroupAudio(["1:98", "1:99"]);
  assert.equal(allMissing.available, false);
  if (!allMissing.available) {
    assert.equal(allMissing.reason, "audio_unavailable");
    assert.deepEqual(allMissing.missingUtteranceIds, ["1:98", "1:99"]);
  }

  // Truncation over cap (9600 + 11200 + 16000 = 36800 > 32000)
  const truncatedRes = retainer2.getContinuationGroupAudio(["1:0", "1:1", "1:2"]);
  assert.equal(truncatedRes.available, true);
  if (truncatedRes.available) {
    assert.equal(truncatedRes.truncated, true);
    assert.equal(truncatedRes.pcm.length, 32000);
    assert.equal(truncatedRes.durationMs, 2000);
    assert.deepEqual(truncatedRes.includedUtteranceIds, ["1:0", "1:1", "1:2"]);
  }
});

// ---------------------------------------------------------------------------
// 4. Partner Reply Isolation & Lifecycle Cleanup
// ---------------------------------------------------------------------------

test("3C-1.8 Partner Reply mode retains no audio, isolates retrieval, and clear() wipes prior session state", () => {
  const retainer = createUtteranceAudioRetainer();

  // In Partner Reply mode (retainAudio = false), sample clock advances without retaining audio
  appendSequentialChunks(retainer, 5, 1600, false);
  assert.equal(retainer.getStats().totalSamplesSent, 8000);
  assert.equal(retainer.getStats().rollingSamples, 0);
  assert.equal(retainer.getStats().rollingChunkCount, 0);

  const replyFinal = retainer.finalizeTurnAudio(
    "1:0",
    {
      turn_order: 0,
      transcript: "How are you doing today?",
      end_of_turn: true,
      words: [
        { text: "How", start: 100, end: 250, confidence: 0.98, word_is_final: true },
      ],
    },
    false,
  );
  assert.equal(replyFinal, null);
  assert.equal(retainer.getStats().cachedUtteranceCount, 0);

  // Switch to Reconstruct mode mid-session: sample offsets stay aligned with stream clock
  appendSequentialChunks(retainer, 5, 1600, true, 8000); // samples [8000, 16000)
  const userFinal = retainer.finalizeTurnAudio(
    "1:1",
    {
      turn_order: 1,
      transcript: "Tired today",
      end_of_turn: true,
      words: [
        { text: "Tired", start: 600, end: 850, confidence: 0.72, word_is_final: true },
      ],
    },
    true,
  );
  assert.ok(userFinal);
  assert.equal(userFinal.startSample, 8000);

  const targetTurn: SuggestionTargetTurn = {
    turnKey: "1:1",
    contributingTurnKeys: ["1:1"],
    text: "Tired today",
    timestamp: "12:00:02",
  };

  // Mode helper blocks access in reply mode, allows in reconstruct mode
  const isolated = retrieveTurnAudioForMode({
    mode: "reply",
    targetTurn,
    getContinuationGroupAudio: (ids) => retainer.getContinuationGroupAudio(ids),
  });
  assert.equal(isolated.available, false);
  if (!isolated.available) {
    assert.equal(isolated.reason, "reply_mode_isolated");
  }

  const allowed = retrieveTurnAudioForMode({
    mode: "reconstruct",
    targetTurn,
    getContinuationGroupAudio: (ids) => retainer.getContinuationGroupAudio(ids),
  });
  assert.equal(allowed.available, true);
  if (allowed.available) {
    assert.deepEqual(allowed.includedUtteranceIds, ["1:1"]);
  }

  // clear() on stop / clearTranscript / error / close / unmount removes everything
  retainer.clear();
  assert.deepEqual(retainer.getStats(), {
    totalSamplesSent: 0,
    rollingSamples: 0,
    rollingChunkCount: 0,
    cachedUtteranceCount: 0,
    cachedAudioBytes: 0,
  });
  assert.equal(retainer.getUtteranceAudio("1:1"), null);
  assert.equal(retainer.getContinuationGroupAudio(["1:1"]).available, false);
});

// ---------------------------------------------------------------------------
// 5. Regression: Existing Metadata, Continuation & Gemini Config Unchanged
// ---------------------------------------------------------------------------

test("3C-1.9 Existing acoustic metadata extraction, continuation buffering, opportunity gating, and Gemini config remain intact", () => {
  const turnEvent: Pick<
    TurnEvent,
    "transcript" | "words" | "end_of_turn_confidence"
  > = {
    transcript: "Need water now.",
    end_of_turn_confidence: 0.9,
    words: [
      { text: "Need", start: 100, end: 300, confidence: 0.71, word_is_final: true },
      { text: "water", start: 320, end: 600, confidence: 0.89, word_is_final: true },
      { text: "now.", start: 620, end: 850, confidence: 0.93, word_is_final: true },
    ],
  };

  const meta = extractTurnAcousticMetadata(turnEvent);
  assert.ok(meta);
  assert.equal(meta.durationMs, 750);
  assert.equal(meta.wordCount, 3);
  assert.deepEqual(meta.lowConfidenceWords, ["Need"]);

  const u1: FinalizedUtterance = {
    id: "1:0",
    turnOrder: 0,
    text: "I want to",
    timestamp: "12:00:00",
    acousticMetadata: meta,
  };
  const u2: FinalizedUtterance = {
    id: "1:1",
    turnOrder: 1,
    text: "go outside.",
    timestamp: "12:00:01",
  };
  const turn1: ConversationTurn = {
    turnKey: "1:0",
    role: "user",
    text: u1.text,
    timestamp: u1.timestamp,
    isFinal: true,
    acousticMetadata: meta,
  };
  const turn2: ConversationTurn = {
    turnKey: "1:1",
    role: "user",
    text: u2.text,
    timestamp: u2.timestamp,
    isFinal: true,
  };

  const step1 = stepContinuationBuffer({
    buffer: null,
    recentUnit: null,
    nextTurn: turn1,
    nowMs: 1000,
    mode: "reconstruct",
  });
  assert.equal(step1.kind, "hold");
  if (step1.kind === "hold") {
    const step2 = stepContinuationBuffer({
      buffer: step1.buffer,
      recentUnit: null,
      nextTurn: turn2,
      nowMs: 1600,
      mode: "reconstruct",
    });
    assert.equal(step2.kind, "flush_now");
    if (step2.kind === "flush_now") {
      assert.equal(step2.turnsToEvaluate.length, 2);
    }
  }

  const target = buildTargetTurnFromGroup([turn1, turn2], [u1, u2]);
  assert.deepEqual(target.contributingTurnKeys, ["1:0", "1:1"]);
  assert.equal(target.turnKey, "1:1");

  assert.equal(assessReconstructionOpportunity(turn2).shouldEvaluate, true);
  assert.equal(
    assessResponseOpportunity({ ...turn2, role: "speaker", text: "Do you want water?" }, [])
      .shouldEvaluate,
    true,
  );

  const geminiCfg = buildGeminiRequestConfig({
    mode: "reconstruct",
    history: [],
    latestFinalUtterance: turn2,
  });
  assert.equal(geminiCfg.config.responseMimeType, "application/json");
});

// ---------------------------------------------------------------------------
// 6. Milestone 3C-1.1 Lifecycle Correction & Audio Edge-Case Fixes
// ---------------------------------------------------------------------------

test("3C-1.10 resetActiveCapture preserves finalized cache across stop/restart without cross-session collisions while enforcing limits", () => {
  const retainer = createUtteranceAudioRetainer({
    maxCachedUtterances: 3,
  });

  // Session 1
  appendSequentialChunks(retainer, 15, 1600, true, 0); // 1500ms = 24,000 samples
  const s1u0 = retainer.finalizeTurnAudio("1:0", {
    turn_order: 0,
    transcript: "Old water request",
    end_of_turn: true,
    words: [{ text: "water", start: 300, end: 600, confidence: 0.9, word_is_final: true }],
  });
  assert.ok(s1u0);
  assert.equal(s1u0.truncated, false);
  const s1Sample0 = s1u0.pcm[0];

  // Stop listening + start new session both reset active capture state only
  retainer.resetActiveCapture();
  let stats = retainer.getStats();
  assert.equal(stats.totalSamplesSent, 0);
  assert.equal(stats.rollingSamples, 0);
  assert.equal(stats.rollingChunkCount, 0);
  assert.equal(stats.cachedUtteranceCount, 1);
  assert.ok(stats.cachedAudioBytes > 0);
  assert.equal(retainer.getUtteranceAudio("1:0")?.length, s1u0.pcm.length);

  // Starting session 3 (stop incremented 1->2, start incremented 2->3) preserves "1:0"
  retainer.resetActiveCapture();
  appendSequentialChunks(retainer, 15, 1600, true, 5000);
  const s3u0 = retainer.finalizeTurnAudio("3:0", {
    turn_order: 0,
    transcript: "New session tea",
    end_of_turn: true,
    words: [{ text: "tea", start: 300, end: 600, confidence: 0.9, word_is_final: true }],
  });
  assert.ok(s3u0);
  assert.notEqual(s3u0.pcm[0], s1Sample0);
  assert.equal(retainer.getUtteranceAudio("1:0")?.[0], s1Sample0);
  assert.equal(retainer.getUtteranceAudio("3:0")?.[0], s3u0.pcm[0]);

  // Cache eviction limits continue to apply across sessions
  const s3u1 = retainer.finalizeTurnAudio("3:1", {
    turn_order: 1,
    transcript: "Second",
    end_of_turn: true,
    words: [{ text: "Second", start: 700, end: 900, confidence: 0.9, word_is_final: true }],
  });
  const s3u2 = retainer.finalizeTurnAudio("3:2", {
    turn_order: 2,
    transcript: "Third",
    end_of_turn: true,
    words: [{ text: "Third", start: 1000, end: 1200, confidence: 0.9, word_is_final: true }],
  });
  assert.ok(s3u1 && s3u2);
  assert.equal(retainer.getStats().cachedUtteranceCount, 3);
  assert.equal(retainer.getUtteranceAudio("1:0"), null);
  assert.ok(retainer.getUtteranceAudio("3:0"));
});

test("3C-1.11 Pending/flushed continuation retrieval succeeds after stop transition resets active capture", () => {
  const retainer = createUtteranceAudioRetainer();
  appendSequentialChunks(retainer, 25, 1600, true); // 2500ms

  const a = retainer.finalizeTurnAudio("1:0", {
    turn_order: 0,
    transcript: "Could you",
    end_of_turn: true,
    words: [{ text: "Could", start: 300, end: 600, confidence: 0.9, word_is_final: true }],
  });
  const b = retainer.finalizeTurnAudio("1:1", {
    turn_order: 1,
    transcript: "open the window",
    end_of_turn: true,
    words: [{ text: "window", start: 1200, end: 1700, confidence: 0.88, word_is_final: true }],
  });
  assert.ok(a && b);

  // Stop listening fires: listening -> stopping triggers flushPendingBuffer while retainer resets active capture
  assert.equal(shouldFlushBufferOnListeningTransition("listening", "stopping"), true);
  assert.equal(shouldFlushBufferOnListeningTransition("listening", "error"), true);
  assert.equal(shouldFlushBufferOnListeningTransition("listening", "idle"), true);
  retainer.resetActiveCapture();

  const targetTurn: SuggestionTargetTurn = {
    turnKey: "1:1",
    contributingTurnKeys: ["1:0", "1:1"],
    text: "Could you open the window",
    timestamp: "12:00:02",
  };

  // Both pending/flushed request and subsequent manual Reconstruct Now retrieve combined audio
  const retrieved = retrieveTurnAudioForMode({
    mode: "reconstruct",
    targetTurn,
    getContinuationGroupAudio: (ids) => retainer.getContinuationGroupAudio(ids),
  });
  assert.equal(retrieved.available, true);
  if (retrieved.available) {
    assert.deepEqual(retrieved.includedUtteranceIds, ["1:0", "1:1"]);
    assert.equal(retrieved.pcm.length, a.pcm.length + b.pcm.length);
  }

  // Clear transcript / unmount wipes everything
  retainer.clear();
  assert.equal(retainer.getStats().cachedUtteranceCount, 0);
  assert.equal(retainer.getStats().cachedAudioBytes, 0);
  assert.equal(
    retrieveTurnAudioForMode({
      mode: "reconstruct",
      targetTurn,
      getContinuationGroupAudio: (ids) => retainer.getContinuationGroupAudio(ids),
    }).available,
    false,
  );
});

test("3C-1.12 Lifecycle call sites in useSpeechTranscription.ts map stop/start/error/close to resetActiveCapture and clearTranscript/unmount to clear", () => {
  const hookPath = path.resolve(
    process.cwd(),
    "src/hooks/useSpeechTranscription.ts",
  );
  const src = fs.readFileSync(hookPath, "utf8");

  const resetCalls = src.match(/audioRetainerRef\.current\.resetActiveCapture\(\)/g) ?? [];
  assert.equal(
    resetCalls.length,
    5,
    "Expected stopListening, startListening, error, close, and audio-init catch to call resetActiveCapture()",
  );

  // clearTranscript calls audioRetainerRef.current.clear(), and unmount calls retainer.clear()
  const clearCalls = src.match(/audioRetainerRef\.current\.clear\(\)/g) ?? [];
  assert.equal(
    clearCalls.length,
    1,
    "Only clearTranscript() should call audioRetainerRef.current.clear()",
  );
  assert.match(
    src,
    /const retainer = audioRetainerRef\.current;[\s\S]*retainer\.clear\(\);/,
    "Unmount cleanup must clear all retained audio",
  );
});

test("3C-1.13 Word-timed slicing rejects clips containing only trailing padding after spoken interval eviction", () => {
  const retainer = createUtteranceAudioRetainer({
    maxRollingSamples: 8000, // 500ms rolling window
  });

  // Push 1200ms = 19,200 samples; rolling window retains [11200..19200) = [700ms..1200ms)
  appendSequentialChunks(retainer, 12, 1600, true);

  // Spoken words ended at 700ms (11,200), so padded end is 950ms (15,200).
  // [11200..15200) is ONLY the 250ms trailing padding; 0 samples of spoken speech remain!
  const paddingOnly = retainer.finalizeTurnAudio("1:0", {
    turn_order: 0,
    transcript: "Evicted speech",
    end_of_turn: true,
    words: [
      { text: "Evicted", start: 300, end: 500, confidence: 0.85, word_is_final: true },
      { text: "speech", start: 520, end: 700, confidence: 0.85, word_is_final: true },
    ],
  });
  assert.equal(paddingOnly, null);
  assert.equal(retainer.getStats().cachedUtteranceCount, 0);

  // If even part of the spoken unpadded interval (e.g., 750ms..850ms) overlaps [700ms..1200ms), retain it
  const overlapping = retainer.finalizeTurnAudio("1:1", {
    turn_order: 1,
    transcript: "Overlapping speech",
    end_of_turn: true,
    words: [
      { text: "Overlapping", start: 600, end: 850, confidence: 0.9, word_is_final: true },
    ],
  });
  assert.ok(overlapping);
  assert.equal(overlapping.startSample, 11200);
  assert.equal(overlapping.endSample, (850 + 250) * AUDIO_SAMPLES_PER_MS);
});

test("3C-1.14 Utterances exceeding 15 seconds (240,000 samples) set truncated: true on entry and group retrieval", () => {
  assert.equal(MAX_UTTERANCE_AUDIO_SAMPLES, 240000);

  const retainer = createUtteranceAudioRetainer();
  // Push 200 chunks * 1600 = 320,000 samples (20s)
  appendSequentialChunks(retainer, 200, 1600, true);

  // Short utterance <= 15s -> truncated: false
  const normal = retainer.finalizeTurnAudio("1:0", {
    turn_order: 0,
    transcript: "Short utterance",
    end_of_turn: true,
    words: [{ text: "Short", start: 500, end: 1500, confidence: 0.9, word_is_final: true }],
  });
  assert.ok(normal);
  assert.equal(normal.truncated, false);

  // Long utterance spanning 1000ms..18000ms (17s speech + 500ms pad = 17.5s > 15s) -> truncated: true
  const longTurn = retainer.finalizeTurnAudio("1:1", {
    turn_order: 1,
    transcript: "Very long sustained dysarthric utterance",
    end_of_turn: true,
    words: [
      { text: "Very", start: 1000, end: 5000, confidence: 0.8, word_is_final: true },
      { text: "long", start: 6000, end: 18000, confidence: 0.82, word_is_final: true },
    ],
  });
  assert.ok(longTurn);
  assert.equal(longTurn.truncated, true);
  assert.equal(longTurn.pcm.length, MAX_UTTERANCE_AUDIO_SAMPLES);
  assert.equal(longTurn.endSample, (18000 + UTTERANCE_AUDIO_PADDING_MS) * AUDIO_SAMPLES_PER_MS);
  assert.equal(longTurn.startSample, longTurn.endSample - MAX_UTTERANCE_AUDIO_SAMPLES);

  const groupRes = retainer.getContinuationGroupAudio(["1:1"]);
  assert.equal(groupRes.available, true);
  if (groupRes.available) {
    assert.equal(groupRes.truncated, true);
    assert.equal(groupRes.pcm.length, MAX_UTTERANCE_AUDIO_SAMPLES);
  }
});
