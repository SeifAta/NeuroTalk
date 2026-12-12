import test from "node:test";
import assert from "node:assert/strict";
import React from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { KokoroTTS } from "kokoro-js";
import type { ConversationTurn } from "../src/types/suggestions.ts";
import { createDraftGuard } from "../src/hooks/useResponseSuggestions.ts";
import {
  createProgressTracker,
  KOKORO_CONFIRMED_ENGLISH_VOICES,
  KOKORO_DEFAULT_VOICE,
  KOKORO_MODEL_ID,
  updateProgressTracker,
  type KokoroWorkerRequest,
  type KokoroWorkerResponse,
} from "../src/tts/kokoroConfig.ts";
import {
  createSpeechSynthesisController,
  isConfirmedSpeakableTurn,
  isKokoroSupported,
  isSpeechSynthesisSupported,
  KOKORO_FALLBACK_NOTICE,
  selectPreferredEnglishVoice,
  TTS_AUTOPLAY_BLOCKED_NOTICE,
  TTS_DEFAULT_LANG,
  TTS_UNSUPPORTED_MESSAGE,
  type KokoroWorkerLike,
  type PcmAudioPlayer,
  type SpeechSynthesisEnvironment,
  type SpeechSynthesisLike,
  type SpeechSynthesisUtteranceLike,
} from "../src/hooks/useSpeechSynthesis.ts";
import { ConfirmedMessagesPanel } from "../src/components/ConfirmedMessagesPanel.tsx";

function createMockSpeechEnv(voices: Partial<SpeechSynthesisVoice>[] = []) {
  const spokenUtterances: SpeechSynthesisUtteranceLike[] = [];
  let cancelCount = 0;
  let resumeCount = 0;
  let paused = false;
  const listeners = new Map<string, Set<EventListenerOrEventListenerObject>>();

  const synth: SpeechSynthesisLike = {
    get paused() {
      return paused;
    },
    speak(utterance) {
      spokenUtterances.push(utterance as unknown as SpeechSynthesisUtteranceLike);
    },
    cancel() {
      cancelCount += 1;
    },
    resume() {
      resumeCount += 1;
      paused = false;
    },
    getVoices() {
      return voices as SpeechSynthesisVoice[];
    },
    addEventListener(type, listener) {
      if (!listeners.has(type)) listeners.set(type, new Set());
      listeners.get(type)!.add(listener);
    },
    removeEventListener(type, listener) {
      listeners.get(type)?.delete(listener);
    },
  };

  return {
    synth,
    spokenUtterances,
    getCancelCount: () => cancelCount,
    getResumeCount: () => resumeCount,
    setPaused: (v: boolean) => {
      paused = v;
    },
    getListenerCount: (type: string) => listeners.get(type)?.size ?? 0,
    createUtterance: (text: string): SpeechSynthesisUtteranceLike => ({
      text,
      lang: "",
      voice: null,
      rate: 1,
      pitch: 1,
      volume: 1,
      onstart: null,
      onend: null,
      onerror: null,
    }),
  };
}

function createMockKokoroEnv(options?: {
  fallbackVoices?: Partial<SpeechSynthesisVoice>[];
  withBrowserFallback?: boolean;
}) {
  const workerRequests: KokoroWorkerRequest[] = [];
  let workerCreatedCount = 0;
  let workerTerminatedCount = 0;
  let activeWorker: KokoroWorkerLike | null = null;

  const playedPcm: Array<{
    pcm: Float32Array;
    sampleRate: number;
    callbacks: {
      onEnded: () => void;
      onError: (message: string) => void;
      onAutoplayBlocked?: () => void;
    };
  }> = [];
  let prepareCount = 0;
  let stopAudioCount = 0;
  let disposeAudioCount = 0;

  const speechMock = createMockSpeechEnv(options?.fallbackVoices);

  const emitFromWorker = (msg: KokoroWorkerResponse) => {
    activeWorker?.onmessage?.({ data: msg } as MessageEvent<KokoroWorkerResponse>);
  };

  const triggerWorkerError = () => {
    activeWorker?.onerror?.({ message: "Worker crashed" });
  };

  const env: SpeechSynthesisEnvironment = {
    createWorker: () => {
      workerCreatedCount += 1;
      const w: KokoroWorkerLike = {
        onmessage: null,
        onerror: null,
        postMessage(req) {
          workerRequests.push(req);
        },
        terminate() {
          workerTerminatedCount += 1;
        },
      };
      activeWorker = w;
      return w;
    },
    createPcmPlayer: (): PcmAudioPlayer => ({
      prepare() {
        prepareCount += 1;
      },
      play(pcm, sampleRate, callbacks) {
        playedPcm.push({ pcm, sampleRate, callbacks });
      },
      stop() {
        stopAudioCount += 1;
      },
      dispose() {
        disposeAudioCount += 1;
      },
    }),
    speechSynthesis:
      options?.withBrowserFallback === false ? null : speechMock.synth,
    createUtterance:
      options?.withBrowserFallback === false
        ? undefined
        : speechMock.createUtterance,
  };

  return {
    env,
    speechMock,
    workerRequests,
    playedPcm,
    emitFromWorker,
    triggerWorkerError,
    getWorkerCreatedCount: () => workerCreatedCount,
    getWorkerTerminatedCount: () => workerTerminatedCount,
    getPrepareCount: () => prepareCount,
    getStopAudioCount: () => stopAudioCount,
    getDisposeAudioCount: () => disposeAudioCount,
  };
}

function makeConfirmedTurn(
  seq: number,
  text: string,
  anchorKey = `1:${seq}`,
): ConversationTurn {
  return {
    turnKey: `user:${seq}:1000::after::${anchorKey}`,
    role: "user",
    text,
    timestamp: `12:00:0${seq}`,
    isFinal: true,
  };
}

test("TTS.1 Kokoro model constants and confirmed English voices match installed kokoro-js package", () => {
  assert.equal(KOKORO_MODEL_ID, "onnx-community/Kokoro-82M-v1.0-ONNX");
  assert.equal(KOKORO_DEFAULT_VOICE, "af_bella");

  const voicesGetter = Object.getOwnPropertyDescriptor(
    KokoroTTS.prototype,
    "voices",
  )?.get;
  assert.ok(voicesGetter, "KokoroTTS.prototype.voices getter should exist");
  const packageVoices = voicesGetter.call(null) as Record<
    string,
    { language?: string; name?: string }
  >;

  for (const voice of KOKORO_CONFIRMED_ENGLISH_VOICES) {
    assert.ok(
      Object.prototype.hasOwnProperty.call(packageVoices, voice.id),
      `Voice ${voice.id} must exist in kokoro-js`,
    );
    assert.match(packageVoices[voice.id].language ?? "", /^en-/i);
  }
});

test("TTS.2 Background preload starts without Speak click, prevents duplicate worker init, and auto-plays confirmed messages", () => {
  const mock = createMockKokoroEnv();
  const controller = createSpeechSynthesisController({ env: mock.env });

  // 1. Background preload starts without a Speak click
  controller.preload();
  controller.preload(); // Duplicate preload calls do not spawn a second worker
  assert.equal(mock.getWorkerCreatedCount(), 1);
  assert.equal(controller.getState().isPreloading, true);
  assert.equal(controller.getState().isModelReady, false);
  assert.deepEqual(mock.workerRequests, [{ type: "preload" }]);

  // Progress during background preload (requestId: null) updates state cleanly
  mock.emitFromWorker({
    type: "stage",
    requestId: null,
    stage: "loading_model",
    device: "wasm",
  });
  mock.emitFromWorker({
    type: "progress",
    requestId: null,
    status: "progress",
    file: "onnx/model_quantized.onnx",
    progress: 38,
    loaded: 380,
    total: 1000,
    device: "wasm",
  });
  assert.equal(controller.getState().modelProgress?.progress, 38);
  assert.equal(controller.getState().phase, "idle");

  // 2. User confirms while model is still preloading -> shares same worker & queues generation
  const msg1 = makeConfirmedTurn(1, "I would like a glass of water.");
  assert.equal(controller.speak(msg1, { isAutoPlayback: true }), true);
  assert.equal(mock.getWorkerCreatedCount(), 1);
  assert.equal(mock.getPrepareCount(), 1);
  assert.equal(controller.getState().phase, "loading_model");
  assert.equal(controller.getState().activeMessageId, msg1.turnKey);

  // Model finishes loading and transitions to generating -> speaking automatically
  mock.emitFromWorker({ type: "ready", device: "wasm" });
  assert.equal(controller.getState().isModelReady, true);
  assert.equal(controller.getState().isPreloading, false);

  mock.emitFromWorker({
    type: "stage",
    requestId: 1,
    stage: "generating",
    device: "wasm",
  });
  assert.equal(controller.getState().phase, "generating");

  const samplePcm = new Float32Array([0.1, -0.2, 0.3, -0.4]);
  mock.emitFromWorker({
    type: "audio",
    requestId: 1,
    pcmBuffer: samplePcm.buffer.slice(0),
    sampleRate: 24000,
    device: "wasm",
    voice: "af_bella",
  });
  assert.equal(controller.getState().phase, "speaking");
  assert.equal(controller.getState().speakingMessageId, msg1.turnKey);
  assert.equal(mock.playedPcm.length, 1);

  mock.playedPcm[0].callbacks.onEnded();
  assert.equal(controller.getState().phase, "idle");
  assert.deepEqual(controller.getState().spokenMessageIds, [msg1.turnKey]);

  // 3. Duplicate auto-playback for the same confirmed message is ignored (e.g. rerender/duplicate callback)
  assert.equal(controller.speak(msg1, { isAutoPlayback: true }), false);
  assert.equal(mock.playedPcm.length, 1);

  // 4. Manual replay uses cached PCM without worker regeneration
  assert.equal(controller.speak(msg1), true);
  assert.equal(mock.playedPcm.length, 2);
  assert.equal(
    mock.workerRequests.filter((r) => r.type === "generate").length,
    1,
  );
  mock.playedPcm[1].callbacks.onEnded();

  // 5. Subsequent confirmed message skips loading_model and goes straight to generating
  const msg2 = makeConfirmedTurn(2, "Thank you.");
  assert.equal(controller.speak(msg2, { isAutoPlayback: true }), true);
  assert.equal(mock.getWorkerCreatedCount(), 1);
  assert.equal(controller.getState().phase, "generating");
  assert.equal(
    mock.workerRequests.filter((r) => r.type === "generate").length,
    2,
  );
});

test("TTS.3 Edited confirmed text is spoken verbatim and unconfirmed/draft turns are blocked", () => {
  const mock = createMockKokoroEnv();
  const controller = createSpeechSynthesisController({ env: mock.env });

  const unconfirmedAsr: ConversationTurn = {
    turnKey: "1:0",
    role: "user",
    text: "I want war or",
    timestamp: "12:00:01",
    isFinal: true,
  };
  const partnerTurn: ConversationTurn = {
    turnKey: "1:1",
    role: "speaker",
    text: "Did you want tea?",
    timestamp: "12:00:02",
    isFinal: true,
  };
  assert.equal(isConfirmedSpeakableTurn(unconfirmedAsr), false);
  assert.equal(isConfirmedSpeakableTurn(partnerTurn), false);
  assert.equal(controller.speak(unconfirmedAsr), false);
  assert.equal(controller.speak(partnerTurn), false);
  assert.equal(mock.getWorkerCreatedCount(), 0);

  const guard = createDraftGuard();
  guard.stage("1:0:cand:1", "I want water.");
  guard.stage("1:0:cand:1", "I want warm water, please.");
  const confirmedEdited = guard.consumeForConfirmation("1:0", "12:00:04");
  assert.ok(confirmedEdited);

  assert.equal(controller.speak(confirmedEdited, { isAutoPlayback: true }), true);
  assert.equal(mock.workerRequests.length, 1);
  assert.equal(
    (mock.workerRequests[0] as Extract<KokoroWorkerRequest, { type: "generate" }>)
      .text,
    "I want warm water, please.",
  );
});

test("TTS.4 Stop cancels pending synthesis & active playback and newer confirmations cancel older ones", () => {
  const mock = createMockKokoroEnv();
  const controller = createSpeechSynthesisController({ env: mock.env });
  const msg1 = makeConfirmedTurn(1, "First confirmed message.");
  const msg2 = makeConfirmedTurn(2, "Second confirmed message.");

  controller.speak(msg1, { isAutoPlayback: true });
  assert.equal(controller.getState().phase, "loading_model");
  controller.stop();
  assert.equal(controller.getState().phase, "idle");
  assert.equal(controller.getState().activeMessageId, null);
  assert.deepEqual(mock.workerRequests[1], { type: "cancel", requestId: 1 });

  // Stale audio arriving for cancelled request 1 must NOT play
  mock.emitFromWorker({
    type: "audio",
    requestId: 1,
    pcmBuffer: new Float32Array([0.5]).buffer,
    sampleRate: 24000,
    device: "wasm",
    voice: "af_bella",
  });
  assert.equal(mock.playedPcm.length, 0);

  // Confirm msg1 manually then immediately confirm msg2 before msg1 finishes
  controller.speak(msg1);
  const reqIdMsg1 = (
    mock.workerRequests[2] as Extract<KokoroWorkerRequest, { type: "generate" }>
  ).requestId;
  controller.speak(msg2, { isAutoPlayback: true });
  const reqIdMsg2 = (
    mock.workerRequests[4] as Extract<KokoroWorkerRequest, { type: "generate" }>
  ).requestId;
  assert.equal(controller.getState().activeMessageId, msg2.turnKey);

  // Stale audio for msg1 arrives late -> ignored
  mock.emitFromWorker({
    type: "audio",
    requestId: reqIdMsg1,
    pcmBuffer: new Float32Array([0.1]).buffer,
    sampleRate: 24000,
    device: "wasm",
    voice: "af_bella",
  });
  assert.equal(mock.playedPcm.length, 0);

  // Audio for msg2 arrives -> plays cleanly
  mock.emitFromWorker({
    type: "audio",
    requestId: reqIdMsg2,
    pcmBuffer: new Float32Array([0.2, 0.3]).buffer,
    sampleRate: 24000,
    device: "wasm",
    voice: "af_bella",
  });
  assert.equal(mock.playedPcm.length, 1);
  assert.equal(controller.getState().speakingMessageId, msg2.turnKey);
});

test("TTS.5 Autoplay block preserves generated PCM cache and exposes Play fallback without regeneration", () => {
  const mock = createMockKokoroEnv();
  const controller = createSpeechSynthesisController({ env: mock.env });
  const msg = makeConfirmedTurn(1, "Please turn down the lights.");

  controller.speak(msg, { isAutoPlayback: true });
  mock.emitFromWorker({
    type: "audio",
    requestId: 1,
    pcmBuffer: new Float32Array([0.25, -0.25]).buffer,
    sampleRate: 24000,
    device: "wasm",
    voice: "af_bella",
  });
  assert.equal(mock.playedPcm.length, 1);

  // Browser blocks automatic playback
  mock.playedPcm[0].callbacks.onAutoplayBlocked?.();
  assert.equal(controller.getState().phase, "idle");
  assert.equal(controller.getState().blockedAutoplayMessageId, msg.turnKey);
  assert.equal(
    controller.getState().autoplayBlockedNotice,
    TTS_AUTOPLAY_BLOCKED_NOTICE,
  );
  assert.equal(controller.getState().error, null);

  // User clicks Play -> plays directly from cached PCM without sending another worker generate
  assert.equal(controller.speak(msg), true);
  assert.equal(controller.getState().blockedAutoplayMessageId, null);
  assert.equal(controller.getState().speakingMessageId, msg.turnKey);
  assert.equal(mock.playedPcm.length, 2);
  assert.equal(
    mock.workerRequests.filter((r) => r.type === "generate").length,
    1,
  );
});

test("TTS.6 Kokoro initialization or preload failure gracefully falls back to browser SpeechSynthesis", () => {
  const mock = createMockKokoroEnv({
    fallbackVoices: [
      {
        name: "Samantha",
        lang: "en-US",
        localService: true,
        default: true,
      },
    ],
  });

  const controller = createSpeechSynthesisController({ env: mock.env });
  controller.preload();

  // Preload fails silently in background -> switches to browser_fallback cleanly
  mock.emitFromWorker({
    type: "preload_error",
    message: "Network offline",
  });
  assert.equal(mock.getWorkerTerminatedCount(), 1);
  assert.equal(controller.getState().engine, "browser_fallback");
  assert.equal(controller.getState().fallbackNotice, KOKORO_FALLBACK_NOTICE);
  assert.equal(controller.getState().error, null);

  const msg = makeConfirmedTurn(1, "Please adjust my pillow.");
  assert.equal(controller.speak(msg, { isAutoPlayback: true }), true);
  assert.equal(controller.getState().speakingMessageId, msg.turnKey);
  assert.equal(mock.speechMock.spokenUtterances.length, 1);
  assert.equal(
    mock.speechMock.spokenUtterances[0].text,
    "Please adjust my pillow.",
  );
  assert.equal(mock.speechMock.spokenUtterances[0].lang, TTS_DEFAULT_LANG);
  assert.equal(mock.speechMock.spokenUtterances[0].voice?.name, "Samantha");
});

test("TTS.7 Unmount/dispose terminates Kokoro worker, stops audio, and cleans up listeners", () => {
  const mock = createMockKokoroEnv();
  const controller = createSpeechSynthesisController({ env: mock.env });
  assert.equal(mock.speechMock.getListenerCount("voiceschanged"), 1);

  const msg = makeConfirmedTurn(1, "Please help me sit up.");
  controller.speak(msg);

  controller.dispose();
  assert.equal(mock.getWorkerTerminatedCount(), 1);
  assert.equal(mock.getDisposeAudioCount(), 1);
  assert.equal(mock.speechMock.getListenerCount("voiceschanged"), 0);
  assert.equal(controller.getState().phase, "idle");
  assert.equal(controller.getState().speakingMessageId, null);
  assert.equal(controller.speak(msg), false);
});

test("TTS.8 Unsupported browsers without Kokoro or SpeechSynthesis show clear fallback banner", () => {
  const unsupportedEnv: SpeechSynthesisEnvironment = {
    speechSynthesis: null,
    createWorker: null,
    createPcmPlayer: null,
    hasWorkerSupport: false,
    hasAudioPlaybackSupport: false,
  };
  assert.equal(isKokoroSupported(unsupportedEnv), false);
  assert.equal(isSpeechSynthesisSupported(unsupportedEnv), false);

  const controller = createSpeechSynthesisController({ env: unsupportedEnv });
  const msg = makeConfirmedTurn(1, "Water, please.");
  assert.equal(controller.getState().isSupported, false);
  assert.equal(controller.getState().engine, "unsupported");
  assert.equal(controller.speak(msg), false);
  assert.equal(controller.getState().error, TTS_UNSUPPORTED_MESSAGE);

  const html = renderToStaticMarkup(
    React.createElement(ConfirmedMessagesPanel, {
      confirmedMessages: [msg],
      isTtsSupported: false,
      ttsEngine: "unsupported",
      speakingMessageId: null,
      spokenMessageIds: [],
      ttsError: TTS_UNSUPPORTED_MESSAGE,
      onSpeak: () => {},
      onStop: () => {},
      onDismissTtsError: () => {},
    }),
  );

  assert.match(html, /Confirmed Messages/);
  assert.match(html, /Water, please\./);
  assert.match(html, /Text-to-speech playback is not supported in this browser/);
});

test("TTS.9 ConfirmedMessagesPanel renders Preparing voice, Generating speech, Speaking, Play fallback, and Stop/Replay UI", () => {
  const msg1 = makeConfirmedTurn(1, "I need my glasses.");
  const msg2 = makeConfirmedTurn(2, "Thank you.");

  const preparingHtml = renderToStaticMarkup(
    React.createElement(ConfirmedMessagesPanel, {
      confirmedMessages: [msg1, msg2],
      isTtsSupported: true,
      ttsEngine: "kokoro",
      activeDevice: "wasm",
      ttsPhase: "loading_model",
      activeMessageId: msg1.turnKey,
      speakingMessageId: null,
      spokenMessageIds: [],
      isPreloading: true,
      isModelReady: false,
      selectedVoice: "af_bella",
      modelProgress: {
        status: "progress",
        file: "onnx/model_quantized.onnx",
        progress: 65,
        loaded: 650,
        total: 1000,
        device: "wasm",
      },
      ttsError: null,
      onSpeak: () => {},
      onStop: () => {},
      onSelectVoice: () => {},
      onDismissTtsError: () => {},
    }),
  );

  assert.match(preparingHtml, /Preparing voice \(WASM\) · 65%/);
  assert.match(preparingHtml, /Stop generating speech for message 01/);
  assert.match(preparingHtml, /Bella \(US\)/);

  const generatingHtml = renderToStaticMarkup(
    React.createElement(ConfirmedMessagesPanel, {
      confirmedMessages: [msg1, msg2],
      isTtsSupported: true,
      ttsEngine: "kokoro",
      ttsPhase: "generating",
      activeMessageId: msg1.turnKey,
      speakingMessageId: null,
      spokenMessageIds: [],
      isPreloading: false,
      isModelReady: true,
      ttsError: null,
      onSpeak: () => {},
      onStop: () => {},
      onDismissTtsError: () => {},
    }),
  );

  assert.match(generatingHtml, /Generating speech…/);
  assert.doesNotMatch(generatingHtml, /Preparing voice/);

  const speakingHtml = renderToStaticMarkup(
    React.createElement(ConfirmedMessagesPanel, {
      confirmedMessages: [msg1, msg2],
      isTtsSupported: true,
      ttsEngine: "kokoro",
      ttsPhase: "speaking",
      activeMessageId: msg1.turnKey,
      speakingMessageId: msg1.turnKey,
      spokenMessageIds: [msg2.turnKey],
      isModelReady: true,
      ttsError: null,
      onSpeak: () => {},
      onStop: () => {},
      onDismissTtsError: () => {},
    }),
  );

  assert.match(speakingHtml, /Speaking…/);
  assert.match(speakingHtml, /Stop speaking message 01/);
  assert.match(speakingHtml, /Replay message 01/);
  assert.match(speakingHtml, /Replay message 02/);

  const blockedHtml = renderToStaticMarkup(
    React.createElement(ConfirmedMessagesPanel, {
      confirmedMessages: [msg1],
      isTtsSupported: true,
      ttsEngine: "kokoro",
      ttsPhase: "idle",
      activeMessageId: null,
      speakingMessageId: null,
      spokenMessageIds: [],
      blockedAutoplayMessageId: msg1.turnKey,
      autoplayBlockedNotice: TTS_AUTOPLAY_BLOCKED_NOTICE,
      isModelReady: true,
      ttsError: null,
      onSpeak: () => {},
      onStop: () => {},
      onDismissTtsError: () => {},
    }),
  );

  assert.match(blockedHtml, /Browser blocked automatic audio playback/);
  assert.match(blockedHtml, /Play message 01/);
});

test("TTS.10 Monotonic multi-file model progress aggregation and browser fallback voice ranking", () => {
  const tracker = createProgressTracker();
  const p1 = updateProgressTracker(
    tracker,
    { status: "progress", file: "config.json", loaded: 500, total: 500 },
    "wasm",
  );
  assert.equal(p1.progress, null);

  const p2 = updateProgressTracker(
    tracker,
    {
      status: "progress",
      file: "onnx/model_quantized.onnx",
      loaded: 25_000,
      total: 100_000,
    },
    "wasm",
  );
  assert.equal(p2.progress, 25);

  const p3 = updateProgressTracker(
    tracker,
    {
      status: "progress",
      file: "onnx/model_quantized.onnx",
      loaded: 100_000,
      total: 100_000,
    },
    "wasm",
  );
  assert.equal(p3.progress, 100);

  assert.equal(selectPreferredEnglishVoice([]), null);
  const usOverGb = selectPreferredEnglishVoice([
    {
      name: "Google UK English Female",
      lang: "en-GB",
      localService: false,
      default: true,
    } as SpeechSynthesisVoice,
    {
      name: "Samantha",
      lang: "en-US",
      localService: true,
      default: false,
    } as SpeechSynthesisVoice,
  ]);
  assert.equal(usOverGb?.lang, "en-US");
  assert.equal(usOverGb?.name, "Samantha");
});
