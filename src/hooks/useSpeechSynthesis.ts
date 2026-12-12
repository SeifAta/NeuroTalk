import { useCallback, useEffect, useRef, useState } from "react";
import type { ConversationTurn } from "../types/suggestions";
import {
  KOKORO_CONFIRMED_ENGLISH_VOICES,
  KOKORO_DEFAULT_VOICE,
  type KokoroDevice,
  type KokoroVoiceId,
  type KokoroWorkerRequest,
  type KokoroWorkerResponse,
  type ModelLoadProgress,
  type TtsEngine,
  type TtsPhase,
} from "../tts/kokoroConfig";

export {
  KOKORO_CONFIRMED_ENGLISH_VOICES,
  KOKORO_DEFAULT_VOICE,
  KOKORO_MODEL_ID,
  type KokoroDevice,
  type KokoroVoiceId,
  type ModelLoadProgress,
  type TtsEngine,
  type TtsPhase,
} from "../tts/kokoroConfig";

export const TTS_DEFAULT_LANG = "en-US";
export const TTS_UNSUPPORTED_MESSAGE =
  "Text-to-speech playback is not supported in this browser. You can still review or copy your confirmed messages.";
export const KOKORO_FALLBACK_NOTICE =
  "Local Kokoro voice could not load; using browser speech synthesis instead.";
export const TTS_AUTOPLAY_BLOCKED_NOTICE =
  "Browser blocked automatic audio playback. Click Play to hear your confirmed message.";

const MAX_CACHED_UTT_AUDIO = 24;
const AUDIO_RESUME_TIMEOUT_MS = 180;

export interface SpeechSynthesisLike {
  speaking?: boolean;
  pending?: boolean;
  paused?: boolean;
  speak: (utterance: SpeechSynthesisUtterance) => void;
  cancel: () => void;
  resume?: () => void;
  getVoices?: () => SpeechSynthesisVoice[];
  addEventListener?: (
    type: string,
    listener: EventListenerOrEventListenerObject,
  ) => void;
  removeEventListener?: (
    type: string,
    listener: EventListenerOrEventListenerObject,
  ) => void;
}

export interface SpeechSynthesisUtteranceLike {
  text: string;
  lang: string;
  voice: SpeechSynthesisVoice | null;
  rate: number;
  pitch: number;
  volume: number;
  onstart: ((ev: unknown) => void) | null;
  onend: ((ev: unknown) => void) | null;
  onerror: ((ev: { error?: string }) => void) | null;
}

export interface KokoroWorkerLike {
  onmessage: ((event: MessageEvent<KokoroWorkerResponse>) => void) | null;
  onerror: ((event: { message?: string } | Event) => void) | null;
  postMessage: (message: KokoroWorkerRequest) => void;
  terminate: () => void;
}

export interface PcmAudioPlayer {
  prepare?: () => void;
  play: (
    pcm: Float32Array,
    sampleRate: number,
    callbacks: {
      onEnded: () => void;
      onError: (message: string) => void;
      onAutoplayBlocked?: () => void;
    },
  ) => void;
  stop: () => void;
  dispose?: () => void;
}

export interface SpeechSynthesisEnvironment {
  speechSynthesis?: SpeechSynthesisLike | null;
  createUtterance?: (text: string) => SpeechSynthesisUtteranceLike;
  createWorker?: (() => KokoroWorkerLike) | null;
  createPcmPlayer?: (() => PcmAudioPlayer) | null;
  hasWorkerSupport?: boolean;
  hasAudioPlaybackSupport?: boolean;
}

export interface SpeechSynthesisState {
  isSupported: boolean;
  engine: TtsEngine;
  activeDevice: KokoroDevice | null;
  phase: TtsPhase;
  activeMessageId: string | null;
  generatingMessageId: string | null;
  speakingMessageId: string | null;
  spokenMessageIds: string[];
  blockedAutoplayMessageId: string | null;
  selectedVoice: KokoroVoiceId;
  isPreloading: boolean;
  isModelReady: boolean;
  modelProgress: ModelLoadProgress | null;
  fallbackNotice: string | null;
  autoplayBlockedNotice: string | null;
  error: string | null;
}

export interface SpeakOptions {
  isAutoPlayback?: boolean;
}

export function isSpeechSynthesisSupported(
  env?: SpeechSynthesisEnvironment,
): boolean {
  const synth =
    env && "speechSynthesis" in env
      ? env.speechSynthesis
      : typeof window !== "undefined"
        ? window.speechSynthesis
        : undefined;
  const hasUtteranceCtor =
    typeof env?.createUtterance === "function" ||
    typeof SpeechSynthesisUtterance !== "undefined";

  return Boolean(
    synth &&
      typeof synth.speak === "function" &&
      typeof synth.cancel === "function" &&
      hasUtteranceCtor,
  );
}

function getAudioContextConstructor(): typeof AudioContext | null {
  if (typeof window === "undefined") return null;
  const win = window as unknown as {
    AudioContext?: typeof AudioContext;
    webkitAudioContext?: typeof AudioContext;
  };
  return win.AudioContext ?? win.webkitAudioContext ?? null;
}

export function isKokoroSupported(env?: SpeechSynthesisEnvironment): boolean {
  const workerSupported =
    typeof env?.hasWorkerSupport === "boolean"
      ? env.hasWorkerSupport
      : env && "createWorker" in env
        ? typeof env.createWorker === "function"
        : typeof Worker !== "undefined";

  const audioSupported =
    typeof env?.hasAudioPlaybackSupport === "boolean"
      ? env.hasAudioPlaybackSupport
      : env && "createPcmPlayer" in env
        ? typeof env.createPcmPlayer === "function"
        : getAudioContextConstructor() !== null;

  return workerSupported && audioSupported;
}

const NATURAL_VOICE_NAME_RE =
  /\b(?:natural|neural|enhanced|premium|google us english|samantha|ava|allison|aria|jenny|guy|alex|siri)\b/i;
const NOVELTY_OR_ROBOTIC_VOICE_RE =
  /\b(?:espeak|eloquence|albert|bad news|bells|boing|bubbles|cellos|deranged|good news|hysterical|jester|organ|trinoids|whisper|zarvox)\b/i;

function scoreEnglishVoice(voice: SpeechSynthesisVoice): number {
  const normalizedLang = (voice.lang || "").replace(/_/g, "-").toLowerCase();
  const isEnUs = normalizedLang === "en-us";
  const isEnglish = normalizedLang === "en" || normalizedLang.startsWith("en-");
  if (!isEnglish) return -Infinity;

  let score = isEnUs ? 100 : 20;
  const name = voice.name || "";

  if (NATURAL_VOICE_NAME_RE.test(name)) {
    score += 40;
  }
  if (NOVELTY_OR_ROBOTIC_VOICE_RE.test(name)) {
    score -= 35;
  }
  if (voice.localService) {
    score += 5;
  }
  if (voice.default) {
    score += 3;
  }
  return score;
}

export function selectPreferredEnglishVoice(
  voices: readonly SpeechSynthesisVoice[],
): SpeechSynthesisVoice | null {
  let bestVoice: SpeechSynthesisVoice | null = null;
  let bestScore = -Infinity;

  for (const voice of voices) {
    const score = scoreEnglishVoice(voice);
    if (score > bestScore) {
      bestScore = score;
      bestVoice = voice;
    }
  }

  return bestVoice;
}

export function isConfirmedSpeakableTurn(
  turn:
    | Pick<ConversationTurn, "turnKey" | "role" | "text" | "isFinal">
    | null
    | undefined,
): turn is ConversationTurn {
  if (!turn) return false;
  return (
    turn.role === "user" &&
    turn.isFinal === true &&
    turn.turnKey.startsWith("user:") &&
    turn.text.trim().length > 0
  );
}

async function ensureAudioContextRunning(
  ctx: AudioContext,
): Promise<boolean> {
  if (ctx.state === "running") {
    return true;
  }
  if (ctx.state === "closed") {
    return false;
  }

  let timeoutId: ReturnType<typeof setTimeout> | undefined;
  try {
    await Promise.race([
      ctx.resume(),
      new Promise<void>((resolve) => {
        timeoutId = setTimeout(resolve, AUDIO_RESUME_TIMEOUT_MS);
      }),
    ]);
    return (ctx.state as AudioContextState) === "running";
  } catch {
    return false;
  } finally {
    if (timeoutId !== undefined) {
      clearTimeout(timeoutId);
    }
  }
}

function createWebAudioPcmPlayer(): PcmAudioPlayer {
  let audioCtx: AudioContext | null = null;
  let activeSource: AudioBufferSourceNode | null = null;
  let playbackToken = 0;

  const ensureContext = (): AudioContext | null => {
    const Ctor = getAudioContextConstructor();
    if (!Ctor) return null;
    if (!audioCtx || audioCtx.state === "closed") {
      audioCtx = new Ctor();
    }
    return audioCtx;
  };

  const stop = () => {
    playbackToken += 1;
    if (activeSource) {
      const source = activeSource;
      activeSource = null;
      source.onended = null;
      try {
        source.stop();
      } catch {
        // Ignore if already stopped
      }
      try {
        source.disconnect();
      } catch {
        // Ignore disconnect errors
      }
    }
  };

  const prepare = () => {
    const ctx = ensureContext();
    if (ctx && ctx.state === "suspended") {
      void ctx.resume().catch(() => {
        // Handled cleanly at playback time via onAutoplayBlocked if still suspended
      });
    }
  };

  const play = (
    pcm: Float32Array,
    sampleRate: number,
    callbacks: {
      onEnded: () => void;
      onError: (message: string) => void;
      onAutoplayBlocked?: () => void;
    },
  ) => {
    stop();
    const myToken = playbackToken;
    const ctx = ensureContext();
    if (!ctx) {
      callbacks.onError("Audio playback is unavailable in this browser.");
      return;
    }

    const startPlayback = async () => {
      try {
        const running = await ensureAudioContextRunning(ctx);
        if (myToken !== playbackToken) return;

        if (!running) {
          if (callbacks.onAutoplayBlocked) {
            callbacks.onAutoplayBlocked();
          } else {
            callbacks.onError(TTS_AUTOPLAY_BLOCKED_NOTICE);
          }
          return;
        }

        const safeRate =
          Number.isFinite(sampleRate) && sampleRate > 0 ? sampleRate : 24000;
        const audioBuffer = ctx.createBuffer(1, pcm.length, safeRate);
        const channelPcm =
          pcm.buffer instanceof ArrayBuffer
            ? (pcm as Float32Array<ArrayBuffer>)
            : new Float32Array(pcm);
        audioBuffer.copyToChannel(channelPcm, 0);

        const source = ctx.createBufferSource();
        source.buffer = audioBuffer;
        source.connect(ctx.destination);
        activeSource = source;

        source.onended = () => {
          if (activeSource === source) {
            activeSource = null;
          }
          try {
            source.disconnect();
          } catch {
            // Ignore
          }
          if (myToken === playbackToken) {
            callbacks.onEnded();
          }
        };

        source.start(0);
      } catch (err) {
        if (myToken === playbackToken) {
          const isAutoplayError =
            err instanceof DOMException && err.name === "NotAllowedError";
          if (isAutoplayError && callbacks.onAutoplayBlocked) {
            callbacks.onAutoplayBlocked();
          } else {
            callbacks.onError(
              err instanceof Error
                ? err.message
                : "Audio playback failed for this message.",
            );
          }
        }
      }
    };

    void startPlayback();
  };

  const dispose = () => {
    stop();
    if (audioCtx) {
      const ctx = audioCtx;
      audioCtx = null;
      void ctx.close().catch(() => {
        // Ignore close errors
      });
    }
  };

  return {
    prepare,
    play,
    stop,
    dispose,
  };
}

function createDefaultKokoroWorker(): KokoroWorkerLike {
  return new Worker(
    new URL("../workers/kokoroTtsWorker.ts", import.meta.url),
    { type: "module" },
  ) as unknown as KokoroWorkerLike;
}

export function createSpeechSynthesisController(options?: {
  env?: SpeechSynthesisEnvironment;
  initialVoice?: KokoroVoiceId;
  onStateChange?: (state: SpeechSynthesisState) => void;
}) {
  const getSynth = (): SpeechSynthesisLike | null => {
    if (options?.env && "speechSynthesis" in options.env) {
      return options.env.speechSynthesis ?? null;
    }
    if (typeof window !== "undefined" && "speechSynthesis" in window) {
      return window.speechSynthesis ?? null;
    }
    return null;
  };

  const makeUtterance = (text: string): SpeechSynthesisUtteranceLike => {
    if (options?.env?.createUtterance) {
      return options.env.createUtterance(text);
    }
    return new SpeechSynthesisUtterance(
      text,
    ) as unknown as SpeechSynthesisUtteranceLike;
  };

  const createWorker = (): KokoroWorkerLike | null => {
    if (options?.env && "createWorker" in options.env) {
      return options.env.createWorker ? options.env.createWorker() : null;
    }
    return createDefaultKokoroWorker();
  };

  const createPcmPlayer = (): PcmAudioPlayer | null => {
    if (options?.env && "createPcmPlayer" in options.env) {
      return options.env.createPcmPlayer ? options.env.createPcmPlayer() : null;
    }
    return createWebAudioPcmPlayer();
  };

  const kokoroInitiallySupported = isKokoroSupported(options?.env);
  const browserFallbackSupported = isSpeechSynthesisSupported(options?.env);

  let engine: TtsEngine = kokoroInitiallySupported
    ? "kokoro"
    : browserFallbackSupported
      ? "browser_fallback"
      : "unsupported";
  let activeDevice: KokoroDevice | null = null;
  let phase: TtsPhase = "idle";
  let activeMessageId: string | null = null;
  let blockedAutoplayMessageId: string | null = null;
  let selectedVoice: KokoroVoiceId =
    options?.initialVoice ?? KOKORO_DEFAULT_VOICE;
  let preloadRequested = false;
  let isPreloading = false;
  let isModelReady = false;
  let modelProgress: ModelLoadProgress | null = null;
  let fallbackNotice: string | null =
    !kokoroInitiallySupported && browserFallbackSupported
      ? KOKORO_FALLBACK_NOTICE
      : null;
  let autoplayBlockedNotice: string | null = null;
  let error: string | null = null;

  let activeToken = 0;
  let activeWorkerRequestId: number | null = null;
  const spokenSet = new Set<string>();
  const autoSpokenKeys = new Set<string>();
  const audioCache = new Map<
    string,
    { pcm: Float32Array; sampleRate: number; device: KokoroDevice }
  >();
  const pendingRequests = new Map<
    number,
    { turn: ConversationTurn; voice: KokoroVoiceId; cacheKey: string }
  >();

  let worker: KokoroWorkerLike | null = null;
  let pcmPlayer: PcmAudioPlayer | null = null;
  let cachedBrowserVoices: SpeechSynthesisVoice[] = [];
  let disposed = false;

  const refreshBrowserVoices = () => {
    const synth = getSynth();
    if (!synth || typeof synth.getVoices !== "function") {
      cachedBrowserVoices = [];
      return;
    }
    try {
      const voices = synth.getVoices();
      cachedBrowserVoices = Array.isArray(voices) ? voices : [];
    } catch {
      cachedBrowserVoices = [];
    }
  };

  refreshBrowserVoices();

  const synthForEvents = getSynth();
  const handleVoicesChanged: EventListener = () => {
    refreshBrowserVoices();
  };
  if (browserFallbackSupported && synthForEvents?.addEventListener) {
    try {
      synthForEvents.addEventListener("voiceschanged", handleVoicesChanged);
    } catch {
      // Ignore listener errors in restricted environments
    }
  }

  const getState = (): SpeechSynthesisState => ({
    isSupported: engine !== "unsupported",
    engine,
    activeDevice,
    phase,
    activeMessageId,
    generatingMessageId:
      phase === "loading_model" || phase === "generating"
        ? activeMessageId
        : null,
    speakingMessageId: phase === "speaking" ? activeMessageId : null,
    spokenMessageIds: Array.from(spokenSet),
    blockedAutoplayMessageId,
    selectedVoice,
    isPreloading,
    isModelReady,
    modelProgress,
    fallbackNotice,
    autoplayBlockedNotice,
    error,
  });

  const emit = () => {
    if (disposed) return;
    options?.onStateChange?.(getState());
  };

  const cacheGeneratedAudio = (
    cacheKey: string,
    entry: { pcm: Float32Array; sampleRate: number; device: KokoroDevice },
  ) => {
    if (audioCache.has(cacheKey)) {
      audioCache.delete(cacheKey);
    }
    audioCache.set(cacheKey, entry);
    if (audioCache.size > MAX_CACHED_UTT_AUDIO) {
      const oldestKey = audioCache.keys().next().value;
      if (oldestKey !== undefined) {
        audioCache.delete(oldestKey);
      }
    }
  };

  const terminateWorker = () => {
    if (!worker) return;
    const current = worker;
    worker = null;
    current.onmessage = null;
    current.onerror = null;
    try {
      current.terminate();
    } catch {
      // Ignore terminate errors
    }
  };

  const playCachedOrGeneratedPcm = (
    turnKey: string,
    pcm: Float32Array,
    sampleRate: number,
    device: KokoroDevice,
    myToken: number,
  ) => {
    if (disposed || myToken !== activeToken) return;
    if (!pcmPlayer) {
      pcmPlayer = createPcmPlayer();
    }
    if (!pcmPlayer) {
      fallbackToBrowserSpeech(
        pendingRequests.get(myToken)?.turn ?? null,
        myToken,
      );
      return;
    }

    phase = "speaking";
    activeMessageId = turnKey;
    activeDevice = device;
    modelProgress = null;
    blockedAutoplayMessageId = null;
    autoplayBlockedNotice = null;
    error = null;
    emit();

    pcmPlayer.play(pcm, sampleRate, {
      onEnded: () => {
        if (disposed || myToken !== activeToken) return;
        spokenSet.add(turnKey);
        phase = "idle";
        activeMessageId = null;
        emit();
      },
      onAutoplayBlocked: () => {
        if (disposed || myToken !== activeToken) return;
        // Audio remains cached in audioCache so clicking Play replays instantaneously.
        phase = "idle";
        activeMessageId = null;
        blockedAutoplayMessageId = turnKey;
        autoplayBlockedNotice = TTS_AUTOPLAY_BLOCKED_NOTICE;
        emit();
      },
      onError: (msg) => {
        if (disposed || myToken !== activeToken) return;
        phase = "idle";
        activeMessageId = null;
        error =
          msg || "Speech playback failed for this message. Please try again.";
        emit();
      },
    });
  };

  const speakViaBrowserFallback = (
    turn: ConversationTurn,
    myToken: number,
  ): boolean => {
    if (disposed || myToken !== activeToken) return false;

    const synth = getSynth();
    if (!browserFallbackSupported || !synth) {
      engine = "unsupported";
      phase = "idle";
      activeMessageId = null;
      modelProgress = null;
      error = TTS_UNSUPPORTED_MESSAGE;
      emit();
      return false;
    }

    const spokenText = turn.text.trim();
    phase = "speaking";
    activeMessageId = turn.turnKey;
    blockedAutoplayMessageId = null;
    autoplayBlockedNotice = null;
    modelProgress = null;
    error = null;
    emit();

    try {
      synth.cancel();
      if (synth.paused && typeof synth.resume === "function") {
        synth.resume();
      }

      refreshBrowserVoices();
      const preferredVoice = selectPreferredEnglishVoice(cachedBrowserVoices);
      const utterance = makeUtterance(spokenText);
      utterance.lang = preferredVoice?.lang || TTS_DEFAULT_LANG;
      if (preferredVoice) {
        utterance.voice = preferredVoice;
      }
      utterance.rate = 1;
      utterance.pitch = 1;
      utterance.volume = 1;

      utterance.onend = () => {
        if (disposed || myToken !== activeToken) return;
        spokenSet.add(turn.turnKey);
        phase = "idle";
        activeMessageId = null;
        emit();
      };

      utterance.onerror = (ev) => {
        if (disposed || myToken !== activeToken) return;
        const errCode = ev?.error;
        const isCancellation =
          errCode === "canceled" || errCode === "interrupted";
        if (errCode === "not-allowed") {
          blockedAutoplayMessageId = turn.turnKey;
          autoplayBlockedNotice = TTS_AUTOPLAY_BLOCKED_NOTICE;
        } else if (!isCancellation) {
          error = "Speech playback failed for this message. Please try again.";
        }
        phase = "idle";
        activeMessageId = null;
        emit();
      };

      synth.speak(utterance as unknown as SpeechSynthesisUtterance);
      return true;
    } catch {
      if (myToken === activeToken) {
        phase = "idle";
        activeMessageId = null;
        error = "Speech playback is unavailable right now.";
        emit();
      }
      return false;
    }
  };

  const fallbackToBrowserSpeech = (
    turn: ConversationTurn | null,
    myToken: number,
  ): boolean => {
    terminateWorker();
    isModelReady = false;
    isPreloading = false;
    activeDevice = null;
    modelProgress = null;

    if (browserFallbackSupported) {
      engine = "browser_fallback";
      fallbackNotice = KOKORO_FALLBACK_NOTICE;
      error = null;
      if (turn && !disposed && myToken === activeToken) {
        return speakViaBrowserFallback(turn, myToken);
      }
      phase = "idle";
      activeMessageId = null;
      emit();
      return false;
    }

    engine = "unsupported";
    phase = "idle";
    activeMessageId = null;
    error = TTS_UNSUPPORTED_MESSAGE;
    emit();
    return false;
  };

  const ensureWorker = (): KokoroWorkerLike | null => {
    if (worker) return worker;
    try {
      const created = createWorker();
      if (!created) return null;

      created.onmessage = (event: MessageEvent<KokoroWorkerResponse>) => {
        if (disposed) return;
        const msg = event.data;
        if (!msg) return;

        if (msg.type === "ready") {
          isModelReady = true;
          isPreloading = false;
          activeDevice = msg.device;
          modelProgress = null;
          emit();
          return;
        }

        if (msg.type === "progress") {
          const isBackgroundPreload =
            msg.requestId === null && isPreloading && !isModelReady;
          const isActiveLoading =
            msg.requestId !== null &&
            msg.requestId === activeToken &&
            phase !== "idle";

          if (!isBackgroundPreload && !isActiveLoading) return;
          activeDevice = msg.device;
          modelProgress = {
            status: msg.status,
            file: msg.file,
            progress: msg.progress,
            loaded: msg.loaded,
            total: msg.total,
            device: msg.device,
          };
          emit();
          return;
        }

        if (msg.type === "stage") {
          if (msg.requestId === null) {
            activeDevice = msg.device;
            if (msg.stage === "loading_model" && !isModelReady) {
              isPreloading = true;
            }
            emit();
            return;
          }

          if (msg.requestId !== activeToken) return;
          activeDevice = msg.device;
          phase = msg.stage;
          if (msg.stage === "generating") {
            isModelReady = true;
            isPreloading = false;
            modelProgress = null;
          }
          emit();
          return;
        }

        if (msg.type === "preload_error") {
          isPreloading = false;
          modelProgress = null;
          if (activeWorkerRequestId === null && phase === "idle") {
            fallbackToBrowserSpeech(null, activeToken);
          }
          return;
        }

        if (msg.type === "audio") {
          const pending = pendingRequests.get(msg.requestId);
          pendingRequests.delete(msg.requestId);
          const pcm = new Float32Array(msg.pcmBuffer);
          isModelReady = true;
          isPreloading = false;
          activeDevice = msg.device;

          if (pending) {
            cacheGeneratedAudio(pending.cacheKey, {
              pcm,
              sampleRate: msg.sampleRate,
              device: msg.device,
            });
          }

          if (msg.requestId !== activeToken || !pending) {
            return;
          }

          activeWorkerRequestId = null;
          playCachedOrGeneratedPcm(
            pending.turn.turnKey,
            pcm,
            msg.sampleRate,
            msg.device,
            msg.requestId,
          );
          return;
        }

        if (msg.type === "error") {
          const pending = pendingRequests.get(msg.requestId);
          pendingRequests.delete(msg.requestId);
          if (msg.requestId !== activeToken) return;
          activeWorkerRequestId = null;

          if (msg.initFailed || browserFallbackSupported) {
            fallbackToBrowserSpeech(pending?.turn ?? null, msg.requestId);
          } else {
            phase = "idle";
            activeMessageId = null;
            modelProgress = null;
            error = msg.message || "Speech generation failed. Please try again.";
            emit();
          }
        }
      };

      created.onerror = () => {
        if (disposed) return;
        const currentToken = activeToken;
        const pending = pendingRequests.get(currentToken);
        pendingRequests.clear();
        activeWorkerRequestId = null;
        fallbackToBrowserSpeech(pending?.turn ?? null, currentToken);
      };

      worker = created;
      return worker;
    } catch {
      return null;
    }
  };

  const preload = () => {
    if (
      disposed ||
      engine !== "kokoro" ||
      isModelReady ||
      preloadRequested
    ) {
      return;
    }
    preloadRequested = true;

    const activeWorker = ensureWorker();
    if (!activeWorker) {
      fallbackToBrowserSpeech(null, activeToken);
      return;
    }

    isPreloading = true;
    emit();

    try {
      activeWorker.postMessage({ type: "preload" });
    } catch {
      isPreloading = false;
      fallbackToBrowserSpeech(null, activeToken);
    }
  };

  const stop = () => {
    const hadActive =
      phase !== "idle" ||
      activeMessageId !== null ||
      blockedAutoplayMessageId !== null;
    activeToken += 1;

    if (activeWorkerRequestId !== null && worker) {
      try {
        worker.postMessage({
          type: "cancel",
          requestId: activeWorkerRequestId,
        });
      } catch {
        // Ignore worker cancel errors
      }
      activeWorkerRequestId = null;
    }

    pendingRequests.clear();

    if (pcmPlayer) {
      pcmPlayer.stop();
    }

    const synth = getSynth();
    if (browserFallbackSupported && synth) {
      try {
        synth.cancel();
      } catch {
        // Ignore browser cancel errors
      }
    }

    phase = "idle";
    activeMessageId = null;
    blockedAutoplayMessageId = null;
    autoplayBlockedNotice = null;
    if (!isPreloading) {
      modelProgress = null;
    }

    if (hadActive) {
      emit();
    }
  };

  const speak = (turn: ConversationTurn, speakOptions?: SpeakOptions): boolean => {
    if (disposed) return false;
    if (!isConfirmedSpeakableTurn(turn)) {
      return false;
    }

    if (speakOptions?.isAutoPlayback) {
      if (autoSpokenKeys.has(turn.turnKey)) {
        return false;
      }
      autoSpokenKeys.add(turn.turnKey);
    }

    if (engine === "unsupported") {
      phase = "idle";
      activeMessageId = null;
      error = TTS_UNSUPPORTED_MESSAGE;
      emit();
      return false;
    }

    // Cancel any previous in-flight generation or active playback cleanly.
    if (activeWorkerRequestId !== null && worker) {
      try {
        worker.postMessage({
          type: "cancel",
          requestId: activeWorkerRequestId,
        });
      } catch {
        // Ignore
      }
      activeWorkerRequestId = null;
    }
    pendingRequests.clear();
    pcmPlayer?.stop();
    if (browserFallbackSupported) {
      try {
        getSynth()?.cancel();
      } catch {
        // Ignore
      }
    }

    const myToken = ++activeToken;
    const spokenText = turn.text.trim();
    blockedAutoplayMessageId = null;
    autoplayBlockedNotice = null;
    error = null;

    if (engine === "browser_fallback") {
      return speakViaBrowserFallback(turn, myToken);
    }

    // Synchronously create and resume AudioContext while user activation is active.
    if (!pcmPlayer) {
      pcmPlayer = createPcmPlayer();
    }
    if (!pcmPlayer) {
      return fallbackToBrowserSpeech(turn, myToken);
    }
    pcmPlayer.prepare?.();

    const cacheKey = `${turn.turnKey}::${selectedVoice}::${spokenText}`;
    const cached = audioCache.get(cacheKey);
    if (cached) {
      playCachedOrGeneratedPcm(
        turn.turnKey,
        cached.pcm,
        cached.sampleRate,
        cached.device,
        myToken,
      );
      return true;
    }

    const activeWorker = ensureWorker();
    if (!activeWorker) {
      return fallbackToBrowserSpeech(turn, myToken);
    }
    preloadRequested = true;

    phase = isModelReady ? "generating" : "loading_model";
    activeMessageId = turn.turnKey;
    activeWorkerRequestId = myToken;
    pendingRequests.set(myToken, {
      turn,
      voice: selectedVoice,
      cacheKey,
    });
    emit();

    try {
      activeWorker.postMessage({
        type: "generate",
        requestId: myToken,
        text: spokenText,
        voice: selectedVoice,
      });
      return true;
    } catch {
      pendingRequests.delete(myToken);
      activeWorkerRequestId = null;
      return fallbackToBrowserSpeech(turn, myToken);
    }
  };

  const setVoice = (voice: KokoroVoiceId) => {
    const valid = KOKORO_CONFIRMED_ENGLISH_VOICES.some((v) => v.id === voice);
    if (!valid || selectedVoice === voice) return;
    selectedVoice = voice;
    emit();
  };

  const clearCachedAudio = () => {
    audioCache.clear();
    autoSpokenKeys.clear();
    blockedAutoplayMessageId = null;
    autoplayBlockedNotice = null;
    if (spokenSet.size > 0) {
      spokenSet.clear();
      emit();
    }
  };

  const dismissError = () => {
    if (error === null) return;
    error = null;
    emit();
  };

  const dismissFallbackNotice = () => {
    if (fallbackNotice === null) return;
    fallbackNotice = null;
    emit();
  };

  const dismissAutoplayBlockedNotice = () => {
    if (autoplayBlockedNotice === null) return;
    autoplayBlockedNotice = null;
    emit();
  };

  const dispose = () => {
    if (disposed) return;
    activeToken += 1;
    phase = "idle";
    activeMessageId = null;
    activeWorkerRequestId = null;
    blockedAutoplayMessageId = null;
    autoplayBlockedNotice = null;
    isPreloading = false;
    modelProgress = null;
    pendingRequests.clear();
    audioCache.clear();
    autoSpokenKeys.clear();

    terminateWorker();
    if (pcmPlayer) {
      pcmPlayer.dispose?.();
      pcmPlayer = null;
    }

    const synth = getSynth();
    if (browserFallbackSupported && synth) {
      try {
        synth.cancel();
      } catch {
        // Ignore teardown errors
      }
    }
    if (browserFallbackSupported && synthForEvents?.removeEventListener) {
      try {
        synthForEvents.removeEventListener(
          "voiceschanged",
          handleVoicesChanged,
        );
      } catch {
        // Ignore teardown errors
      }
    }
    disposed = true;
  };

  return {
    preload,
    speak,
    stop,
    setVoice,
    clearCachedAudio,
    dismissError,
    dismissFallbackNotice,
    dismissAutoplayBlockedNotice,
    dispose,
    getState,
  };
}

function getInitialTtsState(): SpeechSynthesisState {
  const kokoroOk = isKokoroSupported();
  const browserOk = isSpeechSynthesisSupported();
  return {
    isSupported: kokoroOk || browserOk,
    engine: kokoroOk
      ? "kokoro"
      : browserOk
        ? "browser_fallback"
        : "unsupported",
    activeDevice: null,
    phase: "idle",
    activeMessageId: null,
    generatingMessageId: null,
    speakingMessageId: null,
    spokenMessageIds: [],
    blockedAutoplayMessageId: null,
    selectedVoice: KOKORO_DEFAULT_VOICE,
    isPreloading: false,
    isModelReady: false,
    modelProgress: null,
    fallbackNotice:
      !kokoroOk && browserOk ? KOKORO_FALLBACK_NOTICE : null,
    autoplayBlockedNotice: null,
    error: null,
  };
}

export function useSpeechSynthesis() {
  const controllerRef = useRef<ReturnType<
    typeof createSpeechSynthesisController
  > | null>(null);

  const [state, setState] = useState<SpeechSynthesisState>(getInitialTtsState);

  if (!controllerRef.current) {
    controllerRef.current = createSpeechSynthesisController({
      onStateChange: (nextState) => {
        setState(nextState);
      },
    });
  }

  useEffect(() => {
    if (!controllerRef.current) {
      controllerRef.current = createSpeechSynthesisController({
        onStateChange: (nextState) => {
          setState(nextState);
        },
      });
    }
    const controller = controllerRef.current;
    controller.preload();

    return () => {
      controller.dispose();
      controllerRef.current = null;
    };
  }, []);

  const speakMessage = useCallback(
    (turn: ConversationTurn, speakOptions?: SpeakOptions) => {
      return controllerRef.current?.speak(turn, speakOptions) ?? false;
    },
    [],
  );

  const stopSpeaking = useCallback(() => {
    controllerRef.current?.stop();
  }, []);

  const setSelectedVoice = useCallback((voice: KokoroVoiceId) => {
    controllerRef.current?.setVoice(voice);
  }, []);

  const clearAudioCache = useCallback(() => {
    controllerRef.current?.clearCachedAudio();
  }, []);

  const dismissTtsError = useCallback(() => {
    controllerRef.current?.dismissError();
  }, []);

  const dismissFallbackNotice = useCallback(() => {
    controllerRef.current?.dismissFallbackNotice();
  }, []);

  const dismissAutoplayBlockedNotice = useCallback(() => {
    controllerRef.current?.dismissAutoplayBlockedNotice();
  }, []);

  return {
    isSupported: state.isSupported,
    engine: state.engine,
    activeDevice: state.activeDevice,
    phase: state.phase,
    activeMessageId: state.activeMessageId,
    generatingMessageId: state.generatingMessageId,
    speakingMessageId: state.speakingMessageId,
    spokenMessageIds: state.spokenMessageIds,
    blockedAutoplayMessageId: state.blockedAutoplayMessageId,
    selectedVoice: state.selectedVoice,
    isPreloading: state.isPreloading,
    isModelReady: state.isModelReady,
    modelProgress: state.modelProgress,
    fallbackNotice: state.fallbackNotice,
    autoplayBlockedNotice: state.autoplayBlockedNotice,
    ttsError: state.error,
    speakMessage,
    stopSpeaking,
    setSelectedVoice,
    clearAudioCache,
    dismissTtsError,
    dismissFallbackNotice,
    dismissAutoplayBlockedNotice,
  };
}
