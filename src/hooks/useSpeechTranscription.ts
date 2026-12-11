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
} from "../types/transcription";

const TARGET_SAMPLE_RATE = 16000;
const CHUNK_MS = 100;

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

function mapMicrophoneError(err: unknown): TranscriptionError {
  const domErr = err as { name?: string; message?: string } | undefined;
  const name = domErr?.name ?? "UnknownError";
  const message = domErr?.message ?? String(err);

  console.error("getUserMedia failed:", { name, message, err });

  if (
    name === "NotAllowedError" ||
    name === "PermissionDeniedError" ||
    name === "SecurityError"
  ) {
    return {
      category: "permission",
      title: `Microphone Permission Denied (${name})`,
      message: `Browser or iframe policy blocked microphone access: "${message}". Check browser address bar permissions or iframe sandbox policies.`,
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

export function useSpeechTranscription() {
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

    setPartialTranscript("");
    updateStatus("idle");
  }, [releaseAudioCapture, updateStatus]);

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
    setError(null);
    setPartialTranscript("");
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
    try {
      const response = await fetch("/api/streaming-token", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        cache: "no-store",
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

      const tokenErr = err as { isAuthFailure?: boolean; message?: string };
      setError({
        category: tokenErr.isAuthFailure ? "auth" : "connection",
        title: tokenErr.isAuthFailure
          ? "API authentication failed"
          : "Unable to reach transcription server",
        message:
          tokenErr.message ||
          "Check your network connection and server configuration, then try again.",
      });
      updateStatus("error");
      return;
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
        setPartialTranscript(text);
        return;
      }

      setPartialTranscript("");
      if (!text) return;

      const utteranceId = `${mySessionId}:${turn.turn_order}`;
      setUtterances((prev) => {
        const existingIdx = prev.findIndex((item) => item.id === utteranceId);
        if (existingIdx !== -1) {
          const updated = [...prev];
          updated[existingIdx] = {
            ...updated[existingIdx],
            text,
          };
          return updated;
        }
        return [
          ...prev,
          {
            id: utteranceId,
            turnOrder: turn.turn_order,
            text,
            timestamp: formatClockTime(new Date()),
          },
        ];
      });
    });

    transcriber.on("error", async (streamErr: Error) => {
      if (transcriberRef.current !== transcriber) return;
      const code = (streamErr as Error & { code?: number }).code;
      intentionalCloseRef.current = true;
      await releaseAudioCapture();
      try {
        await transcriber.close(false);
      } catch {
        // Ignore close errors
      }
      if (transcriberRef.current === transcriber) {
        transcriberRef.current = null;
      }
      setPartialTranscript("");
      setError(mapStreamingError(streamErr.message, code));
      updateStatus("error");
    });

    transcriber.on("close", async (code: number, reason: string) => {
      if (transcriberRef.current !== transcriber) return;
      transcriberRef.current = null;

      if (intentionalCloseRef.current) {
        return;
      }

      await releaseAudioCapture();
      setPartialTranscript("");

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
        setMicLevel(event.data.level);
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
    setPartialTranscript("");
    setUtterances([]);
  }, []);

  const dismissError = useCallback(() => {
    setError(null);
    if (statusRef.current === "error") {
      updateStatus("idle");
    }
  }, [updateStatus]);

  useEffect(() => {
    return () => {
      intentionalCloseRef.current = true;
      sessionIdRef.current += 1;
      void releaseAudioCapture();
      const transcriber = transcriberRef.current;
      transcriberRef.current = null;
      if (transcriber) {
        void transcriber.close(false).catch(() => {});
      }
    };
  }, [releaseAudioCapture]);

  return {
    status,
    isMicActive,
    micLevel,
    partialTranscript,
    utterances,
    error,
    startListening,
    stopListening,
    clearTranscript,
    dismissError,
  };
}
