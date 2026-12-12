import { useCallback, useEffect, useRef, useState } from "react";
import type { SuggestionMode, SuggestionStatus } from "../types/suggestions";
import type { FinalizedUtterance, ListeningStatus } from "../types/transcription";

export type PushToReconstructPhase =
  | "idle"
  | "connecting"
  | "recording"
  | "processing"
  | "reviewing";

export type HoldTrigger =
  | { kind: "pointer"; pointerId: number }
  | { kind: "touch" }
  | { kind: "keyboard" };

export interface PushToReconstructSnapshot {
  phase: PushToReconstructPhase;
  isTemporaryReconstruct: boolean;
  startedMicForHold: boolean;
  capturedUtteranceIds: string[];
  activeTriggerKind: HoldTrigger["kind"] | null;
}

export interface FlushAndFinalizeResult {
  receivedFinalTurn: boolean;
  utterances: FinalizedUtterance[];
  hadError: boolean;
}

export interface PushToReconstructManagerDeps {
  getListeningStatus: () => ListeningStatus;
  getUtterances: () => readonly FinalizedUtterance[];
  getSuggestionStatus: () => SuggestionStatus;
  getRequiresClarification: () => boolean;
  getHasSuggestionError: () => boolean;
  setMode: (mode: SuggestionMode) => void;
  startListening: () => Promise<void>;
  stopListening: () => Promise<void>;
  setAudioInputPaused: (paused: boolean) => void;
  flushAudioAndFinalizeTurn: (options?: {
    stopSessionAfter?: boolean;
  }) => Promise<FlushAndFinalizeResult>;
  flushPendingBuffer: () => void;
  cancelUnconfirmedReconstruction: (discardUtteranceIds?: readonly string[]) => void;
  processingIdleWatchdogMs?: number;
}

const DEFAULT_PROCESSING_WATCHDOG_MS = 600;

export function createPushToReconstructManager(
  deps: PushToReconstructManagerDeps,
) {
  let phase: PushToReconstructPhase = "idle";
  let isTemporaryReconstruct = false;
  let startedMicForHold = false;
  let activeTrigger: HoldTrigger | null = null;
  let holdSeq = 0;
  let baselineUtteranceIds = new Set<string>();
  let capturedUtteranceIds: string[] = [];
  let finalizationComplete = false;
  let hasFlushedPendingBuffer = false;
  let watchdogTimer: ReturnType<typeof setTimeout> | null = null;
  let disposed = false;

  const listeners = new Set<(snapshot: PushToReconstructSnapshot) => void>();

  const clearWatchdog = () => {
    if (watchdogTimer !== null) {
      clearTimeout(watchdogTimer);
      watchdogTimer = null;
    }
  };

  const getSnapshot = (): PushToReconstructSnapshot => ({
    phase,
    isTemporaryReconstruct,
    startedMicForHold,
    capturedUtteranceIds: [...capturedUtteranceIds],
    activeTriggerKind: activeTrigger?.kind ?? null,
  });

  const emit = () => {
    const snap = getSnapshot();
    for (const listener of listeners) {
      listener(snap);
    }
  };

  const restorePartnerReplyState = (opts: {
    discardIds?: readonly string[];
    stopMicIfStartedForHold?: boolean;
    unpauseMicIfKeptAlive?: boolean;
  }) => {
    clearWatchdog();
    const wasStartedForHold = startedMicForHold;
    phase = "idle";
    isTemporaryReconstruct = false;
    startedMicForHold = false;
    activeTrigger = null;
    finalizationComplete = false;
    hasFlushedPendingBuffer = false;
    const discardIds = opts.discardIds ?? capturedUtteranceIds;
    capturedUtteranceIds = [];

    const listeningNow = deps.getListeningStatus();
    if (
      opts.stopMicIfStartedForHold &&
      wasStartedForHold &&
      (listeningNow === "requesting_permission" ||
        listeningNow === "connecting" ||
        listeningNow === "listening")
    ) {
      void deps.stopListening();
    } else if (
      opts.unpauseMicIfKeptAlive &&
      !wasStartedForHold &&
      listeningNow === "listening"
    ) {
      deps.setAudioInputPaused(false);
    }

    deps.cancelUnconfirmedReconstruction(discardIds);
    deps.setMode("reply");
    emit();
  };

  const armProcessingWatchdog = (expectedHoldSeq: number) => {
    clearWatchdog();
    const timeoutMs =
      deps.processingIdleWatchdogMs ?? DEFAULT_PROCESSING_WATCHDOG_MS;
    watchdogTimer = setTimeout(() => {
      watchdogTimer = null;
      if (
        disposed ||
        holdSeq !== expectedHoldSeq ||
        phase !== "processing" ||
        !finalizationComplete
      ) {
        return;
      }
      if (!hasFlushedPendingBuffer) {
        hasFlushedPendingBuffer = true;
        deps.flushPendingBuffer();
      }
      const statusNow = deps.getSuggestionStatus();
      if (statusNow === "ready" || statusNow === "error") {
        phase = "reviewing";
        emit();
        return;
      }
      if (statusNow === "idle" || statusNow === "no_opportunity") {
        restorePartnerReplyState({
          discardIds: capturedUtteranceIds,
          stopMicIfStartedForHold: false,
          unpauseMicIfKeptAlive: true,
        });
      }
    }, timeoutMs);
  };

  const startHold = (trigger: HoldTrigger) => {
    if (disposed) return;
    if (
      phase === "connecting" ||
      phase === "recording" ||
      phase === "processing"
    ) {
      return;
    }

    const listeningStatus = deps.getListeningStatus();
    if (listeningStatus === "stopping") {
      return;
    }

    if (phase === "reviewing") {
      deps.cancelUnconfirmedReconstruction(capturedUtteranceIds);
    }

    clearWatchdog();
    holdSeq += 1;
    capturedUtteranceIds = [];
    finalizationComplete = false;
    hasFlushedPendingBuffer = false;
    baselineUtteranceIds = new Set(deps.getUtterances().map((u) => u.id));
    activeTrigger = trigger;
    isTemporaryReconstruct = true;

    const micAlreadyListening = listeningStatus === "listening";
    startedMicForHold = !micAlreadyListening;

    deps.setMode("reconstruct");
    deps.setAudioInputPaused(false);

    if (micAlreadyListening) {
      phase = "recording";
      emit();
      return;
    }

    phase = "connecting";
    emit();
    void deps.startListening();
  };

  const releaseHold = async (
    triggerKind?: HoldTrigger["kind"],
    pointerId?: number,
  ): Promise<void> => {
    if (disposed) return;
    if (phase !== "connecting" && phase !== "recording") {
      return;
    }

    if (triggerKind && activeTrigger) {
      if (triggerKind !== activeTrigger.kind) {
        return;
      }
      if (
        triggerKind === "pointer" &&
        activeTrigger.kind === "pointer" &&
        pointerId !== undefined &&
        activeTrigger.pointerId !== pointerId
      ) {
        return;
      }
    }

    activeTrigger = null;

    if (phase === "connecting") {
      holdSeq += 1;
      restorePartnerReplyState({
        discardIds: [],
        stopMicIfStartedForHold: true,
        unpauseMicIfKeptAlive: false,
      });
      return;
    }

    const myHoldSeq = holdSeq;
    phase = "processing";
    finalizationComplete = false;
    hasFlushedPendingBuffer = false;
    emit();

    let result: FlushAndFinalizeResult;
    try {
      result = await deps.flushAudioAndFinalizeTurn({
        stopSessionAfter: startedMicForHold,
      });
    } catch {
      if (disposed || holdSeq !== myHoldSeq || phase !== "processing") {
        return;
      }
      restorePartnerReplyState({
        discardIds: [],
        stopMicIfStartedForHold: true,
        unpauseMicIfKeptAlive: true,
      });
      return;
    }

    if (disposed || holdSeq !== myHoldSeq || phase !== "processing") {
      return;
    }

    const newlyCaptured = result.utterances
      .filter(
        (u) => !baselineUtteranceIds.has(u.id) && u.text.trim().length > 0,
      )
      .map((u) => u.id);

    if (newlyCaptured.length === 0) {
      restorePartnerReplyState({
        discardIds: [],
        stopMicIfStartedForHold: false,
        unpauseMicIfKeptAlive: true,
      });
      return;
    }

    capturedUtteranceIds = newlyCaptured;
    finalizationComplete = true;
    emit();
    syncSuggestionState();
    if (phase === "processing" && deps.getSuggestionStatus() === "idle") {
      armProcessingWatchdog(myHoldSeq);
    }
  };

  const interruptHold = (reason: "pointercancel" | "blur" | "cancel" | "unmount") => {
    if (disposed) return;
    if (
      reason === "blur" &&
      phase === "connecting" &&
      deps.getListeningStatus() === "requesting_permission"
    ) {
      return;
    }

    if (phase === "connecting" || phase === "recording") {
      holdSeq += 1;
      const inProgressUtteranceIds = deps
        .getUtterances()
        .filter((u) => !baselineUtteranceIds.has(u.id))
        .map((u) => u.id);
      restorePartnerReplyState({
        discardIds: inProgressUtteranceIds,
        stopMicIfStartedForHold: true,
        unpauseMicIfKeptAlive: true,
      });
      return;
    }

    if (
      (reason === "cancel" || reason === "unmount") &&
      (phase === "processing" || phase === "reviewing")
    ) {
      holdSeq += 1;
      restorePartnerReplyState({
        discardIds: capturedUtteranceIds,
        stopMicIfStartedForHold: true,
        unpauseMicIfKeptAlive: true,
      });
    }
  };

  const syncListeningStatus = (status: ListeningStatus) => {
    if (disposed) return;
    if (phase === "connecting") {
      if (status === "listening") {
        phase = "recording";
        emit();
      } else if (status === "error" || status === "idle") {
        holdSeq += 1;
        restorePartnerReplyState({
          discardIds: [],
          stopMicIfStartedForHold: false,
          unpauseMicIfKeptAlive: false,
        });
      }
      return;
    }

    if (phase === "recording" && (status === "error" || status === "idle")) {
      holdSeq += 1;
      const inProgressIds = deps
        .getUtterances()
        .filter((u) => !baselineUtteranceIds.has(u.id))
        .map((u) => u.id);
      restorePartnerReplyState({
        discardIds: inProgressIds,
        stopMicIfStartedForHold: false,
        unpauseMicIfKeptAlive: false,
      });
    }
  };

  const syncSuggestionState = () => {
    if (disposed) return;

    if (phase === "processing" && finalizationComplete) {
      const committedIds = new Set(deps.getUtterances().map((u) => u.id));
      const utterancesCommitted = capturedUtteranceIds.some((id) =>
        committedIds.has(id),
      );
      if (!utterancesCommitted) {
        return;
      }

      if (!hasFlushedPendingBuffer) {
        hasFlushedPendingBuffer = true;
        deps.flushPendingBuffer();
      }

      const statusNow = deps.getSuggestionStatus();
      if (statusNow === "evaluating") {
        clearWatchdog();
        return;
      }
      if (statusNow === "ready" || statusNow === "error") {
        clearWatchdog();
        phase = "reviewing";
        emit();
        return;
      }
      if (statusNow === "no_opportunity") {
        restorePartnerReplyState({
          discardIds: capturedUtteranceIds,
          stopMicIfStartedForHold: false,
          unpauseMicIfKeptAlive: true,
        });
      }
      return;
    }

    if (phase === "reviewing") {
      const statusNow = deps.getSuggestionStatus();
      if (
        statusNow === "no_opportunity" &&
        !deps.getRequiresClarification() &&
        !deps.getHasSuggestionError()
      ) {
        restorePartnerReplyState({
          discardIds: capturedUtteranceIds,
          stopMicIfStartedForHold: false,
          unpauseMicIfKeptAlive: true,
        });
      }
    }
  };

  const completeConfirmation = () => {
    if (disposed || !isTemporaryReconstruct) return;
    clearWatchdog();
    holdSeq += 1;
    const wasStartedForHold = startedMicForHold;
    phase = "idle";
    isTemporaryReconstruct = false;
    startedMicForHold = false;
    activeTrigger = null;
    capturedUtteranceIds = [];
    finalizationComplete = false;
    hasFlushedPendingBuffer = false;

    if (!wasStartedForHold && deps.getListeningStatus() === "listening") {
      deps.setAudioInputPaused(false);
    }
    deps.setMode("reply");
    emit();
  };

  const cancelTemporary = () => {
    if (disposed || !isTemporaryReconstruct) return;
    holdSeq += 1;
    restorePartnerReplyState({
      discardIds: capturedUtteranceIds,
      stopMicIfStartedForHold: true,
      unpauseMicIfKeptAlive: true,
    });
  };

  const subscribe = (listener: (snapshot: PushToReconstructSnapshot) => void) => {
    listeners.add(listener);
    return () => {
      listeners.delete(listener);
    };
  };

  const dispose = () => {
    if (disposed) return;
    clearWatchdog();
    if (phase === "connecting" || phase === "recording") {
      interruptHold("unmount");
    }
    disposed = true;
    listeners.clear();
  };

  return {
    getSnapshot,
    subscribe,
    startHold,
    releaseHold,
    interruptHold,
    syncListeningStatus,
    syncSuggestionState,
    completeConfirmation,
    cancelTemporary,
    dispose,
  };
}

export interface UsePushToReconstructOptions {
  listeningStatus: ListeningStatus;
  utterances: readonly FinalizedUtterance[];
  suggestionStatus: SuggestionStatus;
  requiresClarification: boolean;
  hasSuggestionError: boolean;
  setMode: (mode: SuggestionMode) => void;
  startListening: () => Promise<void>;
  stopListening: () => Promise<void>;
  setAudioInputPaused: (paused: boolean) => void;
  flushAudioAndFinalizeTurn: (options?: {
    stopSessionAfter?: boolean;
  }) => Promise<FlushAndFinalizeResult>;
  flushPendingBuffer: () => void;
  cancelUnconfirmedReconstruction: (discardUtteranceIds?: readonly string[]) => void;
}

export function usePushToReconstruct(options: UsePushToReconstructOptions) {
  const latestOptionsRef = useRef(options);
  latestOptionsRef.current = options;

  const managerRef = useRef<ReturnType<typeof createPushToReconstructManager> | null>(
    null,
  );
  if (!managerRef.current) {
    managerRef.current = createPushToReconstructManager({
      getListeningStatus: () => latestOptionsRef.current.listeningStatus,
      getUtterances: () => latestOptionsRef.current.utterances,
      getSuggestionStatus: () => latestOptionsRef.current.suggestionStatus,
      getRequiresClarification: () =>
        latestOptionsRef.current.requiresClarification,
      getHasSuggestionError: () => latestOptionsRef.current.hasSuggestionError,
      setMode: (mode) => latestOptionsRef.current.setMode(mode),
      startListening: () => latestOptionsRef.current.startListening(),
      stopListening: () => latestOptionsRef.current.stopListening(),
      setAudioInputPaused: (paused) =>
        latestOptionsRef.current.setAudioInputPaused(paused),
      flushAudioAndFinalizeTurn: (opts) =>
        latestOptionsRef.current.flushAudioAndFinalizeTurn(opts),
      flushPendingBuffer: () => latestOptionsRef.current.flushPendingBuffer(),
      cancelUnconfirmedReconstruction: (ids) =>
        latestOptionsRef.current.cancelUnconfirmedReconstruction(ids),
    });
  }

  const [snapshot, setSnapshot] = useState<PushToReconstructSnapshot>(() =>
    managerRef.current!.getSnapshot(),
  );

  useEffect(() => {
    const manager = managerRef.current!;
    const unsubscribe = manager.subscribe(setSnapshot);
    return () => {
      unsubscribe();
      manager.dispose();
    };
  }, []);

  useEffect(() => {
    managerRef.current?.syncListeningStatus(options.listeningStatus);
  }, [options.listeningStatus]);

  useEffect(() => {
    managerRef.current?.syncSuggestionState();
  }, [
    options.utterances,
    options.suggestionStatus,
    options.requiresClarification,
    options.hasSuggestionError,
  ]);

  useEffect(() => {
    const isHolding =
      snapshot.phase === "connecting" || snapshot.phase === "recording";
    if (!isHolding || typeof window === "undefined") {
      return;
    }

    const handleWindowPointerUp = (event: PointerEvent) => {
      if (snapshot.activeTriggerKind === "pointer") {
        void managerRef.current?.releaseHold("pointer", event.pointerId);
      }
    };
    const handleWindowPointerCancel = (event: PointerEvent) => {
      if (
        snapshot.activeTriggerKind === "pointer" ||
        event.pointerType === "touch"
      ) {
        managerRef.current?.interruptHold("pointercancel");
      }
    };
    const handleWindowBlur = () => {
      managerRef.current?.interruptHold("blur");
    };

    window.addEventListener("pointerup", handleWindowPointerUp);
    window.addEventListener("pointercancel", handleWindowPointerCancel);
    window.addEventListener("blur", handleWindowBlur);

    return () => {
      window.removeEventListener("pointerup", handleWindowPointerUp);
      window.removeEventListener("pointercancel", handleWindowPointerCancel);
      window.removeEventListener("blur", handleWindowBlur);
    };
  }, [snapshot.phase, snapshot.activeTriggerKind]);

  const startHold = useCallback((trigger: HoldTrigger) => {
    managerRef.current?.startHold(trigger);
  }, []);

  const releaseHold = useCallback(
    (triggerKind?: HoldTrigger["kind"], pointerId?: number) => {
      void managerRef.current?.releaseHold(triggerKind, pointerId);
    },
    [],
  );

  const interruptHold = useCallback(
    (reason: "pointercancel" | "blur" | "cancel" | "unmount" = "cancel") => {
      managerRef.current?.interruptHold(reason);
    },
    [],
  );

  const completeConfirmation = useCallback(() => {
    managerRef.current?.completeConfirmation();
  }, []);

  const cancelTemporary = useCallback(() => {
    managerRef.current?.cancelTemporary();
  }, []);

  return {
    phase: snapshot.phase,
    isTemporaryReconstruct: snapshot.isTemporaryReconstruct,
    startedMicForHold: snapshot.startedMicForHold,
    capturedUtteranceIds: snapshot.capturedUtteranceIds,
    startHold,
    releaseHold,
    interruptHold,
    completeConfirmation,
    cancelTemporary,
  };
}
