import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import React from "react";
import { renderToStaticMarkup } from "react-dom/server";
import {
  createPushToReconstructManager,
  type FlushAndFinalizeResult,
} from "../src/hooks/usePushToReconstruct.ts";
import { ListeningControls } from "../src/components/ListeningControls.tsx";
import { SuggestionPanel } from "../src/components/SuggestionPanel.tsx";
import { pcmWorkletSource } from "../src/audio/pcmWorklet.ts";
import { buildAllFinalTurns } from "../src/utils/transcriptProcessing.ts";
import type {
  LiveConversationContext,
  SuggestionMode,
  SuggestionStatus,
} from "../src/types/suggestions.ts";
import type {
  FinalizedUtterance,
  ListeningStatus,
} from "../src/types/transcription.ts";

interface HarnessOptions {
  initialListeningStatus?: ListeningStatus;
  initialUtterances?: FinalizedUtterance[];
  processingIdleWatchdogMs?: number;
}

function createPushTestHarness(opts: HarnessOptions = {}) {
  let listeningStatus: ListeningStatus = opts.initialListeningStatus ?? "idle";
  let utterances: FinalizedUtterance[] = [...(opts.initialUtterances ?? [])];
  let suggestionStatus: SuggestionStatus = "idle";
  let requiresClarification = false;
  let hasSuggestionError = false;
  let mode: SuggestionMode = "reply";
  let audioPaused = false;
  let flushPendingCalls = 0;
  let startListeningCalls = 0;
  let stopListeningCalls = 0;
  const cancelledDiscardBatches: string[][] = [];
  const modeHistory: SuggestionMode[] = [];
  const audioPausedHistory: boolean[] = [];

  let deferredFlushResolve: ((result: FlushAndFinalizeResult) => void) | null =
    null;
  let flushFinalizeCalls: Array<{ stopSessionAfter?: boolean }> = [];

  const manager = createPushToReconstructManager({
    getListeningStatus: () => listeningStatus,
    getUtterances: () => utterances,
    getSuggestionStatus: () => suggestionStatus,
    getRequiresClarification: () => requiresClarification,
    getHasSuggestionError: () => hasSuggestionError,
    setMode: (next) => {
      mode = next;
      modeHistory.push(next);
    },
    startListening: async () => {
      startListeningCalls += 1;
      listeningStatus = "requesting_permission";
      manager.syncListeningStatus(listeningStatus);
    },
    stopListening: async () => {
      stopListeningCalls += 1;
      listeningStatus = "idle";
      manager.syncListeningStatus(listeningStatus);
    },
    setAudioInputPaused: (paused) => {
      audioPaused = paused;
      audioPausedHistory.push(paused);
    },
    flushAudioAndFinalizeTurn: (options) => {
      flushFinalizeCalls.push({ ...options });
      audioPaused = true;
      audioPausedHistory.push(true);
      return new Promise<FlushAndFinalizeResult>((resolve) => {
        deferredFlushResolve = resolve;
      });
    },
    flushPendingBuffer: () => {
      flushPendingCalls += 1;
    },
    cancelUnconfirmedReconstruction: (discardIds) => {
      cancelledDiscardBatches.push([...(discardIds ?? [])]);
      suggestionStatus = "idle";
      requiresClarification = false;
      hasSuggestionError = false;
    },
    processingIdleWatchdogMs: opts.processingIdleWatchdogMs ?? 50,
  });

  return {
    manager,
    getState: () => ({
      listeningStatus,
      utterances,
      suggestionStatus,
      requiresClarification,
      hasSuggestionError,
      mode,
      audioPaused,
      flushPendingCalls,
      startListeningCalls,
      stopListeningCalls,
      cancelledDiscardBatches,
      modeHistory,
      audioPausedHistory,
      flushFinalizeCalls,
      snapshot: manager.getSnapshot(),
    }),
    setListeningStatus: (next: ListeningStatus) => {
      listeningStatus = next;
      manager.syncListeningStatus(next);
    },
    commitUtterance: (u: FinalizedUtterance) => {
      utterances = [...utterances, u];
      manager.syncSuggestionState();
    },
    setSuggestionOutcome: (
      nextStatus: SuggestionStatus,
      extra?: { requiresClarification?: boolean; hasError?: boolean },
    ) => {
      suggestionStatus = nextStatus;
      requiresClarification = Boolean(extra?.requiresClarification);
      hasSuggestionError = Boolean(extra?.hasError);
      manager.syncSuggestionState();
    },
    resolveFinalize: (result?: Partial<FlushAndFinalizeResult>) => {
      const resolver = deferredFlushResolve;
      deferredFlushResolve = null;
      assert.ok(resolver, "Expected a pending flushAudioAndFinalizeTurn call");
      if (result?.utterances) {
        utterances = result.utterances;
      }
      resolver({
        receivedFinalTurn: result?.receivedFinalTurn ?? true,
        utterances,
        hadError: result?.hadError ?? false,
      });
    },
  };
}

function createEmptyLiveContext(): LiveConversationContext {
  return {
    turns: [],
    hasActivePartial: false,
    activePartialText: "",
    earlySignal: "none",
    lastUpdatedTimestamp: null,
  };
}

test("PTR.1 Default conversation mode in useResponseSuggestions and components is Partner Reply ('reply')", () => {
  const responseHookSource = fs.readFileSync(
    path.resolve("src/hooks/useResponseSuggestions.ts"),
    "utf8",
  );
  assert.match(
    responseHookSource,
    /useState<SuggestionMode>\("reply"\)/,
    "useResponseSuggestions must initialize mode to 'reply' (Partner Reply default)",
  );

  // Partner turns in reply mode stay labeled as partner ('speaker')
  const turns = buildAllFinalTurns(
    [
      {
        id: "1:0",
        turnOrder: 0,
        text: "Would you like water or tea?",
        timestamp: "10:00:00",
      },
    ],
    [],
  );
  assert.equal(turns.length, 1);
  assert.equal(turns[0].role, "speaker");
});

test("PTR.2 Hold to reconstruct while Partner Reply is listening: pauses mic on release, finalizes speech, preserves Partner Reply on Confirm", async () => {
  const partnerUtterance: FinalizedUtterance = {
    id: "1:0",
    turnOrder: 0,
    text: "Do you want water or juice?",
    timestamp: "10:01:00",
  };
  const h = createPushTestHarness({
    initialListeningStatus: "listening",
    initialUtterances: [partnerUtterance],
  });

  // Press and hold while already listening in Partner Reply
  h.manager.startHold({ kind: "pointer", pointerId: 1 });
  let s = h.getState();
  assert.equal(s.mode, "reconstruct");
  assert.equal(s.startListeningCalls, 0);
  assert.equal(s.snapshot.phase, "recording");
  assert.equal(s.snapshot.isTemporaryReconstruct, true);
  assert.equal(s.snapshot.startedMicForHold, false);

  // Release: enters processing, flushes tail & pauses audio input, does NOT stop the active Partner Reply session
  const releasePromise = h.manager.releaseHold("pointer", 1);
  s = h.getState();
  assert.equal(s.snapshot.phase, "processing");
  assert.equal(s.audioPaused, true);
  assert.equal(s.flushFinalizeCalls.length, 1);
  assert.equal(s.flushFinalizeCalls[0].stopSessionAfter, false);

  // AssemblyAI emits final utterance with tail word preserved
  const userUtterance: FinalizedUtterance = {
    id: "1:1",
    turnOrder: 1,
    text: "Water please",
    timestamp: "10:01:05",
  };
  h.resolveFinalize({
    receivedFinalTurn: true,
    utterances: [partnerUtterance, userUtterance],
  });
  await releasePromise;

  // Hook commits utterance & flushes continuation buffer immediately once
  h.commitUtterance(userUtterance);
  s = h.getState();
  assert.equal(s.flushPendingCalls, 1);
  assert.deepEqual(s.snapshot.capturedUtteranceIds, ["1:1"]);

  // Reconstruction evaluates and becomes ready -> reviewing
  h.setSuggestionOutcome("evaluating");
  assert.equal(h.getState().snapshot.phase, "processing");
  h.setSuggestionOutcome("ready");
  assert.equal(h.getState().snapshot.phase, "reviewing");

  // Confirm intended message -> returns to Partner Reply & unpauses active Partner Reply mic
  h.manager.completeConfirmation();
  s = h.getState();
  assert.equal(s.mode, "reply");
  assert.equal(s.snapshot.phase, "idle");
  assert.equal(s.snapshot.isTemporaryReconstruct, false);
  assert.equal(s.audioPaused, false);
  assert.equal(s.stopListeningCalls, 0);
});

test("PTR.3 Hold to reconstruct from idle mic: opens mic on press, stops mic on release after awaiting final turn, restores Partner Reply", async () => {
  const h = createPushTestHarness({ initialListeningStatus: "idle" });

  h.manager.startHold({ kind: "pointer", pointerId: 2 });
  assert.equal(h.getState().mode, "reconstruct");
  assert.equal(h.getState().startListeningCalls, 1);
  assert.equal(h.getState().snapshot.phase, "connecting");
  assert.equal(h.getState().snapshot.startedMicForHold, true);

  // Permission granted & WS opens -> recording
  h.setListeningStatus("connecting");
  h.setListeningStatus("listening");
  assert.equal(h.getState().snapshot.phase, "recording");

  // Release -> stops mic after finalizing pending turn
  const releasePromise = h.manager.releaseHold("pointer", 2);
  assert.equal(h.getState().snapshot.phase, "processing");
  assert.equal(h.getState().flushFinalizeCalls[0].stopSessionAfter, true);

  const userUtterance: FinalizedUtterance = {
    id: "2:0",
    turnOrder: 0,
    text: "Turn up the heat",
    timestamp: "10:02:00",
  };
  h.setListeningStatus("idle");
  h.resolveFinalize({ receivedFinalTurn: true, utterances: [userUtterance] });
  await releasePromise;

  h.commitUtterance(userUtterance);
  h.setSuggestionOutcome("evaluating");
  h.setSuggestionOutcome("ready");
  assert.equal(h.getState().snapshot.phase, "reviewing");

  h.manager.completeConfirmation();
  const s = h.getState();
  assert.equal(s.mode, "reply");
  assert.equal(s.snapshot.phase, "idle");
});

test("PTR.4 Cancellation (explicit Cancel and rejecting all candidates) discards unconfirmed utterances without Partner Reply contamination", async () => {
  const partnerTurn: FinalizedUtterance = {
    id: "1:0",
    turnOrder: 0,
    text: "Are you cold?",
    timestamp: "10:03:00",
  };
  const h = createPushTestHarness({
    initialListeningStatus: "listening",
    initialUtterances: [partnerTurn],
  });

  // 1) Explicit cancel from reviewing
  h.manager.startHold({ kind: "pointer", pointerId: 3 });
  const rel = h.manager.releaseHold("pointer", 3);
  const abortedDraft: FinalizedUtterance = {
    id: "1:1",
    turnOrder: 1,
    text: "Need blanket",
    timestamp: "10:03:05",
  };
  h.resolveFinalize({
    receivedFinalTurn: true,
    utterances: [partnerTurn, abortedDraft],
  });
  await rel;
  h.commitUtterance(abortedDraft);
  h.setSuggestionOutcome("ready");
  assert.equal(h.getState().snapshot.phase, "reviewing");

  h.manager.cancelTemporary();
  let s = h.getState();
  assert.equal(s.mode, "reply");
  assert.equal(s.snapshot.phase, "idle");
  assert.equal(s.audioPaused, false);
  assert.deepEqual(s.cancelledDiscardBatches, [["1:1"]]);

  // Cancelled temporary utterance is NEVER treated as partner ('speaker') speech in future reply history
  const rebuilt = buildAllFinalTurns(
    [partnerTurn, abortedDraft],
    [],
    {},
    { "1:0": "reply", "1:1": "reconstruct" },
    new Set(["1:1"]),
    "reply",
  );
  assert.deepEqual(
    rebuilt.map((t) => t.turnKey),
    ["1:0"],
  );

  // 2) Rejecting all candidates also automatically cancels & returns to Partner Reply
  h.manager.startHold({ kind: "pointer", pointerId: 4 });
  const rel2 = h.manager.releaseHold("pointer", 4);
  const rejectedDraft: FinalizedUtterance = {
    id: "1:2",
    turnOrder: 2,
    text: "No thanks",
    timestamp: "10:03:20",
  };
  h.resolveFinalize({
    receivedFinalTurn: true,
    utterances: [partnerTurn, abortedDraft, rejectedDraft],
  });
  await rel2;
  h.commitUtterance(rejectedDraft);
  h.setSuggestionOutcome("ready");
  assert.equal(h.getState().snapshot.phase, "reviewing");

  // Rejecting last candidate transitions suggestionStatus to no_opportunity
  h.setSuggestionOutcome("no_opportunity", {
    requiresClarification: false,
    hasError: false,
  });
  s = h.getState();
  assert.equal(s.mode, "reply");
  assert.equal(s.snapshot.phase, "idle");
  assert.deepEqual(s.cancelledDiscardBatches[1], ["1:2"]);
});

test("PTR.5 Rapid press/release sequences (before mic connects & empty speech) recover cleanly without stuck states", async () => {
  // Case A: Release before connection completes
  const hConnecting = createPushTestHarness({ initialListeningStatus: "idle" });
  hConnecting.manager.startHold({ kind: "pointer", pointerId: 5 });
  assert.equal(hConnecting.getState().snapshot.phase, "connecting");
  await hConnecting.manager.releaseHold("pointer", 5);
  assert.equal(hConnecting.getState().snapshot.phase, "idle");
  assert.equal(hConnecting.getState().mode, "reply");
  assert.equal(hConnecting.getState().stopListeningCalls, 1);

  // Case B: Release while recording with zero captured speech
  const hEmpty = createPushTestHarness({ initialListeningStatus: "listening" });
  hEmpty.manager.startHold({ kind: "pointer", pointerId: 6 });
  assert.equal(hEmpty.getState().snapshot.phase, "recording");
  const rel = hEmpty.manager.releaseHold("pointer", 6);
  hEmpty.resolveFinalize({ receivedFinalTurn: false, utterances: [] });
  await rel;
  assert.equal(hEmpty.getState().snapshot.phase, "idle");
  assert.equal(hEmpty.getState().mode, "reply");
  assert.equal(hEmpty.getState().audioPaused, false);
  assert.equal(hEmpty.getState().flushPendingCalls, 0);
});

test("PTR.6 Pointer cancellation, focus loss (blur), permission dialog blur exception, and unmount cleanup prevent stuck recording", () => {
  // 1) pointercancel while recording terminates cleanly
  const h1 = createPushTestHarness({ initialListeningStatus: "listening" });
  h1.manager.startHold({ kind: "pointer", pointerId: 7 });
  assert.equal(h1.getState().snapshot.phase, "recording");
  h1.manager.interruptHold("pointercancel");
  assert.equal(h1.getState().snapshot.phase, "idle");
  assert.equal(h1.getState().mode, "reply");
  assert.equal(h1.getState().audioPaused, false);

  // 2) blur while recording terminates cleanly
  const h2 = createPushTestHarness({ initialListeningStatus: "idle" });
  h2.manager.startHold({ kind: "pointer", pointerId: 8 });
  h2.setListeningStatus("listening");
  assert.equal(h2.getState().snapshot.phase, "recording");
  h2.manager.interruptHold("blur");
  assert.equal(h2.getState().snapshot.phase, "idle");
  assert.equal(h2.getState().mode, "reply");
  assert.equal(h2.getState().stopListeningCalls, 1);

  // 3) blur while requesting_permission (browser mic prompt) must NOT abort the hold
  const h3 = createPushTestHarness({ initialListeningStatus: "idle" });
  h3.manager.startHold({ kind: "pointer", pointerId: 9 });
  assert.equal(h3.getState().listeningStatus, "requesting_permission");
  assert.equal(h3.getState().snapshot.phase, "connecting");
  h3.manager.interruptHold("blur");
  assert.equal(h3.getState().snapshot.phase, "connecting");

  // 4) Unmount disposes cleanly
  h3.setListeningStatus("listening");
  assert.equal(h3.getState().snapshot.phase, "recording");
  h3.manager.dispose();
  assert.equal(h3.getState().snapshot.phase, "idle");
  assert.equal(h3.getState().stopListeningCalls, 1);
});

test("PTR.7 Keyboard & mismatched pointer filtering + no duplicate flush calls", async () => {
  const h = createPushTestHarness({ initialListeningStatus: "listening" });
  h.manager.startHold({ kind: "keyboard" });
  assert.equal(h.getState().snapshot.phase, "recording");

  // Mismatched pointerup must NOT release a keyboard hold
  await h.manager.releaseHold("pointer", 99);
  assert.equal(h.getState().snapshot.phase, "recording");

  // Matching keyboard keyup releases
  const rel = h.manager.releaseHold("keyboard");
  const u: FinalizedUtterance = {
    id: "1:0",
    turnOrder: 0,
    text: "Help me sit up",
    timestamp: "10:04:00",
  };
  h.resolveFinalize({ receivedFinalTurn: true, utterances: [u] });
  await rel;

  // Multiple syncSuggestionState calls only flush pending buffer once
  h.commitUtterance(u);
  h.manager.syncSuggestionState();
  h.manager.syncSuggestionState();
  assert.equal(h.getState().flushPendingCalls, 1);
});

test("PTR.8 AudioWorklet source supports flush_and_pause with >= 50ms tail padding and no post-release capture", () => {
  assert.match(pcmWorkletSource, /flush_and_pause/);
  assert.match(pcmWorkletSource, /minFlushSamples/);
  assert.match(pcmWorkletSource, /this\.capturing\s*=\s*false/);
  assert.match(pcmWorkletSource, /if\s*\(!this\.capturing\)\s*\{\s*return true;/);
});

test("PTR.9 Duplicate in-flight suggestion safeguard in useResponseSuggestions", () => {
  const source = fs.readFileSync(
    path.resolve("src/hooks/useResponseSuggestions.ts"),
    "utf8",
  );
  assert.match(source, /activeRequestSignatureRef/);
  assert.match(source, /cancelUnconfirmedReconstruction/);
  assert.match(source, /flushPendingBuffer/);
});

test("PTR.10 ListeningControls & SuggestionPanel render Push-to-Reconstruct states and mobile touch attributes", () => {
  const noop = () => {};

  const idleHtml = renderToStaticMarkup(
    React.createElement(ListeningControls, {
      status: "idle",
      isMicActive: false,
      micLevel: 0,
      hasTranscriptContent: false,
      onStart: noop,
      onStop: noop,
      onClear: noop,
      pushPhase: "idle",
      onStartHold: noop,
      onReleaseHold: noop,
      onInterruptHold: noop,
    }),
  );
  assert.match(idleHtml, /Hold to reconstruct/);
  assert.match(idleHtml, /touch-none/);
  assert.match(idleHtml, /select-none/);

  const recordingHtml = renderToStaticMarkup(
    React.createElement(ListeningControls, {
      status: "listening",
      isMicActive: true,
      micLevel: 0.72,
      hasTranscriptContent: false,
      onStart: noop,
      onStop: noop,
      onClear: noop,
      pushPhase: "recording",
      onStartHold: noop,
      onReleaseHold: noop,
      onInterruptHold: noop,
    }),
  );
  assert.match(recordingHtml, /Listening to you…/);
  assert.match(recordingHtml, /Cancel/);

  const processingHtml = renderToStaticMarkup(
    React.createElement(ListeningControls, {
      status: "idle",
      isMicActive: false,
      micLevel: 0,
      hasTranscriptContent: true,
      onStart: noop,
      onStop: noop,
      onClear: noop,
      pushPhase: "processing",
      onStartHold: noop,
      onReleaseHold: noop,
      onInterruptHold: noop,
    }),
  );
  assert.match(processingHtml, /Reconstructing your message…/);

  const panelHtml = renderToStaticMarkup(
    React.createElement(SuggestionPanel, {
      mode: "reconstruct",
      liveContext: createEmptyLiveContext(),
      confirmedRepliesCount: 0,
      status: "ready",
      contextSummary: null,
      opportunityReason: null,
      suggestions: [
        {
          id: "c1",
          rank: 1,
          text: "Water please.",
          intentLabel: "Suggested reconstruction",
          candidateKind: "reconstruction",
        },
      ],
      selectedResponse: null,
      lastConfirmedResponse: null,
      error: null,
      hasFinalizedSpeech: true,
      isTemporaryReconstruct: true,
      onSelect: noop,
      onSaveEdit: noop,
      onConfirmSelected: noop,
      onReject: noop,
      onGenerateNow: noop,
      onClearSelected: noop,
      onDismissConfirmedNotice: noop,
      onDismissError: noop,
      onCancelTemporaryReconstruction: noop,
    }),
  );
  assert.match(panelHtml, /Cancel reconstruction and return to Partner Reply/);
  assert.match(panelHtml, /Water please\./);
});
