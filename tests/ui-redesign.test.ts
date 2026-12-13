import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import React from "react";
import { renderToStaticMarkup } from "react-dom/server";
import App from "../src/App.tsx";
import { ConfirmedMessagesPanel } from "../src/components/ConfirmedMessagesPanel.tsx";
import { FinalizedTranscriptPanel } from "../src/components/FinalizedTranscriptPanel.tsx";
import { ListeningControls } from "../src/components/ListeningControls.tsx";
import { LiveTranscriptPanel } from "../src/components/LiveTranscriptPanel.tsx";
import { MicDiagnostics } from "../src/components/MicDiagnostics.tsx";
import { SuggestionPanel } from "../src/components/SuggestionPanel.tsx";
import type { ConversationTurn, LiveConversationContext } from "../src/types/suggestions.ts";
import type { FinalizedUtterance } from "../src/types/transcription.ts";

function emptyContext(): LiveConversationContext {
  return {
    turns: [],
    hasActivePartial: false,
    activePartialText: "",
    earlySignal: "none",
  };
}

test("UI.1 App renders seamless header, theme toggle, Settings, dual-action controls, and unified studio layout", () => {
  const html = renderToStaticMarkup(React.createElement(App));
  assert.match(html, /NeuroTalk/);
  assert.match(html, /\/assets\/logo-light\.png/);
  assert.match(html, /\/assets\/logo-dark\.png/);
  assert.match(html, /Switch to dark mode/);
  assert.match(html, /Settings/);
  assert.match(html, /Assisted Conversation/);
  assert.match(html, /Hold to reconstruct/);
  assert.match(html, /Start Listening/);
  assert.match(html, /Partner Reply/);
  assert.match(html, /Listening Now/);
  assert.match(html, /Conversation History/);
  assert.match(html, /lg:grid-cols-12/);
  assert.match(html, /dark:bg-\[#0C172B\]/);
});

test("UI.2 ListeningControls prioritizes Hold to reconstruct (#1 large) over Start Listening (#2) with dark mode & 48px+ targets", () => {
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
      mode: "reply",
      onModeChange: noop,
    }),
  );
  assert.match(idleHtml, /Hold to reconstruct/);
  assert.match(idleHtml, /Start Listening/);
  assert.match(idleHtml, /flex-\[1\.45\]/);
  assert.match(idleHtml, /min-h-20/);
  assert.match(idleHtml, /min-h-16/);
  assert.match(idleHtml, /min-h-12/);
  assert.match(idleHtml, /Partner Reply/);
  assert.match(idleHtml, /Reconstruct Speech/);

  const holdIdx = idleHtml.indexOf("Hold to reconstruct");
  const startIdx = idleHtml.indexOf("Start Listening");
  assert.ok(holdIdx >= 0 && startIdx > holdIdx);

  const recordingHtml = renderToStaticMarkup(
    React.createElement(ListeningControls, {
      status: "listening",
      isMicActive: true,
      micLevel: 0.65,
      hasTranscriptContent: true,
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
  assert.match(recordingHtml, /Speak now · Release when finished/);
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
  assert.match(processingHtml, /nt-progress-sweep/);
});

test("UI.3 LiveTranscriptPanel and FinalizedTranscriptPanel support embedded seamless mode and role clarity", () => {
  const liveHtml = renderToStaticMarkup(
    React.createElement(LiveTranscriptPanel, {
      embedded: true,
      status: "listening",
      partialTranscript: "Would you like some",
    }),
  );
  assert.match(liveHtml, /Would you like some/);
  assert.match(liveHtml, /Receiving live speech/);
  assert.doesNotMatch(liveHtml, /rounded-2xl/);

  const utterances: FinalizedUtterance[] = [
    { id: "1:0", turnOrder: 0, text: "How are you feeling today?", timestamp: "09:15:00" },
    { id: "1:1", turnOrder: 1, text: "Want water", timestamp: "09:15:08" },
  ];
  const historyHtml = renderToStaticMarkup(
    React.createElement(FinalizedTranscriptPanel, {
      embedded: true,
      utterances,
      activeMode: "reply",
      utteranceModes: { "1:0": "reply", "1:1": "reconstruct" },
      replacedUtteranceKeys: new Set(["1:1"]),
      roleOverrides: {},
      onToggleUtteranceRole: () => {},
    }),
  );
  assert.match(historyHtml, /Partner/);
  assert.match(historyHtml, /You \(ASR · confirmed\)/);
  assert.match(historyHtml, /Mark as mine/);
  assert.match(historyHtml, /Mark as partner/);
  assert.doesNotMatch(historyHtml, /border-l-2/);
  assert.doesNotMatch(historyHtml, /rounded-2xl/);
});

test("UI.4 SuggestionPanel renders raw ASR comparison, recommended candidate, draft confirmation, clarification, and error states", () => {
  const noop = () => {};

  const readyHtml = renderToStaticMarkup(
    React.createElement(SuggestionPanel, {
      embedded: true,
      mode: "reconstruct",
      liveContext: emptyContext(),
      confirmedRepliesCount: 0,
      status: "ready",
      targetTurn: { turnKey: "1:1", turnNumber: 1, text: "Want water", timestamp: "09:15:08" },
      suggestionsTurn: { turnKey: "1:1", turnNumber: 1, text: "Want water", timestamp: "09:15:08" },
      contextSummary: null,
      opportunityReason: "Clear short request.",
      suggestions: [
        {
          id: "c1",
          rank: 1,
          text: "I want water.",
          intentLabel: "Suggested reconstruction",
          candidateKind: "reconstruction",
          relevanceScore: 0.94,
        },
        {
          id: "c2",
          rank: 2,
          text: "I would like water.",
          intentLabel: "Alternative interpretation",
          candidateKind: "alternative",
          relevanceScore: 0.78,
        },
      ],
      uncertaintyLevel: "uncertain",
      uncertaintyReason: "Two minimal phrasings are plausible.",
      requiresClarification: false,
      selectedResponse: "I want water.",
      selectedDraftTargetTurn: { turnKey: "1:1", turnNumber: 1, text: "Want water", timestamp: "09:15:08" },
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
  assert.match(readyHtml, /Recognized speech \(raw ASR\)/);
  assert.match(readyHtml, /Recommended match \(unconfirmed\)/);
  assert.match(readyHtml, /Confirm Intended Message/);
  assert.match(readyHtml, /Alternative interpretation/);
  assert.match(readyHtml, /dark:bg-\[#11254A\]/);

  const errorHtml = renderToStaticMarkup(
    React.createElement(SuggestionPanel, {
      mode: "reply",
      liveContext: emptyContext(),
      confirmedRepliesCount: 0,
      status: "error",
      contextSummary: null,
      opportunityReason: null,
      suggestions: [],
      selectedResponse: null,
      lastConfirmedResponse: null,
      error: { code: "GEMINI_TIMEOUT", message: "The suggestion request timed out." },
      hasFinalizedSpeech: true,
      onSelect: noop,
      onSaveEdit: noop,
      onConfirmSelected: noop,
      onReject: noop,
      onGenerateNow: noop,
      onClearSelected: noop,
      onDismissConfirmedNotice: noop,
      onDismissError: noop,
    }),
  );
  assert.match(errorHtml, /Suggestion engine unavailable/);
  assert.match(errorHtml, /The suggestion request timed out\./);
});

test("UI.5 ConfirmedMessagesPanel renders Browser voice fallback and CSS declares Tailwind v4 dark custom variant", () => {
  const msg: ConversationTurn = {
    turnKey: "user:1:100::after::1:0",
    role: "user",
    text: "I want water.",
    timestamp: "09:16:00",
    isFinal: true,
  };
  const html = renderToStaticMarkup(
    React.createElement(ConfirmedMessagesPanel, {
      embedded: true,
      confirmedMessages: [msg],
      isTtsSupported: true,
      ttsEngine: "browser_fallback",
      speakingMessageId: null,
      spokenMessageIds: [msg.turnKey],
      ttsError: null,
      onSpeak: () => {},
      onStop: () => {},
      onDismissTtsError: () => {},
    }),
  );
  assert.match(html, /Browser voice fallback/);
  assert.match(html, /Replay/);
  assert.doesNotMatch(html, /border-l-2/);

  const css = fs.readFileSync(path.resolve("src/index.css"), "utf8");
  assert.match(css, /@custom-variant dark \(&:where\(\.dark, \.dark \*\)\);/);
});

test("UI.6 MicDiagnostics keeps Microphone Setup Check and Test Microphone without telemetry rows", () => {
  const html = renderToStaticMarkup(React.createElement(MicDiagnostics));
  assert.match(html, /Microphone Setup Check/);
  assert.match(html, /Test Microphone/);
  assert.doesNotMatch(html, /Secure context/);
  assert.doesNotMatch(html, /Embedded frame/);
  assert.doesNotMatch(html, /Browser audio API/);
  assert.doesNotMatch(html, /Frame permission policy/);
});
