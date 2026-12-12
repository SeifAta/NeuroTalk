import test from "node:test";
import assert from "node:assert/strict";
import type { FinalizedUtterance } from "../src/types/transcription.ts";
import type {
  ContinuationAssemblyGroup,
  ConversationTurn,
} from "../src/types/suggestions.ts";
import {
  buildGeminiRequestConfig,
  evaluateCandidateAcousticFit,
  formatConversationForPrompt,
  parseAndNormalizeGeminiSuggestionText,
} from "../server/suggestionService.ts";
import {
  assessResponseOpportunity,
  buildEvaluationTurns,
  stepContinuationBuffer,
} from "../src/utils/transcriptProcessing.ts";

function makeTurn(
  turnKey: string,
  role: "speaker" | "user",
  text: string,
  acousticMetadata?: FinalizedUtterance["acousticMetadata"],
  timestamp = "12:00:01",
): ConversationTurn {
  return {
    turnKey,
    role,
    text,
    timestamp,
    isFinal: true,
    ...(acousticMetadata ? { acousticMetadata } : {}),
  };
}

// ---------------------------------------------------------------------------
// 1. Minimal repair preference for short phrases ("Want water.")
// ---------------------------------------------------------------------------

test("1. Short phrase 'Want water.' prefers minimal repair over unnecessary politeness expansion", () => {
  const wantWater = makeTurn("1:1", "user", "Want water.", {
    durationMs: 650,
    wordCount: 2,
    avgWordConfidence: 0.84,
    minWordConfidence: 0.8,
  });

  const minimalFit = evaluateCandidateAcousticFit("I want water.", wantWater);
  const verbatimFit = evaluateCandidateAcousticFit("Want water.", wantWater);
  const politeExpandedFit = evaluateCandidateAcousticFit(
    "I would like some water, please.",
    wantWater,
  );

  assert.equal(minimalFit.fitsSoftBounds, true);
  assert.equal(verbatimFit.fitsSoftBounds, true);
  assert.ok(
    minimalFit.acousticCompatibilityScore > politeExpandedFit.acousticCompatibilityScore,
    "Minimal repair should score higher acoustically than unrequested politeness padding",
  );

  // Even if model lists polite expansion first with slightly higher relevance, minimal repair outranks it
  const raw = JSON.stringify({
    opportunity: { shouldSuggest: true, reason: "Short water request." },
    context: {
      currentTopic: "Water request",
      summaryLine: "User ASR said 'Want water.'.",
      discussionPoints: [],
    },
    uncertaintyLevel: "clear",
    requiresClarification: false,
    candidates: [
      {
        text: "I would like some water, please.",
        candidateKind: "reconstruction",
        intentLabel: "Suggested reconstruction",
        relevanceScore: 0.91,
      },
      {
        text: "I want water.",
        candidateKind: "alternative",
        intentLabel: "Alternative interpretation",
        relevanceScore: 0.88,
      },
    ],
  });

  const normalized = parseAndNormalizeGeminiSuggestionText(raw, "1:1", {
    mode: "reconstruct",
    latestFinalUtterance: wantWater,
  });
  assert.equal(normalized.suggestions[0].text, "I want water.");
  assert.equal(normalized.suggestions[0].candidateKind, "reconstruction");

  const cfg = buildGeminiRequestConfig({
    mode: "reconstruct",
    history: [],
    latestFinalUtterance: wantWater,
  });
  assert.match(cfg.config.systemInstruction, /Prefer minimal repairs/i);
  assert.match(
    cfg.config.systemInstruction,
    /Do NOT automatically add unrequested politeness fillers/i,
  );
});

// ---------------------------------------------------------------------------
// 2. Prior unconfirmed need ("I need the") must not reject "Would you like tea or coffee?"
// ---------------------------------------------------------------------------

test("2. Prior unconfirmed 'I need the' is labeled unconfirmed and prompt forbids overriding 'Would you like tea or coffee?'", () => {
  const priorUnconfirmed = makeTurn("1:6", "user", "I need the", {
    durationMs: 700,
    wordCount: 3,
    avgWordConfidence: 0.82,
    minWordConfidence: 0.76,
  });
  const latestClearQuestion = makeTurn(
    "1:7",
    "user",
    "Would you like tea or coffee?",
    {
      durationMs: 1450,
      wordCount: 6,
      avgWordConfidence: 0.94,
      minWordConfidence: 0.89,
    },
    "12:00:08",
  );

  const prompt = formatConversationForPrompt(
    [priorUnconfirmed],
    latestClearQuestion,
    undefined,
    null,
    "reconstruct",
  );

  assert.match(prompt, /User ASR \(unconfirmed\) \(final\): I need the/);
  assert.doesNotMatch(prompt, /User \(confirmed\) \(final\): I need the/);
  assert.match(
    prompt,
    /User ASR \(to reconstruct, unconfirmed\) \(latest final\): Would you like tea or coffee\?/,
  );

  const cfg = buildGeminiRequestConfig({
    mode: "reconstruct",
    history: [priorUnconfirmed],
    latestFinalUtterance: latestClearQuestion,
  });
  assert.match(
    cfg.config.systemInstruction,
    /NEVER let prior context override an already complete, intelligible current utterance/i,
  );
});

// ---------------------------------------------------------------------------
// 3. Complete understandable utterance remains selectable even on spurious clarification
// ---------------------------------------------------------------------------

test("3. Complete intelligible utterance 'Would you like tea or coffee?' stays selectable even if model returns context-clash clarification", () => {
  const latestClearQuestion = makeTurn(
    "1:7",
    "user",
    "Would you like tea or coffee?",
    {
      durationMs: 1450,
      wordCount: 6,
      avgWordConfidence: 0.94,
      minWordConfidence: 0.89,
    },
  );

  const spuriousClarify = JSON.stringify({
    opportunity: {
      shouldSuggest: true,
      reason: "Utterance differs from previous incomplete need statement.",
    },
    context: {
      currentTopic: "Tea or coffee",
      summaryLine: "User ASR uttered 'Would you like tea or coffee?'.",
      discussionPoints: [],
    },
    uncertaintyLevel: "uncertain",
    uncertaintyReason: "Prior turn expressed an incomplete need.",
    requiresClarification: true,
    clarificationPrompt:
      "You were expressing a need, but the system heard a question about tea or coffee. Could you repeat what you need?",
    candidates: [],
  });

  const result = parseAndNormalizeGeminiSuggestionText(spuriousClarify, "1:7", {
    mode: "reconstruct",
    latestFinalUtterance: latestClearQuestion,
  });

  assert.equal(result.requiresClarification, false);
  assert.equal(result.clarificationPrompt, undefined);
  assert.equal(result.suggestions.length, 1);
  assert.equal(result.suggestions[0].text, "Would you like tea or coffee?");
  assert.equal(result.suggestions[0].candidateKind, "reconstruction");
  assert.equal(result.uncertaintyLevel, "uncertain");
});

// ---------------------------------------------------------------------------
// 4. Context summary rules separate explicit statements from uncertain inferences
// ---------------------------------------------------------------------------

test("4. 'I want to go home.' followed by 'I don't want to go.' keeps unconfirmed ASR marked and prohibits overclaiming unstated destination", () => {
  const turn4 = makeTurn("1:4", "user", "I want to go home.", {
    durationMs: 1100,
    wordCount: 5,
    avgWordConfidence: 0.92,
    minWordConfidence: 0.87,
  });
  const turn5 = makeTurn(
    "1:5",
    "user",
    "I don't want to go.",
    {
      durationMs: 1050,
      wordCount: 5,
      avgWordConfidence: 0.91,
      minWordConfidence: 0.86,
    },
    "12:00:06",
  );

  const cfg = buildGeminiRequestConfig({
    mode: "reconstruct",
    history: [turn4],
    latestFinalUtterance: turn5,
  });

  assert.match(cfg.contents, /User ASR \(unconfirmed\) \(final\): I want to go home\./);
  assert.match(
    cfg.contents,
    /User ASR \(to reconstruct, unconfirmed\) \(latest final\): I don't want to go\./,
  );
  assert.match(
    cfg.config.systemInstruction,
    /Separate explicitly stated facts from unconfirmed ASR and uncertain cross-turn inferences/i,
  );
  assert.match(
    cfg.config.systemInstruction,
    /Represent any inferred cross-turn relationship.*as uncertain or omit the unstated link/i,
  );
});

// ---------------------------------------------------------------------------
// 5. Incomplete / low-confidence utterances still trigger clarification
// ---------------------------------------------------------------------------

test("5. Incomplete fragment 'I need the' and low-confidence 'Buh tuh muh.' still trigger clarification with 0 candidates", () => {
  const incompleteTurn = makeTurn("1:6", "user", "I need the", {
    durationMs: 680,
    wordCount: 3,
    avgWordConfidence: 0.85,
    minWordConfidence: 0.8,
  });
  const clarifyIncomplete = JSON.stringify({
    opportunity: { shouldSuggest: true, reason: "Utterance cut off mid-phrase." },
    context: {
      currentTopic: "Incomplete request",
      summaryLine: "User ASR stopped after 'I need the'.",
      discussionPoints: [],
    },
    uncertaintyLevel: "uncertain",
    requiresClarification: true,
    clarificationPrompt: "What is it that you need?",
    candidates: [],
  });

  const resIncomplete = parseAndNormalizeGeminiSuggestionText(
    clarifyIncomplete,
    "1:6",
    {
      mode: "reconstruct",
      latestFinalUtterance: incompleteTurn,
    },
  );
  assert.equal(resIncomplete.requiresClarification, true);
  assert.equal(resIncomplete.suggestions.length, 0);
  assert.equal(resIncomplete.clarificationPrompt, "What is it that you need?");

  const degradedTurn = makeTurn("1:9", "user", "Buh tuh muh.", {
    durationMs: 900,
    wordCount: 3,
    avgWordConfidence: 0.31,
    minWordConfidence: 0.22,
  });
  const clarifyDegraded = JSON.stringify({
    opportunity: { shouldSuggest: true, reason: "Very low ASR confidence." },
    context: {
      currentTopic: "Unclear utterance",
      summaryLine: "Speech was unclear.",
      discussionPoints: [],
    },
    uncertaintyLevel: "uncertain",
    requiresClarification: true,
    clarificationPrompt: "Could you repeat that slowly?",
    candidates: [],
  });

  const resDegraded = parseAndNormalizeGeminiSuggestionText(
    clarifyDegraded,
    "1:9",
    {
      mode: "reconstruct",
      latestFinalUtterance: degradedTurn,
    },
  );
  assert.equal(resDegraded.requiresClarification, true);
  assert.equal(resDegraded.suggestions.length, 0);
});

// ---------------------------------------------------------------------------
// 6. Continuation grouping ("When I got home," + "I felt sick.") continues to work
// ---------------------------------------------------------------------------

test("6. Continuation grouping merges 'When I got home,' + 'I felt sick.' in reconstruct mode", () => {
  const t1 = makeTurn("1:2", "user", "When I got home,", undefined, "12:00:02");
  const t2 = makeTurn("1:3", "user", "I felt sick.", undefined, "12:00:04");

  const s1 = stepContinuationBuffer({
    buffer: null,
    recentUnit: null,
    nextTurn: t1,
    nowMs: 2000,
    mode: "reconstruct",
  });
  assert.equal(s1.kind, "hold");

  const s2 = stepContinuationBuffer({
    buffer: s1.buffer,
    recentUnit: null,
    nextTurn: t2,
    nowMs: 2600,
    mode: "reconstruct",
  });
  assert.equal(s2.kind, "flush_now");
  assert.equal(s2.turnsToEvaluate.length, 2);

  const groups: ContinuationAssemblyGroup[] = [
    {
      targetTurnKey: "1:3",
      contributingTurnKeys: ["1:2", "1:3"],
      role: "user",
    },
  ];
  const assembled = buildEvaluationTurns([t1, t2], groups);
  assert.equal(assembled.length, 1);
  assert.equal(assembled[0].text, "When I got home, I felt sick.");
  assert.equal(assembled[0].role, "user");
});

// ---------------------------------------------------------------------------
// 7. Explicit negation ("I don't want to go.") remains preserved
// ---------------------------------------------------------------------------

test("7. Explicit negation in 'I don't want to go.' stays preserved and polarity reversal is rejected", () => {
  const negated = makeTurn("1:5", "user", "I don't want to go.", {
    durationMs: 1050,
    wordCount: 5,
    avgWordConfidence: 0.91,
    minWordConfidence: 0.86,
  });

  assert.equal(
    evaluateCandidateAcousticFit("I want to go.", negated).preservesNegation,
    false,
  );
  assert.equal(
    evaluateCandidateAcousticFit("I don't want to go.", negated).preservesNegation,
    true,
  );

  const raw = JSON.stringify({
    opportunity: { shouldSuggest: true, reason: "Negated statement." },
    context: {
      currentTopic: "Going out",
      summaryLine: "User ASR said 'I don't want to go.'.",
      discussionPoints: [],
    },
    uncertaintyLevel: "clear",
    requiresClarification: false,
    candidates: [
      {
        text: "I don't want to go.",
        candidateKind: "reconstruction",
        intentLabel: "Suggested reconstruction",
        relevanceScore: 0.96,
      },
      {
        text: "I want to go.",
        candidateKind: "alternative",
        intentLabel: "Alternative interpretation",
        relevanceScore: 0.6,
      },
    ],
  });

  const parsed = parseAndNormalizeGeminiSuggestionText(raw, "1:5", {
    mode: "reconstruct",
    latestFinalUtterance: negated,
  });
  assert.equal(parsed.suggestions.length, 1);
  assert.equal(parsed.suggestions[0].text, "I don't want to go.");
});

// ---------------------------------------------------------------------------
// 8. Partner-reply mode behavior remains unchanged
// ---------------------------------------------------------------------------

test("8. Partner-reply mode behavior remains unchanged", () => {
  const partnerQuestion = makeTurn(
    "2:1",
    "speaker",
    "Would you like tea or coffee?",
  );

  assert.equal(assessResponseOpportunity(partnerQuestion, []).shouldEvaluate, true);

  const cfg = buildGeminiRequestConfig({
    mode: "reply",
    history: [],
    latestFinalUtterance: partnerQuestion,
  });
  assert.match(
    cfg.config.systemInstruction,
    /helping someone with speech difficulties participate in live conversation/i,
  );
  assert.match(cfg.contents, /Speaker \(latest final\): Would you like tea or coffee\?/);

  const rawReply = JSON.stringify({
    opportunity: { shouldSuggest: true, reason: "Partner asked a drink preference question." },
    context: {
      currentTopic: "Drink choice",
      summaryLine: "Partner offered tea or coffee.",
      discussionPoints: [],
    },
    candidates: [
      { text: "Tea, please.", intentLabel: "Choose tea", relevanceScore: 0.95 },
      { text: "Coffee, please.", intentLabel: "Choose coffee", relevanceScore: 0.93 },
      { text: "Just water, thanks.", intentLabel: "Decline both", relevanceScore: 0.85 },
    ],
  });

  const normalized = parseAndNormalizeGeminiSuggestionText(rawReply, "2:1", {
    mode: "reply",
    latestFinalUtterance: partnerQuestion,
  });
  assert.equal(normalized.mode, "reply");
  assert.equal(normalized.suggestions.length, 3);
  assert.equal(normalized.suggestions[0].text, "Tea, please.");
});
