import test from "node:test";
import assert from "node:assert/strict";
import type { TurnEvent } from "assemblyai/streaming";
import type { FinalizedUtterance } from "../src/types/transcription.ts";
import type {
  ContinuationAssemblyGroup,
  ConversationTurn,
  SpeakerRoleOverrides,
  SuggestionTargetTurn,
  UtteranceCaptureModes,
} from "../src/types/suggestions.ts";
import { extractTurnAcousticMetadata } from "../src/hooks/useSpeechTranscription.ts";
import {
  applySpeakerRoleOverride,
  createDraftGuard,
  parseSuggestionHttpResponse,
  type SuggestionViewSnapshot,
} from "../src/hooks/useResponseSuggestions.ts";
import {
  assessReconstructionOpportunity,
  assessResponseOpportunity,
  buildAllFinalTurns,
  buildEvaluationTurns,
  buildLiveConversationContext,
  mergeAcousticMetadata,
  reassessAfterRoleChange,
  stepContinuationBuffer,
  type ContinuationBuffer,
} from "../src/utils/transcriptProcessing.ts";
import {
  buildGeminiRequestConfig,
  deriveSoftWordCountBounds,
  evaluateCandidateAcousticFit,
  formatAcousticEvidenceForPrompt,
  formatConversationForPrompt,
  parseAndNormalizeGeminiSuggestionText,
} from "../server/suggestionService.ts";
import { validateSuggestionPayload } from "../server.ts";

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
// 1. Short utterances ("Want water." and "Pain left.")
// ---------------------------------------------------------------------------

test("Scenario 1 & 2: short utterances Want water and Pain left stay eligible and fit soft duration bounds", () => {
  const wantWater = makeTurn("1:1", "user", "Want water.", {
    durationMs: 620,
    wordCount: 2,
    avgWordConfidence: 0.78,
    minWordConfidence: 0.72,
    endOfTurnConfidence: 0.91,
  });
  const painLeft = makeTurn("1:2", "user", "Pain left.", {
    durationMs: 600,
    wordCount: 2,
    avgWordConfidence: 0.76,
    minWordConfidence: 0.7,
    endOfTurnConfidence: 0.89,
  });

  assert.equal(assessReconstructionOpportunity(wantWater).shouldEvaluate, true);
  assert.equal(assessReconstructionOpportunity(painLeft).shouldEvaluate, true);

  const waterBounds = deriveSoftWordCountBounds(wantWater);
  assert.ok(waterBounds.softMaxWords >= 7);
  assert.equal(
    evaluateCandidateAcousticFit("I want water, please.", wantWater, waterBounds)
      .fitsSoftBounds,
    true,
  );

  const painBounds = deriveSoftWordCountBounds(painLeft);
  assert.equal(
    evaluateCandidateAcousticFit(
      "I have pain on my left side.",
      painLeft,
      painBounds,
    ).fitsSoftBounds,
    true,
  );
});

// ---------------------------------------------------------------------------
// 2. Fluent incorrect ASR ("All you want is to go home.") & honest evidence handling
// ---------------------------------------------------------------------------

test("Scenario 3: fluent ASR error surfaces real AssemblyAI word-confidence evidence and uncertainty without fabricating phoneme claims", () => {
  const turnEvent: Pick<
    TurnEvent,
    "transcript" | "words" | "end_of_turn_confidence"
  > = {
    transcript: "All you want is to go home.",
    end_of_turn_confidence: 0.88,
    words: [
      { text: "All", start: 100, end: 280, confidence: 0.42, word_is_final: true },
      { text: "you", start: 290, end: 430, confidence: 0.51, word_is_final: true },
      { text: "want", start: 450, end: 720, confidence: 0.94, word_is_final: true },
      { text: "is", start: 730, end: 840, confidence: 0.88, word_is_final: true },
      { text: "to", start: 850, end: 940, confidence: 0.95, word_is_final: true },
      { text: "go", start: 960, end: 1120, confidence: 0.97, word_is_final: true },
      { text: "home.", start: 1140, end: 1460, confidence: 0.98, word_is_final: true },
    ],
  };

  const extracted = extractTurnAcousticMetadata(turnEvent);
  assert.ok(extracted);
  assert.equal(extracted.durationMs, 1360);
  assert.equal(extracted.wordCount, 7);
  assert.equal(extracted.minWordConfidence, 0.42);
  assert.deepEqual(extracted.lowConfidenceWords, ["All", "you"]);

  const asrTurn = makeTurn("1:3", "user", "All you want is to go home.", extracted);

  // Server payload validator accepts extracted acousticMetadata cleanly
  const validated = validateSuggestionPayload({
    mode: "reconstruct",
    history: [],
    latestFinalUtterance: asrTurn,
  });
  assert.equal(validated.ok, true);

  // Prompt exposes genuine timing/word-confidence evidence to Gemini
  const prompt = formatConversationForPrompt([], asrTurn, undefined, null, "reconstruct");
  assert.match(prompt, /speech_duration=1\.36s \(1360ms\)/);
  assert.match(prompt, /min_word_confidence=0\.42/);
  assert.match(prompt, /low_confidence_words=\[All, you\]/);
  assert.match(prompt, /All\(0\.42\)/);

  // Even if model outputs a single candidate with "clear", low ASR word confidence forces uncertainty
  const rawModelReply = JSON.stringify({
    opportunity: { shouldSuggest: true, reason: "Possible pronoun/opener misrecognition." },
    context: {
      currentTopic: "Going home",
      summaryLine: "User appears to be expressing a desire to go home.",
      discussionPoints: [],
    },
    uncertaintyLevel: "clear",
    requiresClarification: false,
    candidates: [
      {
        text: "I want to go home.",
        candidateKind: "reconstruction",
        intentLabel: "Suggested reconstruction",
        relevanceScore: 0.84,
      },
      {
        text: "All you want is to go home.",
        candidateKind: "alternative",
        intentLabel: "Alternative interpretation",
        relevanceScore: 0.72,
      },
    ],
  });

  const normalized = parseAndNormalizeGeminiSuggestionText(rawModelReply, "1:3", {
    mode: "reconstruct",
    latestFinalUtterance: asrTurn,
  });
  assert.equal(normalized.uncertaintyLevel, "uncertain");
  assert.ok(normalized.uncertaintyReason);
  assert.equal(normalized.suggestions[0].text, "I want to go home.");
  assert.equal(normalized.suggestions[1].text, "All you want is to go home.");

  // When no acoustic metadata is provided, prompt honestly states unavailability
  const noMetaPrompt = formatAcousticEvidenceForPrompt(
    makeTurn("1:4", "user", "All you want is to go home."),
  );
  assert.match(noMetaPrompt, /per_word_confidence=unavailable/);
  assert.match(noMetaPrompt, /speech_duration=unavailable/);
});

// ---------------------------------------------------------------------------
// 3. Negation preservation
// ---------------------------------------------------------------------------

test("Scenario 4: preserves negation and rejects polarity-reversing reconstruction candidates", () => {
  const negatedTurn = makeTurn("1:1", "user", "I don't want to go.", {
    durationMs: 1150,
    wordCount: 5,
    avgWordConfidence: 0.89,
    minWordConfidence: 0.81,
  });

  assert.equal(
    evaluateCandidateAcousticFit("I want to go.", negatedTurn).preservesNegation,
    false,
  );
  assert.equal(
    evaluateCandidateAcousticFit("I do not want to go.", negatedTurn).preservesNegation,
    true,
  );

  // If Gemini returns both a polarity-reversing candidate and a negation-preserving one,
  // the polarity-reversing candidate is filtered out.
  const rawMixed = JSON.stringify({
    opportunity: { shouldSuggest: true, reason: "Negated request." },
    context: { currentTopic: "Leaving", summaryLine: "User spoke.", discussionPoints: [] },
    uncertaintyLevel: "clear",
    requiresClarification: false,
    candidates: [
      {
        text: "I want to go.",
        candidateKind: "reconstruction",
        intentLabel: "Suggested reconstruction",
        relevanceScore: 0.95,
      },
      {
        text: "I don't want to go.",
        candidateKind: "alternative",
        intentLabel: "Alternative interpretation",
        relevanceScore: 0.88,
      },
    ],
  });

  const result = parseAndNormalizeGeminiSuggestionText(rawMixed, "1:1", {
    mode: "reconstruct",
    latestFinalUtterance: negatedTurn,
  });
  assert.equal(result.suggestions.length, 1);
  assert.equal(result.suggestions[0].text, "I don't want to go.");

  // If ONLY polarity-reversing candidates came back, trigger clarification instead of reversing meaning
  const rawOnlyReversed = JSON.stringify({
    opportunity: { shouldSuggest: true, reason: "Negated request." },
    context: { currentTopic: "Leaving", summaryLine: "User spoke.", discussionPoints: [] },
    uncertaintyLevel: "clear",
    requiresClarification: false,
    candidates: [
      {
        text: "I want to go.",
        candidateKind: "reconstruction",
        intentLabel: "Suggested reconstruction",
        relevanceScore: 0.92,
      },
    ],
  });
  const forcedClarify = parseAndNormalizeGeminiSuggestionText(rawOnlyReversed, "1:1", {
    mode: "reconstruct",
    latestFinalUtterance: negatedTurn,
  });
  assert.equal(forcedClarify.suggestions.length, 0);
  assert.equal(forcedClarify.requiresClarification, true);
  assert.equal(forcedClarify.uncertaintyLevel, "uncertain");
});

// ---------------------------------------------------------------------------
// 4. Complete user utterances must NOT be auto-classified as partner speech
// ---------------------------------------------------------------------------

test("Scenario 5: complete sentences in reconstruct mode default to user even before utteranceModes catches up", () => {
  const sentences: FinalizedUtterance[] = [
    {
      id: "1:0",
      turnOrder: 0,
      text: "Would you like tea or coffee?",
      timestamp: "12:00:01",
    },
    {
      id: "1:1",
      turnOrder: 1,
      text: "When I got home, I felt sick.",
      timestamp: "12:00:05",
    },
    {
      id: "1:2",
      turnOrder: 2,
      text: "All you want is to go home.",
      timestamp: "12:00:09",
    },
  ];

  // Even when utteranceModes map is empty (first-render timing), defaultMode="reconstruct" keeps all 3 as "user"
  const turns = buildAllFinalTurns(
    sentences,
    [],
    {},
    {},
    undefined,
    "reconstruct",
  );
  assert.deepEqual(
    turns.map((t) => t.role),
    ["user", "user", "user"],
  );

  const liveCtx = buildLiveConversationContext(
    sentences,
    [],
    "",
    {},
    {},
    undefined,
    "reconstruct",
  );
  assert.deepEqual(
    liveCtx.turns.map((t) => t.role),
    ["user", "user", "user"],
  );

  for (const turn of turns) {
    const assessment = assessReconstructionOpportunity(turn);
    assert.equal(
      assessment.shouldEvaluate,
      true,
      `Expected complete sentence "${turn.text}" to evaluate in reconstruct mode`,
    );
  }
});

// ---------------------------------------------------------------------------
// 5. Partner utterance handling
// ---------------------------------------------------------------------------

test("Scenario 6: partner utterances in reply mode or marked manually as partner behave as partner speech", () => {
  const partnerUtterance: FinalizedUtterance = {
    id: "1:1",
    turnOrder: 1,
    text: "Would you like tea or coffee?",
    timestamp: "12:00:01",
  };
  const modes: UtteranceCaptureModes = { "1:1": "reply" };
  const turnsInReply = buildAllFinalTurns([partnerUtterance], [], {}, modes);
  assert.equal(turnsInReply[0].role, "speaker");
  assert.equal(assessResponseOpportunity(turnsInReply[0], []).shouldEvaluate, true);
  assert.equal(assessReconstructionOpportunity(turnsInReply[0]).shouldEvaluate, false);

  // Manual override from user -> partner in reconstruct mode
  const view: SuggestionViewSnapshot = {
    status: "ready",
    targetTurn: {
      turnKey: "1:1",
      turnNumber: 1,
      text: partnerUtterance.text,
      timestamp: partnerUtterance.timestamp,
    },
    suggestionsTurn: {
      turnKey: "1:1",
      turnNumber: 1,
      text: partnerUtterance.text,
      timestamp: partnerUtterance.timestamp,
    },
    suggestions: [
      {
        id: "1:1:cand:1",
        rank: 1,
        text: "Would you like tea or coffee?",
        candidateKind: "reconstruction",
        relevanceScore: 0.9,
      },
    ],
    opportunityReason: "Clear.",
    error: null,
    selectedResponse: null,
    selectedDraftTargetTurn: null,
  };

  const override = applySpeakerRoleOverride({
    utterance: partnerUtterance,
    utterances: [partnerUtterance],
    userTurns: [],
    roleOverrides: {},
    utteranceModes: {},
    activeMode: "reconstruct",
    contextSummary: null,
    view,
    activeRequestTurnKey: null,
  });
  assert.equal(override.nextRole, "speaker");
  assert.equal(override.shouldCancelActiveRequest, true);
  assert.equal(override.nextView.status, "no_opportunity");
});

// ---------------------------------------------------------------------------
// 6. Low-confidence / ambiguous utterance triggers clarification
// ---------------------------------------------------------------------------

test("Scenario 7: degraded low-confidence utterance triggers non-selectable clarification prompt", () => {
  const noisyTurn = makeTurn("1:5", "user", "Buh tuh muh.", {
    durationMs: 900,
    wordCount: 3,
    avgWordConfidence: 0.31,
    minWordConfidence: 0.22,
    lowConfidenceWords: ["Buh", "tuh", "muh."],
  });

  const rawClarify = JSON.stringify({
    opportunity: { shouldSuggest: true, reason: "Speech too degraded to reconstruct reliably." },
    context: {
      currentTopic: "Unclear utterance",
      summaryLine: "Speech recognition confidence was too low.",
      discussionPoints: [],
    },
    uncertaintyLevel: "uncertain",
    uncertaintyReason: "Average word confidence was 0.31 with no clear match.",
    requiresClarification: true,
    clarificationPrompt: "Could you repeat that slowly or say one key word?",
    candidates: [
      {
        text: "Could you repeat that slowly?",
        candidateKind: "clarification",
        intentLabel: "Clarification",
        relevanceScore: 0.9,
      },
    ],
  });

  const parsed = parseAndNormalizeGeminiSuggestionText(rawClarify, "1:5", {
    mode: "reconstruct",
    latestFinalUtterance: noisyTurn,
  });
  assert.equal(parsed.suggestions.length, 0);
  assert.equal(parsed.requiresClarification, true);
  assert.equal(parsed.uncertaintyLevel, "uncertain");
  assert.equal(
    parsed.clarificationPrompt,
    "Could you repeat that slowly or say one key word?",
  );

  const httpParsed = parseSuggestionHttpResponse(
    200,
    true,
    "application/json",
    JSON.stringify(parsed),
  );
  assert.equal(httpParsed.kind, "ready");
  if (httpParsed.kind === "ready") {
    assert.equal(httpParsed.suggestions.length, 0);
    assert.equal(httpParsed.requiresClarification, true);
  }
});

// ---------------------------------------------------------------------------
// 7. Soft candidate length constraints (without rigid equality)
// ---------------------------------------------------------------------------

test("Scenario 8: enforces soft length constraints without rigid word-count equality", () => {
  const shortTurn = makeTurn("1:6", "user", "Want water.", {
    durationMs: 700,
    wordCount: 2,
    avgWordConfidence: 0.85,
    minWordConfidence: 0.82,
  });

  const rawCandidates = JSON.stringify({
    opportunity: { shouldSuggest: true, reason: "Short request." },
    context: { currentTopic: "Drinks", summaryLine: "User requested water.", discussionPoints: [] },
    uncertaintyLevel: "clear",
    requiresClarification: false,
    candidates: [
      {
        text: "I would really like to go to the kitchen right now and pour myself a tall cold glass of water because my throat hurts. Also please check on my appointment tomorrow morning. Thank you very much.",
        candidateKind: "reconstruction",
        intentLabel: "Suggested reconstruction",
        relevanceScore: 0.95,
      },
      {
        text: "I want water, please.",
        candidateKind: "alternative",
        intentLabel: "Alternative interpretation",
        relevanceScore: 0.88,
      },
    ],
  });

  const result = parseAndNormalizeGeminiSuggestionText(rawCandidates, "1:6", {
    mode: "reconstruct",
    latestFinalUtterance: shortTurn,
  });

  // Runaway multi-sentence expansion is rejected; concise morphological expansion ("I want water, please.") survives!
  assert.equal(result.suggestions.length, 1);
  assert.equal(result.suggestions[0].text, "I want water, please.");
  assert.equal(result.suggestions[0].candidateKind, "reconstruction");

  const cfg = buildGeminiRequestConfig({
    mode: "reconstruct",
    history: [],
    latestFinalUtterance: shortTurn,
  });
  assert.match(cfg.config.systemInstruction, /soft_word_range/i);
  assert.match(cfg.contents, /soft_word_range=1-8/);
});

// ---------------------------------------------------------------------------
// 8. Confirmation without mutating raw ASR transcript
// ---------------------------------------------------------------------------

test("Scenario 9: confirmation preserves immutable raw ASR record and replaces raw ASR in evaluation history", () => {
  const rawUtterances: FinalizedUtterance[] = [
    {
      id: "1:1",
      turnOrder: 1,
      text: "Wanter peas",
      timestamp: "12:00:01",
      acousticMetadata: {
        durationMs: 750,
        wordCount: 2,
        avgWordConfidence: 0.58,
        minWordConfidence: 0.52,
      },
    },
  ];
  const target: SuggestionTargetTurn = {
    turnKey: "1:1",
    turnNumber: 1,
    text: "Wanter peas",
    timestamp: "12:00:01",
  };
  const guard = createDraftGuard();
  guard.stage("1:1:cand:1", "Water, please.", target);
  const confirmed = guard.consumeForConfirmation("1:1", "12:00:03");
  assert.ok(confirmed);

  const turns = buildAllFinalTurns(
    rawUtterances,
    [confirmed],
    {},
    { "1:1": "reconstruct" },
    new Set(["1:1"]),
    "reconstruct",
  );
  assert.equal(rawUtterances[0].text, "Wanter peas");
  assert.equal(turns.length, 1);
  assert.equal(turns[0].role, "user");
  assert.equal(turns[0].text, "Water, please.");
});

// ---------------------------------------------------------------------------
// 9. Continuation buffering keeps user attribution, aggregates acoustic metadata,
//    and prevents same-turn self-merge on formatted re-emissions
// ---------------------------------------------------------------------------

test("Scenario 10: continuation buffering preserves user role, merges acoustic metadata, and prevents formatted self-merge", () => {
  const t1 = makeTurn("1:0", "user", "When I got home", {
    durationMs: 900,
    wordCount: 4,
    avgWordConfidence: 0.82,
    minWordConfidence: 0.71,
    lowConfidenceWords: ["got"],
    words: [
      { text: "When", startMs: 100, endMs: 280, confidence: 0.9 },
      { text: "I", startMs: 290, endMs: 360, confidence: 0.88 },
      { text: "got", startMs: 380, endMs: 620, confidence: 0.71 },
      { text: "home", startMs: 640, endMs: 1000, confidence: 0.8 },
    ],
  });
  const t2 = makeTurn("1:1", "user", "I felt sick.", {
    durationMs: 700,
    wordCount: 3,
    avgWordConfidence: 0.86,
    minWordConfidence: 0.74,
    endOfTurnConfidence: 0.93,
    lowConfidenceWords: ["sick."],
    words: [
      { text: "I", startMs: 1300, endMs: 1420, confidence: 0.92 },
      { text: "felt", startMs: 1440, endMs: 1700, confidence: 0.92 },
      { text: "sick.", startMs: 1720, endMs: 2000, confidence: 0.74 },
    ],
  });

  // Same-turn formatted re-emission must NEVER merge with itself
  const formattedT1: ConversationTurn = { ...t1, text: "When I got home," };
  const s1 = stepContinuationBuffer({
    buffer: null,
    recentUnit: null,
    nextTurn: t1,
    nowMs: 1000,
    mode: "reconstruct",
  });
  assert.equal(s1.kind, "hold");

  const buf: ContinuationBuffer = s1.buffer;
  const selfUpdateCheck = stepContinuationBuffer({
    buffer: buf,
    recentUnit: null,
    nextTurn: formattedT1,
    nowMs: 1100,
    mode: "reconstruct",
  });
  // Does not concatenate t1 + formattedT1 into one duplicate string
  assert.notEqual(
    selfUpdateCheck.kind === "flush_now" && selfUpdateCheck.turnsToEvaluate.length,
    2,
  );

  // Merging t1 + t2 keeps role "user" and aggregates acoustic metadata
  const s2 = stepContinuationBuffer({
    buffer: buf,
    recentUnit: null,
    nextTurn: t2,
    nowMs: 1350,
    mode: "reconstruct",
  });
  assert.equal(s2.kind, "flush_now");

  const groups: ContinuationAssemblyGroup[] = [
    {
      targetTurnKey: "1:1",
      contributingTurnKeys: ["1:0", "1:1"],
      role: "user",
    },
  ];
  const evalTurns = buildEvaluationTurns([t1, t2], groups);
  assert.equal(evalTurns.length, 1);
  assert.equal(evalTurns[0].role, "user");
  assert.equal(evalTurns[0].text, "When I got home I felt sick.");
  assert.equal(evalTurns[0].acousticMetadata?.wordCount, 7);
  assert.equal(evalTurns[0].acousticMetadata?.durationMs, 1900);
  assert.equal(evalTurns[0].acousticMetadata?.minWordConfidence, 0.71);
  assert.deepEqual(evalTurns[0].acousticMetadata?.lowConfidenceWords, [
    "got",
    "sick.",
  ]);

  // Direct merge helper matches as well
  const mergedMeta = mergeAcousticMetadata([t1, t2]);
  assert.equal(mergedMeta?.durationMs, 1900);

  // Reassessing after marking one fragment as partner keeps logic consistent
  const partnerBreak = reassessAfterRoleChange(
    [t1, { ...t2, role: "speaker" }],
    "1:1",
    "reconstruct",
  );
  assert.equal(partnerBreak.action, "no_opportunity");
});
