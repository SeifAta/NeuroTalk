import test from "node:test";
import assert from "node:assert/strict";
import type { ConversationTurn } from "../src/types/suggestions.ts";
import type { UtteranceAcousticMetadata } from "../src/types/transcription.ts";
import {
  buildGeminiRequestConfig,
  evaluateCandidateAcousticFit,
  formatAcousticEvidenceForPrompt,
  parseAndNormalizeGeminiSuggestionText,
} from "../server/suggestionService.ts";
import { assessReconstructionOpportunity } from "../src/utils/transcriptProcessing.ts";

function makeTurn(
  turnKey: string,
  role: "speaker" | "user",
  text: string,
  acousticMetadata?: UtteranceAcousticMetadata,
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
// 1. Correct, high-confidence ASR sentence should remain unchanged
// ---------------------------------------------------------------------------

test("1. High-confidence intelligible ASR sentence remains unchanged and outranks fluent paraphrases", () => {
  const reliableTurn = makeTurn("1:1", "user", "I need my medicine now.", {
    durationMs: 1280,
    wordCount: 5,
    avgWordConfidence: 0.93,
    minWordConfidence: 0.89,
    endOfTurnConfidence: 0.94,
    words: [
      { text: "I", startMs: 100, endMs: 220, confidence: 0.96 },
      { text: "need", startMs: 240, endMs: 460, confidence: 0.94 },
      { text: "my", startMs: 480, endMs: 620, confidence: 0.93 },
      { text: "medicine", startMs: 650, endMs: 1080, confidence: 0.89 },
      { text: "now.", startMs: 1100, endMs: 1380, confidence: 0.93 },
    ],
  });

  const verbatimFit = evaluateCandidateAcousticFit(
    "I need my medicine now.",
    reliableTurn,
  );
  const paraphraseFit = evaluateCandidateAcousticFit(
    "Could someone please bring my pills right away?",
    reliableTurn,
  );

  assert.equal(verbatimFit.reliableAnchorCount, 5);
  assert.equal(verbatimFit.retainedReliableAnchorCount, 5);
  assert.equal(verbatimFit.reliableAnchorRetention, 1);
  assert.equal(verbatimFit.acousticCompatibilityScore, 1);

  assert.ok(paraphraseFit.reliableAnchorRetention < 0.5);
  assert.ok(
    verbatimFit.acousticCompatibilityScore >
      paraphraseFit.acousticCompatibilityScore,
  );

  // Even if Gemini offers a single clear candidate (no padding), normalization preserves it unchanged
  const rawClear = JSON.stringify({
    opportunity: { shouldSuggest: true, reason: "Clear high-confidence request." },
    context: {
      currentTopic: "Medicine request",
      summaryLine: "User asked for their medicine now.",
      discussionPoints: [],
    },
    uncertaintyLevel: "clear",
    requiresClarification: false,
    candidates: [
      {
        text: "I need my medicine now.",
        candidateKind: "reconstruction",
        intentLabel: "Suggested reconstruction",
        relevanceScore: 0.94,
      },
    ],
  });

  const normalizedClear = parseAndNormalizeGeminiSuggestionText(rawClear, "1:1", {
    mode: "reconstruct",
    latestFinalUtterance: reliableTurn,
  });
  assert.equal(normalizedClear.suggestions.length, 1);
  assert.equal(normalizedClear.suggestions[0].text, "I need my medicine now.");
  assert.equal(normalizedClear.uncertaintyLevel, "clear");
  assert.equal(normalizedClear.requiresClarification, false);

  // Prompt guides model to keep reliable wording unchanged and not pad to 3
  const cfg = buildGeminiRequestConfig({
    mode: "reconstruct",
    history: [],
    latestFinalUtterance: reliableTurn,
  });
  assert.match(cfg.config.systemInstruction, /uncalibrated relative cue/i);
  assert.match(
    cfg.config.systemInstruction,
    /NEVER generate paraphrase alternatives merely to pad to 3 candidates/i,
  );
  assert.match(
    cfg.contents,
    /ASR word reliability \(uncalibrated cue\): reliable=\[I, need, my, medicine, now\.\] \| uncertain=\[none\]/,
  );
});

// ---------------------------------------------------------------------------
// 2. Low-confidence word in an otherwise reliable sentence allows localized correction
// ---------------------------------------------------------------------------

test("2. Low-confidence word in an otherwise reliable fluent sentence allows localized correction while preserving reliable words", () => {
  const fluentErrorTurn = makeTurn("1:2", "user", "I need my lettuce now.", {
    durationMs: 1450,
    wordCount: 5,
    avgWordConfidence: 0.82,
    minWordConfidence: 0.38,
    endOfTurnConfidence: 0.9,
    lowConfidenceWords: ["lettuce"],
    words: [
      { text: "I", startMs: 100, endMs: 210, confidence: 0.95 },
      { text: "need", startMs: 230, endMs: 450, confidence: 0.93 },
      { text: "my", startMs: 470, endMs: 610, confidence: 0.94 },
      { text: "lettuce", startMs: 990, endMs: 1210, confidence: 0.38 },
      { text: "now.", startMs: 1230, endMs: 1550, confidence: 0.92 },
    ],
  });

  // Prompt surfaces reliable vs uncertain words AND the notable pause before the uncertain word
  const evidenceBlock = formatAcousticEvidenceForPrompt(fluentErrorTurn);
  assert.match(
    evidenceBlock,
    /ASR word reliability \(uncalibrated cue\): reliable=\[I, need, my, now\.\] \| uncertain=\[lettuce\(0\.38\)\]/,
  );
  assert.match(
    evidenceBlock,
    /Intra-utterance pauses \(>=350ms\): my->lettuce:380ms/,
  );

  // Localized replacement of ONLY the low-confidence word ("lettuce" -> "medicine") retains 4/4 reliable anchors
  const localizedFit = evaluateCandidateAcousticFit(
    "I need my medicine now.",
    fluentErrorTurn,
  );
  assert.equal(localizedFit.reliableAnchorCount, 4);
  assert.equal(localizedFit.retainedReliableAnchorCount, 4);
  assert.equal(localizedFit.reliableAnchorRetention, 1);
  assert.equal(localizedFit.acousticCompatibilityScore, 1);

  // Full-sentence rewrite that drops reliable anchors ("I", "need", "now") is penalized
  const rewriteFit = evaluateCandidateAcousticFit(
    "Please bring a fresh salad right away.",
    fluentErrorTurn,
  );
  assert.ok(rewriteFit.reliableAnchorRetention < 0.5);
  assert.ok(
    localizedFit.acousticCompatibilityScore >
      rewriteFit.acousticCompatibilityScore,
  );

  // Uncertainty remains marked because minWordConfidence < 0.6
  const raw = JSON.stringify({
    opportunity: { shouldSuggest: true, reason: "Low-confidence word reconsidered." },
    context: {
      currentTopic: "Medication",
      summaryLine: "User may be asking for medicine.",
      discussionPoints: [],
    },
    uncertaintyLevel: "clear",
    requiresClarification: false,
    candidates: [
      {
        text: "I need my medicine now.",
        candidateKind: "reconstruction",
        intentLabel: "Suggested reconstruction",
        relevanceScore: 0.87,
      },
      {
        text: "I need my lettuce now.",
        candidateKind: "alternative",
        intentLabel: "Alternative interpretation",
        relevanceScore: 0.72,
      },
    ],
  });
  const parsed = parseAndNormalizeGeminiSuggestionText(raw, "1:2", {
    mode: "reconstruct",
    latestFinalUtterance: fluentErrorTurn,
  });
  assert.equal(parsed.uncertaintyLevel, "uncertain");
  assert.equal(parsed.suggestions[0].text, "I need my medicine now.");
});

// ---------------------------------------------------------------------------
// 3. Context resolves a genuinely ambiguous word without overriding strong ASR evidence
// ---------------------------------------------------------------------------

test("3. Context resolves ambiguous low-confidence word but does not override strong high-confidence ASR evidence", () => {
  const partnerPrompt = makeTurn(
    "1:0",
    "speaker",
    "Would you like tea or coffee?",
    undefined,
    "12:00:00",
  );

  // 3a: Genuine ambiguity on low-confidence word ("key." 0.41) resolved locally via context ("tea.")
  const ambiguousLowConfTurn = makeTurn(
    "1:1",
    "user",
    "I want key.",
    {
      durationMs: 920,
      wordCount: 3,
      avgWordConfidence: 0.75,
      minWordConfidence: 0.41,
      lowConfidenceWords: ["key."],
      words: [
        { text: "I", startMs: 100, endMs: 240, confidence: 0.94 },
        { text: "want", startMs: 260, endMs: 560, confidence: 0.91 },
        { text: "key.", startMs: 580, endMs: 1020, confidence: 0.41 },
      ],
    },
    "12:00:04",
  );

  const resolvedContextFit = evaluateCandidateAcousticFit(
    "I want tea.",
    ambiguousLowConfTurn,
  );
  assert.equal(resolvedContextFit.reliableAnchorCount, 2);
  assert.equal(resolvedContextFit.retainedReliableAnchorCount, 2);
  assert.equal(resolvedContextFit.acousticCompatibilityScore, 1);

  const cfgAmbiguous = buildGeminiRequestConfig({
    mode: "reconstruct",
    history: [partnerPrompt],
    latestFinalUtterance: ambiguousLowConfTurn,
  });
  assert.match(
    cfgAmbiguous.config.systemInstruction,
    /Use conversational context ONLY to resolve genuinely ambiguous or low-confidence words/i,
  );

  // 3b: Strong high-confidence ASR evidence ("I want water.") must beat context-overriding "I want tea."
  const strongWaterTurn = makeTurn(
    "1:2",
    "user",
    "I want water.",
    {
      durationMs: 950,
      wordCount: 3,
      avgWordConfidence: 0.92,
      minWordConfidence: 0.91,
      words: [
        { text: "I", startMs: 100, endMs: 240, confidence: 0.94 },
        { text: "want", startMs: 260, endMs: 550, confidence: 0.92 },
        { text: "water.", startMs: 570, endMs: 1050, confidence: 0.91 },
      ],
    },
    "12:00:05",
  );

  const rawContextOverrideAttempt = JSON.stringify({
    opportunity: { shouldSuggest: true, reason: "Drink choice." },
    context: {
      currentTopic: "Drinks",
      summaryLine: "Partner offered tea or coffee; user asked for water.",
      discussionPoints: [],
    },
    uncertaintyLevel: "clear",
    requiresClarification: false,
    candidates: [
      {
        text: "I want tea.",
        candidateKind: "reconstruction",
        intentLabel: "Suggested reconstruction",
        relevanceScore: 0.9,
      },
      {
        text: "I want water.",
        candidateKind: "alternative",
        intentLabel: "Alternative interpretation",
        relevanceScore: 0.82,
      },
    ],
  });

  const ranked = parseAndNormalizeGeminiSuggestionText(
    rawContextOverrideAttempt,
    "1:2",
    {
      mode: "reconstruct",
      latestFinalUtterance: strongWaterTurn,
    },
  );
  assert.equal(ranked.suggestions[0].text, "I want water.");
  assert.equal(ranked.suggestions[0].candidateKind, "reconstruction");
});

// ---------------------------------------------------------------------------
// 4. Negation must not be reversed (in either direction on reliable ASR)
// ---------------------------------------------------------------------------

test("4. Negation is preserved and ungrounded polarity reversal in either direction is rejected", () => {
  const negatedTurn = makeTurn("1:1", "user", "I don't want medicine.", {
    durationMs: 1120,
    wordCount: 4,
    avgWordConfidence: 0.9,
    minWordConfidence: 0.86,
    words: [
      { text: "I", startMs: 100, endMs: 200, confidence: 0.94 },
      { text: "don't", startMs: 220, endMs: 480, confidence: 0.88 },
      { text: "want", startMs: 500, endMs: 740, confidence: 0.92 },
      { text: "medicine.", startMs: 760, endMs: 1220, confidence: 0.86 },
    ],
  });

  // Expanding contraction "don't" -> "do not" retains all reliable anchors and preserves negation
  const expandedNegFit = evaluateCandidateAcousticFit(
    "I do not want medicine.",
    negatedTurn,
  );
  assert.equal(expandedNegFit.preservesNegation, true);
  assert.equal(expandedNegFit.reliableAnchorRetention, 1);

  const droppedNegFit = evaluateCandidateAcousticFit(
    "I want medicine.",
    negatedTurn,
  );
  assert.equal(droppedNegFit.preservesNegation, false);

  // Positive high-confidence ASR must also reject ungrounded inserted negation
  const positiveTurn = makeTurn("1:2", "user", "I want to go home.", {
    durationMs: 1100,
    wordCount: 5,
    avgWordConfidence: 0.91,
    minWordConfidence: 0.87,
    words: [
      { text: "I", startMs: 100, endMs: 200, confidence: 0.95 },
      { text: "want", startMs: 220, endMs: 450, confidence: 0.91 },
      { text: "to", startMs: 470, endMs: 590, confidence: 0.9 },
      { text: "go", startMs: 610, endMs: 820, confidence: 0.92 },
      { text: "home.", startMs: 840, endMs: 1200, confidence: 0.87 },
    ],
  });

  assert.equal(
    evaluateCandidateAcousticFit("I don't want to go home.", positiveTurn)
      .preservesNegation,
    false,
  );

  const rawInsertedNegation = JSON.stringify({
    opportunity: { shouldSuggest: true, reason: "Destination statement." },
    context: {
      currentTopic: "Going home",
      summaryLine: "User spoke.",
      discussionPoints: [],
    },
    uncertaintyLevel: "clear",
    requiresClarification: false,
    candidates: [
      {
        text: "I don't want to go home.",
        candidateKind: "reconstruction",
        intentLabel: "Suggested reconstruction",
        relevanceScore: 0.94,
      },
      {
        text: "I want to go home.",
        candidateKind: "alternative",
        intentLabel: "Alternative interpretation",
        relevanceScore: 0.84,
      },
    ],
  });

  const normalized = parseAndNormalizeGeminiSuggestionText(
    rawInsertedNegation,
    "1:2",
    {
      mode: "reconstruct",
      latestFinalUtterance: positiveTurn,
    },
  );
  assert.equal(normalized.suggestions.length, 1);
  assert.equal(normalized.suggestions[0].text, "I want to go home.");
});

// ---------------------------------------------------------------------------
// 5. Fluent but unsupported alternative must not outrank evidence-supported correction
// ---------------------------------------------------------------------------

test("5. Fluent unsupported paraphrase does not outrank an evidence-supported localized correction", () => {
  const turn = makeTurn("1:3", "user", "Call my niece please.", {
    durationMs: 1180,
    wordCount: 4,
    avgWordConfidence: 0.79,
    minWordConfidence: 0.42,
    lowConfidenceWords: ["niece"],
    words: [
      { text: "Call", startMs: 100, endMs: 320, confidence: 0.93 },
      { text: "my", startMs: 340, endMs: 500, confidence: 0.91 },
      { text: "niece", startMs: 530, endMs: 840, confidence: 0.42 },
      { text: "please.", startMs: 860, endMs: 1280, confidence: 0.9 },
    ],
  });

  const raw = JSON.stringify({
    opportunity: { shouldSuggest: true, reason: "Possible misrecognition on 'niece'." },
    context: {
      currentTopic: "Calling nurse",
      summaryLine: "User appears to be requesting assistance.",
      discussionPoints: [],
    },
    uncertaintyLevel: "uncertain",
    requiresClarification: false,
    candidates: [
      {
        text: "Could someone ask the medical staff to come check on me right now?",
        candidateKind: "reconstruction",
        intentLabel: "Suggested reconstruction",
        relevanceScore: 0.95,
      },
      {
        text: "Call my nurse, please.",
        candidateKind: "alternative",
        intentLabel: "Alternative interpretation",
        relevanceScore: 0.83,
      },
    ],
  });

  const normalized = parseAndNormalizeGeminiSuggestionText(raw, "1:3", {
    mode: "reconstruct",
    latestFinalUtterance: turn,
  });

  assert.equal(normalized.suggestions[0].text, "Call my nurse, please.");
  assert.equal(normalized.suggestions[0].candidateKind, "reconstruction");
  assert.ok(
    normalized.suggestions[0].relevanceScore >
      normalized.suggestions[1].relevanceScore,
    "Evidence-supported localized correction must outrank fluent unsupported paraphrase",
  );
});

// ---------------------------------------------------------------------------
// 6. Incomplete utterances should still trigger clarification
// ---------------------------------------------------------------------------

test("6. Incomplete utterances and severely degraded turns still trigger clarification", () => {
  const danglingTurn = makeTurn("1:4", "user", "I want to go to", {
    durationMs: 920,
    wordCount: 5,
    avgWordConfidence: 0.87,
    minWordConfidence: 0.81,
    words: [
      { text: "I", startMs: 100, endMs: 200, confidence: 0.92 },
      { text: "want", startMs: 220, endMs: 420, confidence: 0.9 },
      { text: "to", startMs: 440, endMs: 550, confidence: 0.87 },
      { text: "go", startMs: 570, endMs: 760, confidence: 0.85 },
      { text: "to", startMs: 780, endMs: 1020, confidence: 0.81 },
    ],
  });

  const rawClarify = JSON.stringify({
    opportunity: { shouldSuggest: true, reason: "Utterance cut off before destination." },
    context: {
      currentTopic: "Incomplete destination",
      summaryLine: "User stopped after 'I want to go to'.",
      discussionPoints: [],
    },
    uncertaintyLevel: "uncertain",
    requiresClarification: true,
    clarificationPrompt: "Where would you like to go?",
    candidates: [],
  });

  const result = parseAndNormalizeGeminiSuggestionText(rawClarify, "1:4", {
    mode: "reconstruct",
    latestFinalUtterance: danglingTurn,
  });
  assert.equal(result.requiresClarification, true);
  assert.equal(result.uncertaintyLevel, "uncertain");
  assert.equal(result.suggestions.length, 0);
  assert.equal(result.clarificationPrompt, "Where would you like to go?");
});

// ---------------------------------------------------------------------------
// 7. Existing short meaningful phrases continue to work
// ---------------------------------------------------------------------------

test("7. Short meaningful telegraphic phrases remain eligible and keep minimal repair ranked first", () => {
  const shortPhrases: Array<{
    turn: ConversationTurn;
    minimal: string;
    bloated: string;
  }> = [
    {
      turn: makeTurn("1:5", "user", "Want water.", {
        durationMs: 650,
        wordCount: 2,
        avgWordConfidence: 0.86,
        minWordConfidence: 0.83,
        words: [
          { text: "Want", startMs: 100, endMs: 360, confidence: 0.83 },
          { text: "water.", startMs: 380, endMs: 750, confidence: 0.89 },
        ],
      }),
      minimal: "I want water.",
      bloated: "I would really love a nice glass of cold water, please.",
    },
    {
      turn: makeTurn("1:6", "user", "Pain left.", {
        durationMs: 620,
        wordCount: 2,
        avgWordConfidence: 0.82,
        minWordConfidence: 0.78,
        words: [
          { text: "Pain", startMs: 100, endMs: 360, confidence: 0.85 },
          { text: "left.", startMs: 380, endMs: 720, confidence: 0.78 },
        ],
      }),
      minimal: "I have pain on my left side.",
      bloated: "My whole body has been feeling quite uncomfortable today.",
    },
    {
      turn: makeTurn("1:7", "user", "Water please", {
        durationMs: 600,
        wordCount: 2,
        avgWordConfidence: 0.88,
        minWordConfidence: 0.85,
        words: [
          { text: "Water", startMs: 100, endMs: 360, confidence: 0.91 },
          { text: "please", startMs: 380, endMs: 700, confidence: 0.85 },
        ],
      }),
      minimal: "Water, please.",
      bloated: "Could you bring me something refreshing to drink?",
    },
  ];

  for (const item of shortPhrases) {
    assert.equal(assessReconstructionOpportunity(item.turn).shouldEvaluate, true);

    const minimalFit = evaluateCandidateAcousticFit(item.minimal, item.turn);
    const bloatedFit = evaluateCandidateAcousticFit(item.bloated, item.turn);
    assert.equal(minimalFit.fitsSoftBounds, true);
    assert.equal(minimalFit.reliableAnchorRetention, 1);
    assert.ok(
      minimalFit.acousticCompatibilityScore >
        bloatedFit.acousticCompatibilityScore,
    );

    const raw = JSON.stringify({
      opportunity: { shouldSuggest: true, reason: "Short meaningful phrase." },
      context: {
        currentTopic: "Short request",
        summaryLine: "User spoke a short phrase.",
        discussionPoints: [],
      },
      uncertaintyLevel: "clear",
      requiresClarification: false,
      candidates: [
        {
          text: item.bloated,
          candidateKind: "reconstruction",
          intentLabel: "Suggested reconstruction",
          relevanceScore: 0.93,
        },
        {
          text: item.minimal,
          candidateKind: "alternative",
          intentLabel: "Alternative interpretation",
          relevanceScore: 0.85,
        },
      ],
    });

    const parsed = parseAndNormalizeGeminiSuggestionText(raw, item.turn.turnKey, {
      mode: "reconstruct",
      latestFinalUtterance: item.turn,
    });
    assert.equal(parsed.suggestions[0].text, item.minimal);
    assert.equal(parsed.suggestions[0].candidateKind, "reconstruction");
  }
});
