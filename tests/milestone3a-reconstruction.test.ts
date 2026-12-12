import test from "node:test";
import assert from "node:assert/strict";
import type { FinalizedUtterance } from "../src/types/transcription.ts";
import type {
  ContinuationAssemblyGroup,
  ConversationContextSummary,
  ConversationTurn,
  ReconstructedTurnReplacements,
  SpeakerRoleOverrides,
  SuggestionTargetTurn,
  UtteranceCaptureModes,
} from "../src/types/suggestions.ts";
import {
  buildGeminiRequestConfig,
  formatConversationForPrompt,
  parseAndNormalizeGeminiSuggestionText,
  SuggestionServiceError,
} from "../server/suggestionService.ts";
import {
  assessReconstructionOpportunity,
  assessResponseOpportunity,
  buildAllFinalTurns,
  buildEvaluationTurns,
  buildHistoryForSuggestionRequest,
  buildLiveConversationContext,
  reassessAfterRoleChange,
  stepContinuationBuffer,
  syncContextSummaryWithTurn,
  type ContinuationBuffer,
} from "../src/utils/transcriptProcessing.ts";
import {
  applySpeakerRoleOverride,
  createDraftGuard,
  parseSuggestionHttpResponse,
  resolveConfirmedDraftView,
  type SuggestionViewSnapshot,
} from "../src/hooks/useResponseSuggestions.ts";

function makeUtterance(
  id: string,
  turnOrder: number,
  text: string,
  timestamp = "12:00:01",
): FinalizedUtterance {
  return { id, turnOrder, text, timestamp };
}

function makeTurn(
  turnKey: string,
  role: "speaker" | "user",
  text: string,
  timestamp = "12:00:01",
): ConversationTurn {
  return { turnKey, role, text, timestamp, isFinal: true };
}

// ---------------------------------------------------------------------------
// 1. Mode separation
// ---------------------------------------------------------------------------

test("buildGeminiRequestConfig uses reconstruction prompt and schema only in reconstruct mode", () => {
  const latest = makeTurn("1:1", "user", "Wanter peas");

  const reconstructCfg = buildGeminiRequestConfig({
    mode: "reconstruct",
    history: [],
    latestFinalUtterance: latest,
  });
  assert.match(
    reconstructCfg.config.systemInstruction,
    /message-reconstruction engine/i,
  );
  assert.match(
    reconstructCfg.config.systemInstruction,
    /NEVER reverse negation/i,
  );
  assert.match(reconstructCfg.contents, /User ASR \(to reconstruct, unconfirmed\)/);
  assert.match(
    reconstructCfg.contents,
    /Reconstruct the intended message for the latest finalized User ASR turn/,
  );

  const replyCfg = buildGeminiRequestConfig({
    mode: "reply",
    history: [],
    latestFinalUtterance: makeTurn("1:2", "speaker", "Do you want water?"),
  });
  assert.match(
    replyCfg.config.systemInstruction,
    /helping someone with speech difficulties participate in live conversation/i,
  );
  assert.match(replyCfg.contents, /Speaker \(latest final\)/);

  // Omitted mode defaults to reply for API backward compatibility
  const defaultCfg = buildGeminiRequestConfig({
    history: [],
    latestFinalUtterance: makeTurn("1:3", "speaker", "How are you?"),
  });
  assert.match(defaultCfg.contents, /Evaluate the latest finalized speaker turn/);
});

test("formatConversationForPrompt distinguishes confirmed user turns and unconfirmed user ASR in reconstruct mode", () => {
  const prompt = formatConversationForPrompt(
    [
      makeTurn("1:1", "speaker", "Do you need anything?", "12:00:01"),
      makeTurn("user:1::after::1:1", "user", "Water, please.", "12:00:04"),
    ],
    makeTurn("1:2", "user", "My arm hurt left", "12:00:08"),
    "side",
    null,
    "reconstruct",
  );

  assert.match(prompt, /Partner \(final\): Do you need anything\?/);
  assert.match(prompt, /User \(confirmed\) \(final\): Water, please\./);
  assert.match(
    prompt,
    /User ASR \(to reconstruct, unconfirmed\) \(latest final\): My arm hurt left/,
  );
  assert.match(prompt, /\[Live partial — user continuing\]: side/);
});

// ---------------------------------------------------------------------------
// 2. Short utterances in reconstruct mode vs reply mode
// ---------------------------------------------------------------------------

test("reconstruct mode evaluates short meaningful utterances instead of suppressing them", () => {
  const shortPhrases = [
    "Water please",
    "Need help",
    "Pain left",
    "Want water",
    "I see",
  ];

  for (const phrase of shortPhrases) {
    const assessment = assessReconstructionOpportunity(
      makeTurn("1:1", "user", phrase),
    );
    assert.equal(
      assessment.shouldEvaluate,
      true,
      `Expected "${phrase}" to be evaluated in reconstruct mode`,
    );
  }

  // Verify reply mode still treats isolated "I see" from partner as a passive backchannel
  const replyAssessment = assessResponseOpportunity(
    makeTurn("1:2", "speaker", "I see"),
    [],
  );
  assert.equal(replyAssessment.shouldEvaluate, false);

  // Pure filler and empty turns remain skipped in reconstruct mode
  assert.equal(
    assessReconstructionOpportunity(makeTurn("1:3", "user", "um uh")).shouldEvaluate,
    false,
  );
  assert.equal(
    assessReconstructionOpportunity(makeTurn("1:4", "user", "   ")).shouldEvaluate,
    false,
  );
  // Turns manually attributed to partner are skipped in reconstruct mode
  assert.equal(
    assessReconstructionOpportunity(makeTurn("1:5", "speaker", "Water please")).shouldEvaluate,
    false,
  );
});

// ---------------------------------------------------------------------------
// 3. Reconstruction schema, variable candidate counts, and clarification
// ---------------------------------------------------------------------------

test("parseAndNormalizeGeminiSuggestionText accepts 1 clear reconstruction without padding to 3", () => {
  const raw = JSON.stringify({
    opportunity: { shouldSuggest: true, reason: "Short request recognized." },
    context: {
      currentTopic: "Requesting water",
      summaryLine: "Conversation is ongoing.",
      discussionPoints: [],
    },
    uncertaintyLevel: "clear",
    requiresClarification: false,
    candidates: [
      {
        text: "Water, please.",
        candidateKind: "reconstruction",
        intentLabel: "Suggested reconstruction",
        relevanceScore: 0.96,
      },
    ],
  });

  const result = parseAndNormalizeGeminiSuggestionText(raw, "1:1", {
    mode: "reconstruct",
  });

  assert.equal(result.mode, "reconstruct");
  assert.equal(result.opportunity.shouldSuggest, true);
  assert.equal(result.suggestions.length, 1);
  assert.equal(result.suggestions[0].text, "Water, please.");
  assert.equal(result.suggestions[0].candidateKind, "reconstruction");
  assert.equal(result.suggestions[0].intentLabel, "Suggested reconstruction");
  assert.equal(result.uncertaintyLevel, "clear");
  assert.equal(result.requiresClarification, false);
});

test("parseAndNormalizeGeminiSuggestionText accepts 2 candidates (primary + alternative) and marks uncertainty", () => {
  const raw = JSON.stringify({
    opportunity: { shouldSuggest: true, reason: "Two plausible interpretations." },
    context: {
      currentTopic: "Pain report",
      summaryLine: "User reported pain.",
      discussionPoints: [],
    },
    uncertaintyLevel: "uncertain",
    uncertaintyReason: "Unclear whether 'left' refers to left side or leaving.",
    requiresClarification: false,
    candidates: [
      {
        text: "I have pain on my left side.",
        candidateKind: "reconstruction",
        intentLabel: "Suggested reconstruction",
        relevanceScore: 0.88,
      },
      {
        text: "I still have pain left.",
        candidateKind: "alternative",
        intentLabel: "Alternative interpretation",
        relevanceScore: 0.72,
      },
    ],
  });

  const result = parseAndNormalizeGeminiSuggestionText(raw, "1:1", {
    mode: "reconstruct",
  });

  assert.equal(result.suggestions.length, 2);
  assert.equal(result.suggestions[0].candidateKind, "reconstruction");
  assert.equal(result.suggestions[0].intentLabel, "Suggested reconstruction");
  assert.equal(result.suggestions[1].candidateKind, "alternative");
  assert.equal(result.suggestions[1].intentLabel, "Alternative interpretation");
  assert.equal(result.uncertaintyLevel, "uncertain");
  assert.match(result.uncertaintyReason ?? "", /left side/i);
});

test("clarification questions are never returned as selectable user candidates", () => {
  const raw = JSON.stringify({
    opportunity: { shouldSuggest: true, reason: "Speech too unclear to reconstruct." },
    context: {
      currentTopic: "Unclear utterance",
      summaryLine: "Transcript could not be reliably reconstructed.",
      discussionPoints: [],
    },
    uncertaintyLevel: "uncertain",
    uncertaintyReason: "Recognized syllables are too fragmented.",
    requiresClarification: true,
    clarificationPrompt: "Did you want water or something else?",
    candidates: [
      {
        text: "Could you repeat what you meant?",
        candidateKind: "clarification",
        intentLabel: "Clarification",
        relevanceScore: 0.9,
      },
    ],
  });

  const result = parseAndNormalizeGeminiSuggestionText(raw, "1:1", {
    mode: "reconstruct",
  });

  assert.equal(result.suggestions.length, 0);
  assert.equal(result.requiresClarification, true);
  assert.equal(result.uncertaintyLevel, "uncertain");
  assert.equal(
    result.clarificationPrompt,
    "Did you want water or something else?",
  );

  // Also test when model forgot top-level clarificationPrompt and only put it in candidates
  const rawEmbeddedOnly = JSON.stringify({
    opportunity: { shouldSuggest: true, reason: "Needs clarification." },
    context: {
      currentTopic: "Unclear utterance",
      summaryLine: "Transcript unclear.",
      discussionPoints: [],
    },
    uncertaintyLevel: "uncertain",
    requiresClarification: true,
    candidates: [
      {
        text: "Please repeat that phrase slowly.",
        candidateKind: "clarification",
        intentLabel: "Clarification",
        relevanceScore: 0.8,
      },
    ],
  });

  const embeddedResult = parseAndNormalizeGeminiSuggestionText(
    rawEmbeddedOnly,
    "1:2",
    { mode: "reconstruct" },
  );
  assert.equal(embeddedResult.suggestions.length, 0);
  assert.equal(embeddedResult.requiresClarification, true);
  assert.equal(
    embeddedResult.clarificationPrompt,
    "Please repeat that phrase slowly.",
  );
});

test("parseAndNormalizeGeminiSuggestionText rejects empty reconstruction output without clarification", () => {
  const raw = JSON.stringify({
    opportunity: { shouldSuggest: true, reason: "Attempted reconstruction." },
    context: {
      currentTopic: "Test",
      summaryLine: "Test",
      discussionPoints: [],
    },
    uncertaintyLevel: "uncertain",
    requiresClarification: false,
    candidates: [],
  });

  assert.throws(
    () =>
      parseAndNormalizeGeminiSuggestionText(raw, "1:1", {
        mode: "reconstruct",
      }),
    (err: unknown) =>
      err instanceof SuggestionServiceError &&
      err.code === "GEMINI_INCOMPLETE_CANDIDATES",
  );
});

test("parseSuggestionHttpResponse accepts variable candidates in reconstruct mode and enforces 3 in reply mode", () => {
  const singleRec = parseSuggestionHttpResponse(
    200,
    true,
    "application/json",
    JSON.stringify({
      mode: "reconstruct",
      opportunity: { shouldSuggest: true, reason: "Clear intent." },
      context: { currentTopic: "Water", summaryLine: "Water.", discussionPoints: [] },
      uncertaintyLevel: "clear",
      requiresClarification: false,
      suggestions: [
        {
          id: "1:1:cand:1",
          rank: 1,
          text: "Water, please.",
          candidateKind: "reconstruction",
          intentLabel: "Suggested reconstruction",
          relevanceScore: 0.95,
        },
      ],
    }),
  );
  assert.equal(singleRec.kind, "ready");
  if (singleRec.kind === "ready") {
    assert.equal(singleRec.suggestions.length, 1);
    assert.equal(singleRec.uncertaintyLevel, "clear");
  }

  const clarifyOnly = parseSuggestionHttpResponse(
    200,
    true,
    "application/json",
    JSON.stringify({
      mode: "reconstruct",
      opportunity: { shouldSuggest: true, reason: "Unclear speech." },
      context: { currentTopic: "Unclear", summaryLine: "Unclear.", discussionPoints: [] },
      uncertaintyLevel: "uncertain",
      requiresClarification: true,
      clarificationPrompt: "Could you repeat the last word?",
      suggestions: [],
    }),
  );
  assert.equal(clarifyOnly.kind, "ready");
  if (clarifyOnly.kind === "ready") {
    assert.equal(clarifyOnly.suggestions.length, 0);
    assert.equal(clarifyOnly.requiresClarification, true);
    assert.equal(clarifyOnly.clarificationPrompt, "Could you repeat the last word?");
  }

  const replyOneCandidate = parseSuggestionHttpResponse(
    200,
    true,
    "application/json",
    JSON.stringify({
      mode: "reply",
      opportunity: { shouldSuggest: true, reason: "Reply." },
      context: { currentTopic: "Chat", summaryLine: "Chat.", discussionPoints: [] },
      suggestions: [
        { id: "1:1:cand:1", rank: 1, text: "Yes.", relevanceScore: 0.9 },
      ],
    }),
  );
  assert.equal(replyOneCandidate.kind, "error");
});

// ---------------------------------------------------------------------------
// 4. Confirmation integrity & history replacement
// ---------------------------------------------------------------------------

test("confirming a reconstruction stores 1 user turn, updates context once, keeps raw ASR immutable, and replaces raw ASR in future context", () => {
  const rawUtterances: FinalizedUtterance[] = [
    makeUtterance("1:1", 1, "Do you need anything?", "12:00:01"),
    makeUtterance("1:2", 2, "Wanter peas", "12:00:05"),
    makeUtterance("1:3", 3, "Cold or room temperature?", "12:00:10"),
  ];
  const utteranceModes: UtteranceCaptureModes = {
    "1:1": "reply",
    "1:2": "reconstruct",
    "1:3": "reply",
  };

  const targetTurn: SuggestionTargetTurn = {
    turnKey: "1:2",
    turnNumber: 2,
    text: "Wanter peas",
    timestamp: "12:00:05",
  };

  const guard = createDraftGuard();
  const staged = guard.stage("1:2:cand:1", "Water, please.", targetTurn);
  assert.ok(staged);

  const confirmedTurn = guard.consumeForConfirmation("1:2", "12:00:07");
  assert.ok(confirmedTurn);
  assert.equal(confirmedTurn.role, "user");
  assert.equal(confirmedTurn.text, "Water, please.");

  // Double confirmation in same frame produces null
  assert.equal(guard.consumeForConfirmation("1:2", "12:00:07"), null);

  const viewBefore: SuggestionViewSnapshot = {
    status: "ready",
    targetTurn,
    suggestionsTurn: targetTurn,
    suggestions: [
      {
        id: "1:2:cand:1",
        rank: 1,
        text: "Water, please.",
        candidateKind: "reconstruction",
        intentLabel: "Suggested reconstruction",
        relevanceScore: 0.95,
      },
    ],
    opportunityReason: "Reconstructed request.",
    error: null,
    selectedResponse: "Water, please.",
    selectedDraftTargetTurn: targetTurn,
  };
  const resolved = resolveConfirmedDraftView({
    prev: viewBefore,
    activeRequestTurnKey: null,
    answeredTurnKey: "1:2",
  });
  assert.equal(resolved.shouldClearAnsweredSuggestions, true);
  assert.equal(resolved.nextView.suggestions.length, 0);

  // Sync context once while removing any stale unconfirmed ASR point
  const initialSummary: ConversationContextSummary = {
    currentTopic: "Drinks",
    summaryLine: 'Speaker noted: "Do you need anything?"',
    discussionPoints: [
      'Speaker noted: "Do you need anything?"',
      'User confirmed: "Wanter peas"',
    ],
  };
  const updatedSummary = syncContextSummaryWithTurn(
    initialSummary,
    confirmedTurn,
    { replacedRawTexts: ["Wanter peas"] },
  );
  assert.ok(updatedSummary);
  assert.equal(
    updatedSummary.discussionPoints.some((p) => p.includes("Wanter peas")),
    false,
  );
  assert.equal(
    updatedSummary.discussionPoints.some((p) => p.includes("Water, please.")),
    true,
  );

  // Verify raw utterance record remained completely untouched
  assert.equal(rawUtterances[1].text, "Wanter peas");

  // Verify buildAllFinalTurns & buildLiveConversationContext replace raw ASR cleanly without duplicates
  const replacements: ReconstructedTurnReplacements = {
    [confirmedTurn.turnKey]: ["1:2"],
  };
  const replacedSet = new Set(Object.values(replacements).flat());
  const allTurns = buildAllFinalTurns(
    rawUtterances,
    [confirmedTurn],
    {},
    utteranceModes,
    replacedSet,
  );

  assert.deepEqual(
    allTurns.map((t) => ({ role: t.role, text: t.text })),
    [
      { role: "speaker", text: "Do you need anything?" },
      { role: "user", text: "Water, please." },
      { role: "speaker", text: "Cold or room temperature?" },
    ],
  );

  const liveCtx = buildLiveConversationContext(
    rawUtterances,
    [confirmedTurn],
    "",
    {},
    utteranceModes,
    replacedSet,
    "reconstruct",
  );
  assert.equal(liveCtx.turns.length, 3);
  assert.equal(liveCtx.turns.some((t) => t.text.includes("Wanter peas")), false);

  const history = buildHistoryForSuggestionRequest(allTurns, new Map(), {
    hasContextSummary: false,
  });
  assert.equal(history.filter((t) => t.text === "Water, please.").length, 1);
  assert.equal(history.some((t) => t.text === "Wanter peas"), false);
});

// ---------------------------------------------------------------------------
// 5. Role overrides, mode switching coherence & continuation buffering
// ---------------------------------------------------------------------------

test("reconstruct mode Mark as partner and Undo updates roles and reassessment coherently", () => {
  const utterances: FinalizedUtterance[] = [
    makeUtterance("1:1", 1, "Do you want tea?", "12:00:01"),
  ];
  const utteranceModes: UtteranceCaptureModes = { "1:1": "reconstruct" };
  let roleOverrides: SpeakerRoleOverrides = {};

  const initialView: SuggestionViewSnapshot = {
    status: "ready",
    targetTurn: {
      turnKey: "1:1",
      turnNumber: 1,
      text: "Do you want tea?",
      timestamp: "12:00:01",
    },
    suggestionsTurn: {
      turnKey: "1:1",
      turnNumber: 1,
      text: "Do you want tea?",
      timestamp: "12:00:01",
    },
    suggestions: [
      {
        id: "1:1:cand:1",
        rank: 1,
        text: "Do you want tea?",
        candidateKind: "reconstruction",
        intentLabel: "Suggested reconstruction",
        relevanceScore: 0.9,
      },
    ],
    opportunityReason: "Clear.",
    error: null,
    selectedResponse: null,
    selectedDraftTargetTurn: null,
  };

  // Mark as partner flips "user" -> "speaker" and cancels reconstruction
  const markedPartner = applySpeakerRoleOverride({
    utterance: utterances[0],
    utterances,
    userTurns: [],
    roleOverrides,
    utteranceModes,
    activeMode: "reconstruct",
    contextSummary: null,
    view: initialView,
    activeRequestTurnKey: null,
  });
  assert.equal(markedPartner.nextRole, "speaker");
  assert.equal(markedPartner.nextRoleOverrides["1:1"], "speaker");
  assert.equal(markedPartner.shouldCancelActiveRequest, true);
  assert.equal(markedPartner.nextView.suggestions.length, 0);

  roleOverrides = markedPartner.nextRoleOverrides;

  // Undo restores back to "user" and deletes override
  const undone = applySpeakerRoleOverride({
    utterance: utterances[0],
    utterances,
    userTurns: [],
    roleOverrides,
    utteranceModes,
    activeMode: "reconstruct",
    contextSummary: null,
    view: markedPartner.nextView,
    activeRequestTurnKey: null,
  });
  assert.equal(undone.nextRole, "user");
  assert.equal(undone.nextRoleOverrides["1:1"], undefined);

  const reassessment = reassessAfterRoleChange(
    undone.allTurns,
    "1:1",
    "reconstruct",
  );
  assert.equal(reassessment.action, "evaluate");
});

test("reconstruct mode buffers and merges fragmented user speech while keeping partner/confirmed boundaries separate", () => {
  const t1 = makeTurn("1:1", "user", "When I got home", "12:00:01");
  const t2 = makeTurn("1:2", "user", "I felt sick.", "12:00:02");

  const step1 = stepContinuationBuffer({
    buffer: null,
    recentUnit: null,
    nextTurn: t1,
    nowMs: 1000,
    mode: "reconstruct",
  });
  assert.equal(step1.kind, "hold");

  const buffer: ContinuationBuffer =
    step1.kind === "hold"
      ? step1.buffer
      : { turns: [t1], startedAtMs: 1000, lastUpdatedAtMs: 1000 };

  const step2 = stepContinuationBuffer({
    buffer,
    recentUnit: null,
    nextTurn: t2,
    nowMs: 1400,
    mode: "reconstruct",
  });
  assert.equal(step2.kind, "flush_now");
  if (step2.kind === "flush_now") {
    assert.equal(step2.turnsToEvaluate.length, 2);
  }

  const groups: ContinuationAssemblyGroup[] = [
    {
      targetTurnKey: "1:2",
      contributingTurnKeys: ["1:1", "1:2"],
      role: "user",
    },
  ];

  const allTurns = [t1, t2];
  const evalTurns = buildEvaluationTurns(allTurns, groups);
  assert.equal(evalTurns.length, 1);
  assert.equal(evalTurns[0].role, "user");
  assert.equal(evalTurns[0].text, "When I got home I felt sick.");

  // Confirmed user turns never merge with incoming unconfirmed ASR
  const confirmed = makeTurn("user:1::after::1:2", "user", "When I got home, I felt sick.");
  const stepAfterConfirmed = stepContinuationBuffer({
    buffer: null,
    recentUnit: null,
    nextTurn: confirmed,
    nowMs: 2000,
    mode: "reconstruct",
  });
  assert.equal(stepAfterConfirmed.kind, "flush_now");
});
