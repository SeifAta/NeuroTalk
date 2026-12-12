import test from "node:test";
import assert from "node:assert/strict";
import type { FinalizedUtterance } from "../src/types/transcription.ts";
import type {
  ContinuationAssemblyGroup,
  ConversationTurn,
  SuggestionTargetTurn,
} from "../src/types/suggestions.ts";
import {
  CONTINUATION_IDLE_WAIT_MS,
  CONTINUATION_PARTIAL_EXTEND_MS,
  IN_FLIGHT_MERGE_WINDOW_MS,
  MAX_CONTINUATION_BUFFER_MS,
  assembleContinuationTexts,
  assessResponseOpportunity,
  buildAllFinalTurns,
  buildEvaluationTurns,
  buildHistoryForSuggestionRequest,
  buildTargetTurnFromGroup,
  computeContinuationWaitMs,
  getTurnSessionPrefix,
  isSelfCorrectionContinuation,
  isUtteranceIncompleteForEvaluation,
  shouldMergeContinuationTurn,
  stepContinuationBuffer,
  targetTurnReferencesUtterance,
  type ContinuationBuffer,
  type RecentEvaluatedUnit,
} from "../src/utils/transcriptProcessing.ts";
import {
  applySpeakerRoleOverride,
  createDraftGuard,
  isSuggestionResponseCurrent,
  resolveConfirmedDraftView,
  shouldFlushBufferOnListeningTransition,
  type SuggestionViewSnapshot,
} from "../src/hooks/useResponseSuggestions.ts";

function makeSessionUtterance(
  session: number,
  turnOrder: number,
  text: string,
  secondOffset = turnOrder,
): FinalizedUtterance {
  return {
    id: `${session}:${turnOrder}`,
    turnOrder,
    text,
    timestamp: `12:00:${String(secondOffset).padStart(2, "0")}`,
  };
}

function toTurn(
  utterance: FinalizedUtterance,
  role: "speaker" | "user" = "speaker",
): ConversationTurn {
  return {
    turnKey: utterance.id,
    role,
    text: utterance.text,
    timestamp: utterance.timestamp,
    isFinal: true,
  };
}

test("TB.1 Incomplete utterance + continuation (subordinate opener, dangling prep, coordinator follow-up)", () => {
  // 1a. Subordinate clause fragment held in buffer, then merged with main clause
  assert.equal(isUtteranceIncompleteForEvaluation("When I got home"), true);
  assert.equal(
    isUtteranceIncompleteForEvaluation("When I got home, I felt sick."),
    false,
  );

  const u1 = makeSessionUtterance(1, 0, "When I got home");
  const u2 = makeSessionUtterance(1, 1, "I felt sick.");
  const t1 = toTurn(u1);
  const t2 = toTurn(u2);

  const step1 = stepContinuationBuffer({
    buffer: null,
    recentUnit: null,
    nextTurn: t1,
    nowMs: 1000,
  });
  assert.equal(step1.kind, "hold");
  assert.equal(step1.waitMs, CONTINUATION_IDLE_WAIT_MS);

  const step2 = stepContinuationBuffer({
    buffer: step1.buffer,
    recentUnit: null,
    nextTurn: t2,
    nowMs: 1400,
  });
  assert.equal(step2.kind, "flush_now");
  assert.deepEqual(
    step2.turnsToEvaluate.map((t) => t.turnKey),
    ["1:0", "1:1"],
  );
  assert.equal(
    assembleContinuationTexts(step2.turnsToEvaluate.map((t) => t.text)),
    "When I got home I felt sick.",
  );

  // 1b. Dangling preposition ("Did you go to") merges with "the club?"
  assert.equal(isUtteranceIncompleteForEvaluation("Did you go to"), true);
  const qPart1 = toTurn(makeSessionUtterance(1, 2, "Did you go to"));
  const qPart2 = toTurn(makeSessionUtterance(1, 3, "the club?"));

  const qStep1 = stepContinuationBuffer({
    buffer: null,
    recentUnit: null,
    nextTurn: qPart1,
    nowMs: 2000,
  });
  assert.equal(qStep1.kind, "hold");

  const qStep2 = stepContinuationBuffer({
    buffer: qStep1.buffer,
    recentUnit: null,
    nextTurn: qPart2,
    nowMs: 2350,
  });
  assert.equal(qStep2.kind, "flush_now");
  const mergedQuestion = assembleContinuationTexts(
    qStep2.turnsToEvaluate.map((t) => t.text),
  );
  assert.equal(mergedQuestion, "Did you go to the club?");
  assert.equal(
    assessResponseOpportunity(
      { ...qPart2, text: mergedQuestion },
      [],
    ).shouldEvaluate,
    true,
  );

  // 1c. Complete statement followed quickly by connected "And ..." clause merges via recentUnit
  const s1 = toTurn(makeSessionUtterance(1, 4, "I went to the club yesterday."));
  const s2 = toTurn(makeSessionUtterance(1, 5, "And I had a great time."));
  const sStep1 = stepContinuationBuffer({
    buffer: null,
    recentUnit: null,
    nextTurn: s1,
    nowMs: 3000,
  });
  assert.equal(sStep1.kind, "flush_now");

  const recent: RecentEvaluatedUnit = {
    turns: sStep1.turnsToEvaluate,
    arrivedAtMs: 3000,
  };
  const sStep2 = stepContinuationBuffer({
    buffer: null,
    recentUnit: recent,
    nextTurn: s2,
    nowMs: 3800,
  });
  assert.equal(sStep2.kind, "flush_now");
  assert.equal(sStep2.mergedWithRecent, true);
  assert.equal(sStep2.invalidatedPreviousTurnKey, "1:4");
  assert.equal(
    assembleContinuationTexts(sStep2.turnsToEvaluate.map((t) => t.text)),
    "I went to the club yesterday. And I had a great time.",
  );
});

test("TB.2 Complete question evaluated immediately without buffering or merging speaker reply", () => {
  const qText = "Did you go to swimming?";
  assert.equal(isUtteranceIncompleteForEvaluation(qText), false);

  const qTurn = toTurn(makeSessionUtterance(1, 0, qText));
  const step1 = stepContinuationBuffer({
    buffer: null,
    recentUnit: null,
    nextTurn: qTurn,
    nowMs: 1000,
  });
  assert.equal(step1.kind, "flush_now");
  assert.equal(step1.turnsToEvaluate.length, 1);

  // Another speaker's reply ("Oh, I had to go to the doctor yesterday.") must NOT merge into the question
  const replyTurn = toTurn(
    makeSessionUtterance(1, 1, "Oh, I had to go to the doctor yesterday."),
  );
  const step2 = stepContinuationBuffer({
    buffer: null,
    recentUnit: { turns: [qTurn], arrivedAtMs: 1000 },
    nextTurn: replyTurn,
    nowMs: 1600,
  });
  assert.equal(step2.kind, "flush_now");
  assert.equal(step2.mergedWithRecent, false);
  assert.equal(step2.invalidatedPreviousTurnKey, null);
  assert.deepEqual(
    step2.turnsToEvaluate.map((t) => t.turnKey),
    ["1:1"],
  );
});

test("TB.3 Complete statement followed by unrelated statement stays separate", () => {
  const s1 = toTurn(makeSessionUtterance(1, 0, "Yesterday I went to the club."));
  const s2 = toTurn(makeSessionUtterance(1, 1, "My dog chased a squirrel."));

  assert.equal(isUtteranceIncompleteForEvaluation(s1.text), false);
  assert.equal(isUtteranceIncompleteForEvaluation(s2.text), false);

  const step2 = stepContinuationBuffer({
    buffer: null,
    recentUnit: { turns: [s1], arrivedAtMs: 1000 },
    nextTurn: s2,
    nowMs: 1400,
  });
  assert.equal(step2.kind, "flush_now");
  assert.equal(step2.mergedWithRecent, false);
  assert.equal(step2.invalidatedPreviousTurnKey, null);
  assert.deepEqual(
    step2.turnsToEvaluate.map((t) => t.turnKey),
    ["1:1"],
  );
});

test("TB.4 Multi-fragment chain and mid-buffer filler preservation", () => {
  const f1 = toTurn(makeSessionUtterance(1, 0, "When I got home"));
  const fFiller = toTurn(makeSessionUtterance(1, 1, "Um."));
  const f2 = toTurn(makeSessionUtterance(1, 2, "from the clinic"));
  const f3 = toTurn(makeSessionUtterance(1, 3, "I felt sick."));

  const s1 = stepContinuationBuffer({
    buffer: null,
    recentUnit: null,
    nextTurn: f1,
    nowMs: 1000,
  });
  assert.equal(s1.kind, "hold");

  // Pure filler does not flush or poison the pending buffer
  const sFiller = stepContinuationBuffer({
    buffer: s1.buffer,
    recentUnit: null,
    nextTurn: fFiller,
    nowMs: 1200,
  });
  assert.equal(sFiller.kind, "ignore_filler_keep_buffer");
  assert.deepEqual(
    sFiller.buffer.turns.map((t) => t.turnKey),
    ["1:0"],
  );

  // Second incomplete fragment stays held
  const s2 = stepContinuationBuffer({
    buffer: sFiller.buffer,
    recentUnit: null,
    nextTurn: f2,
    nowMs: 1450,
  });
  assert.equal(s2.kind, "hold");
  assert.deepEqual(
    s2.buffer.turns.map((t) => t.turnKey),
    ["1:0", "1:2"],
  );

  // Final clause completes the thought and flushes all 3 fragments together
  const s3 = stepContinuationBuffer({
    buffer: s2.buffer,
    recentUnit: null,
    nextTurn: f3,
    nowMs: 1850,
  });
  assert.equal(s3.kind, "flush_now");
  assert.deepEqual(
    s3.turnsToEvaluate.map((t) => t.turnKey),
    ["1:0", "1:2", "1:3"],
  );
  assert.equal(
    assembleContinuationTexts(s3.turnsToEvaluate.map((t) => t.text)),
    "When I got home from the clinic I felt sick.",
  );
});

test("TB.5 Self-correction merges cleanly across cut-off fragments and recent repairs", () => {
  // 5a. Cut-off dash question + explicit abandonment repair
  assert.equal(isUtteranceIncompleteForEvaluation("Did you—"), true);
  assert.equal(isSelfCorrectionContinuation("actually never mind."), true);

  const cutOff = toTurn(makeSessionUtterance(1, 0, "Did you—"));
  const repair = toTurn(makeSessionUtterance(1, 1, "actually never mind."));

  const s1 = stepContinuationBuffer({
    buffer: null,
    recentUnit: null,
    nextTurn: cutOff,
    nowMs: 1000,
  });
  assert.equal(s1.kind, "hold");

  const s2 = stepContinuationBuffer({
    buffer: s1.buffer,
    recentUnit: null,
    nextTurn: repair,
    nowMs: 1450,
  });
  assert.equal(s2.kind, "flush_now");
  const assembledRepair = assembleContinuationTexts(
    s2.turnsToEvaluate.map((t) => t.text),
  );
  assert.equal(assembledRepair, "Did you— actually never mind.");
  assert.equal(
    assessResponseOpportunity({ ...repair, text: assembledRepair }, [])
      .shouldEvaluate,
    false,
  );

  // 5b. Complete utterance followed quickly by explicit time repair ("Actually, I meant four.")
  const tPrev = toTurn(makeSessionUtterance(1, 2, "I went at three."));
  const tRepair = toTurn(makeSessionUtterance(1, 3, "Actually, I meant four."));
  assert.equal(isSelfCorrectionContinuation(tRepair.text), true);

  const sRepair = stepContinuationBuffer({
    buffer: null,
    recentUnit: { turns: [tPrev], arrivedAtMs: 2000 },
    nextTurn: tRepair,
    nowMs: 2900,
  });
  assert.equal(sRepair.kind, "flush_now");
  assert.equal(sRepair.mergedWithRecent, true);
  assert.equal(sRepair.invalidatedPreviousTurnKey, "1:2");
  assert.equal(
    assembleContinuationTexts(sRepair.turnsToEvaluate.map((t) => t.text)),
    "I went at three. Actually, I meant four.",
  );
});

test("TB.6 Topic change flushes buffered fragment separately without merging", () => {
  const frag = toTurn(makeSessionUtterance(1, 0, "When I got home"));
  const topicShift = toTurn(
    makeSessionUtterance(1, 1, "By the way, did you see the news?"),
  );

  const s1 = stepContinuationBuffer({
    buffer: null,
    recentUnit: null,
    nextTurn: frag,
    nowMs: 1000,
  });
  assert.equal(s1.kind, "hold");

  const s2 = stepContinuationBuffer({
    buffer: s1.buffer,
    recentUnit: null,
    nextTurn: topicShift,
    nowMs: 1350,
  });
  assert.equal(s2.kind, "flush_previous_then_evaluate_next");
  assert.deepEqual(
    s2.flushedTurns.map((t) => t.turnKey),
    ["1:0"],
  );
  assert.equal(s2.nextTurn.turnKey, "1:1");
});

test("TB.7 Fragment with no continuation has bounded waitMs and respects max buffer cap", () => {
  const frag = toTurn(makeSessionUtterance(1, 0, "When I got home"));
  const step = stepContinuationBuffer({
    buffer: null,
    recentUnit: null,
    nextTurn: frag,
    nowMs: 10_000,
  });
  assert.equal(step.kind, "hold");
  assert.equal(step.waitMs, CONTINUATION_IDLE_WAIT_MS);

  // Active partial extends briefly without exceeding MAX_CONTINUATION_BUFFER_MS
  assert.equal(
    computeContinuationWaitMs(step.buffer, 10_750, { hasActivePartial: true }),
    CONTINUATION_PARTIAL_EXTEND_MS,
  );
  assert.equal(
    computeContinuationWaitMs(step.buffer, 10_000 + MAX_CONTINUATION_BUFFER_MS - 120, {
      hasActivePartial: true,
    }),
    120,
  );
  assert.equal(
    computeContinuationWaitMs(step.buffer, 10_000 + MAX_CONTINUATION_BUFFER_MS, {
      hasActivePartial: true,
    }),
    0,
  );
});

test("TB.8 Continuation arriving near buffer deadline merges cleanly within window", () => {
  const u1 = toTurn(makeSessionUtterance(1, 0, "When I got home"));
  const u2 = toTurn(makeSessionUtterance(1, 1, "I felt sick."));

  const s1 = stepContinuationBuffer({
    buffer: null,
    recentUnit: null,
    nextTurn: u1,
    nowMs: 5000,
  });
  assert.equal(s1.kind, "hold");

  // Arrives at 700ms (< 750ms idle wait)
  const s2 = stepContinuationBuffer({
    buffer: s1.buffer,
    recentUnit: null,
    nextTurn: u2,
    nowMs: 5700,
  });
  assert.equal(s2.kind, "flush_now");
  assert.deepEqual(
    s2.turnsToEvaluate.map((t) => t.turnKey),
    ["1:0", "1:1"],
  );

  // And if a second incomplete fragment arrives at 1400ms, remaining wait is capped at 200ms (1600ms total)
  const u2Incomplete = toTurn(makeSessionUtterance(1, 1, "and looked at the"));
  const s2Incomplete = stepContinuationBuffer({
    buffer: s1.buffer,
    recentUnit: null,
    nextTurn: u2Incomplete,
    nowMs: 6400,
  });
  assert.equal(s2Incomplete.kind, "hold");
  assert.equal(s2Incomplete.waitMs, MAX_CONTINUATION_BUFFER_MS - 1400);
});

test("TB.9 Speaker-role correction while group is assembled breaks group & invalidates draft without mutating raw transcript", () => {
  const u1 = makeSessionUtterance(1, 0, "When I got home");
  const u2 = makeSessionUtterance(1, 1, "can you call me?");
  const utterances = [u1, u2];
  const t1 = toTurn(u1);
  const t2 = toTurn(u2);

  const group: ContinuationAssemblyGroup = {
    targetTurnKey: u2.id,
    contributingTurnKeys: [u1.id, u2.id],
  };
  const targetGroup = buildTargetTurnFromGroup([t1, t2], utterances);
  assert.equal(targetGroup.turnKey, "1:1");
  assert.equal(targetGroup.startTurnNumber, 1);
  assert.equal(targetGroup.turnNumber, 2);
  assert.deepEqual(targetGroup.contributingTurnKeys, ["1:0", "1:1"]);
  assert.equal(targetTurnReferencesUtterance(targetGroup, "1:0"), true);
  assert.equal(targetTurnReferencesUtterance(targetGroup, "1:1"), true);

  // Build evaluation turns with group intact -> 1 collapsed turn
  const allBefore = buildAllFinalTurns(utterances, [], {});
  const evalBefore = buildEvaluationTurns(allBefore, [group]);
  assert.equal(evalBefore.length, 1);
  assert.equal(evalBefore[0].text, "When I got home can you call me?");

  // User marks first fragment (u1) as their own speech while draft targets the assembled group
  const viewWithGroupDraft: SuggestionViewSnapshot = {
    status: "ready",
    targetTurn: targetGroup,
    suggestionsTurn: targetGroup,
    suggestions: [
      { id: "cand-1", rank: 1, text: "Sure, I can call you.", relevanceScore: 0.9 },
    ],
    opportunityReason: "Direct request.",
    error: null,
    selectedResponse: "Sure, I can call you.",
    selectedDraftTargetTurn: targetGroup,
  };

  const override = applySpeakerRoleOverride({
    utterance: u1,
    utterances,
    userTurns: [],
    roleOverrides: {},
    contextSummary: null,
    view: viewWithGroupDraft,
    activeRequestTurnKey: null,
  });

  // Raw transcript remains untouched; group suggestions & staged draft are invalidated
  assert.equal(u1.text, "When I got home");
  assert.equal(override.shouldCancelActiveRequest, true);
  assert.equal(override.shouldClearStagedDraft, true);
  assert.equal(override.nextView.status, "no_opportunity");
  assert.equal(override.nextView.selectedResponse, null);

  // Even if group metadata existed, buildEvaluationTurns automatically breaks it when u1 is "user"
  const evalAfterRoleChange = buildEvaluationTurns(override.allTurns, [group]);
  assert.deepEqual(
    evalAfterRoleChange.map((t) => `${t.role}:${t.turnKey}`),
    ["user:1:0", "speaker:1:1"],
  );
});

test("TB.10 Pending evaluation becomes stale after continuation arrives and rejects superseded response", () => {
  const s1 = toTurn(makeSessionUtterance(1, 0, "I went to the club yesterday."));
  const s2 = toTurn(makeSessionUtterance(1, 1, "And I had a great time."));

  // Request #1 starts for "1:0"
  const recent: RecentEvaluatedUnit = {
    turns: [s1],
    arrivedAtMs: 1000,
  };

  // Within IN_FLIGHT_MERGE_WINDOW_MS (2200ms), s2 arrives as a continuation
  const step = stepContinuationBuffer({
    buffer: null,
    recentUnit: recent,
    nextTurn: s2,
    nowMs: 1000 + IN_FLIGHT_MERGE_WINDOW_MS - 200,
  });
  assert.equal(step.kind, "flush_now");
  assert.equal(step.mergedWithRecent, true);
  assert.equal(step.invalidatedPreviousTurnKey, "1:0");

  // Once request #2 starts for turnKey "1:1" (seq 2), stale response from seq 1 / "1:0" is rejected
  assert.equal(
    isSuggestionResponseCurrent({
      aborted: false,
      activeSeq: 2,
      responseSeq: 1,
      activeTargetTurnKey: "1:1",
      responseTargetTurnKey: "1:0",
    }),
    false,
  );
  assert.equal(
    isSuggestionResponseCurrent({
      aborted: false,
      activeSeq: 2,
      responseSeq: 2,
      activeTargetTurnKey: "1:1",
      responseTargetTurnKey: "1:1",
    }),
    true,
  );

  // Outside IN_FLIGHT_MERGE_WINDOW_MS, s2 is NOT retroactively merged into s1
  const lateStep = stepContinuationBuffer({
    buffer: null,
    recentUnit: recent,
    nextTurn: s2,
    nowMs: 1000 + IN_FLIGHT_MERGE_WINDOW_MS + 100,
  });
  assert.equal(lateStep.kind, "flush_now");
  assert.equal(lateStep.mergedWithRecent, false);
});

test("TB.11 Stop/restart flushes pending buffered content and blocks cross-session merges", () => {
  assert.equal(
    shouldFlushBufferOnListeningTransition("listening", "stopping"),
    true,
  );
  assert.equal(
    shouldFlushBufferOnListeningTransition("listening", "idle"),
    true,
  );
  assert.equal(
    shouldFlushBufferOnListeningTransition("idle", "connecting"),
    false,
  );

  const session1Tail = toTurn(makeSessionUtterance(1, 3, "When I got home"));
  const session2Start = toTurn(makeSessionUtterance(2, 0, "I felt sick."));

  assert.equal(getTurnSessionPrefix(session1Tail.turnKey), "1");
  assert.equal(getTurnSessionPrefix(session2Start.turnKey), "2");

  // Cross-session merge must be blocked even if gapMs is tiny
  assert.equal(
    shouldMergeContinuationTurn({
      prevTurns: [session1Tail],
      nextTurn: session2Start,
      gapMs: 250,
      prevWasBufferedIncomplete: true,
    }),
    false,
  );
});

test("TB.12 Group target metadata, confirmation anchoring, and duplicate-free evaluation history", () => {
  const u1 = makeSessionUtterance(1, 0, "When I got home");
  const u2 = makeSessionUtterance(1, 1, "can we talk tonight?");
  const u3 = makeSessionUtterance(1, 2, "What time works for you?");
  const utterances = [u1, u2, u3];

  const t1 = toTurn(u1);
  const t2 = toTurn(u2);
  const group: ContinuationAssemblyGroup = {
    targetTurnKey: u2.id,
    contributingTurnKeys: [u1.id, u2.id],
  };

  const targetGroup: SuggestionTargetTurn = buildTargetTurnFromGroup(
    [t1, t2],
    utterances,
  );
  assert.equal(targetGroup.turnKey, "1:1");
  assert.equal(targetGroup.startTurnNumber, 1);
  assert.equal(targetGroup.turnNumber, 2);
  assert.deepEqual(targetGroup.contributingTurnKeys, ["1:0", "1:1"]);

  // Stage & confirm draft targeting the assembled group
  const guard = createDraftGuard();
  const staged = guard.stage("cand-1", "Yes, 7pm works well.", targetGroup);
  assert.ok(staged);
  const confirmed = guard.consumeForConfirmation("1:2", "12:00:10");
  assert.ok(confirmed);
  assert.match(confirmed.turnKey, /::after::1:1$/);

  // Chronological merge preserves raw u1, u2 untouched and anchors confirmed reply right after u2
  const allFinal = buildAllFinalTurns(utterances, [confirmed]);
  assert.deepEqual(
    allFinal.map((t) => `${t.role}:${t.turnKey}`),
    ["speaker:1:0", "speaker:1:1", `user:${confirmed.turnKey}`, "speaker:1:2"],
  );

  // Evaluation projection collapses [1:0, 1:1] into one logical turn without duplicating fragments
  const evalTurns = buildEvaluationTurns(allFinal, [group]);
  assert.deepEqual(
    evalTurns.map((t) => ({ role: t.role, key: t.turnKey, text: t.text })),
    [
      {
        role: "speaker",
        key: "1:1",
        text: "When I got home can we talk tonight?",
      },
      {
        role: "user",
        key: confirmed.turnKey,
        text: "Yes, 7pm works well.",
      },
      {
        role: "speaker",
        key: "1:2",
        text: "What time works for you?",
      },
    ],
  );

  const history = buildHistoryForSuggestionRequest(
    evalTurns,
    new Map<string, string>(),
    { hasContextSummary: false },
  );
  assert.equal(history.length, 3);

  // Confirming a draft anchored to an older fragment clears group suggestions when active,
  // while leaving newer unrelated target suggestions intact
  const groupView: SuggestionViewSnapshot = {
    status: "ready",
    targetTurn: targetGroup,
    suggestionsTurn: targetGroup,
    suggestions: [
      { id: "cand-1", rank: 1, text: "Yes, 7pm works well.", relevanceScore: 0.9 },
    ],
    opportunityReason: "Direct question.",
    error: null,
    selectedResponse: "Yes, 7pm works well.",
    selectedDraftTargetTurn: targetGroup,
  };
  const clearedGroupView = resolveConfirmedDraftView({
    prev: groupView,
    activeRequestTurnKey: null,
    answeredTurnKey: "1:1",
  });
  assert.equal(clearedGroupView.shouldClearAnsweredSuggestions, true);
  assert.equal(clearedGroupView.nextView.status, "no_opportunity");
  assert.deepEqual(clearedGroupView.nextView.suggestions, []);

  // Newer turn (u3) suggestions remain intact when confirming an earlier group draft
  const target3 = buildTargetTurnFromGroup([toTurn(u3)], utterances);
  const newerView: SuggestionViewSnapshot = {
    ...groupView,
    targetTurn: target3,
    suggestionsTurn: target3,
  };
  const preservedNewer = resolveConfirmedDraftView({
    prev: newerView,
    activeRequestTurnKey: null,
    answeredTurnKey: "1:1",
  });
  assert.equal(preservedNewer.shouldClearAnsweredSuggestions, false);
  assert.equal(preservedNewer.nextView.status, "ready");
  assert.equal(preservedNewer.nextView.suggestionsTurn?.turnKey, "1:2");
});
