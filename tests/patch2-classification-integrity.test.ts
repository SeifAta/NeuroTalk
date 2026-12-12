import test from "node:test";
import assert from "node:assert/strict";
import type { FinalizedUtterance } from "../src/types/transcription.ts";
import type {
  ConversationContextSummary,
  ConversationTurn,
  SpeakerRoleOverrides,
  SuggestionTargetTurn,
} from "../src/types/suggestions.ts";
import {
  assessResponseOpportunity,
  buildAllFinalTurns,
  buildLiveConversationContext,
  deriveOpenPromptState,
  inspectUtteranceForEvaluation,
  reassessAfterRoleChange,
  reconcileContextSummaryForRoleChange,
} from "../src/utils/transcriptProcessing.ts";
import {
  applySpeakerRoleOverride,
  beginSuggestionEvaluationState,
  createDraftGuard,
  createSuggestionTargetTurn,
  isSuggestionResponseCurrent,
  resolveConfirmedDraftView,
  resolveSuppressedUtteranceState,
  type SuggestionViewSnapshot,
} from "../src/hooks/useResponseSuggestions.ts";

function makeTurn(
  index: number,
  text: string,
  role: "speaker" | "user" = "speaker",
): ConversationTurn {
  return {
    turnKey: `${role}-${index}`,
    role,
    text,
    timestamp: `12:00:${String(index).padStart(2, "0")}`,
    isFinal: true,
  };
}

function makeUtterance(index: number, text: string): FinalizedUtterance {
  return {
    id: `utt-${index}`,
    turnOrder: index,
    text,
    timestamp: `12:00:${String(index).padStart(2, "0")}`,
  };
}

test("P2.1 Clause-aware questions vs. declarative statements starting with Wh-/auxiliary words", () => {
  // Declarative statements starting with Wh-/aux words must NOT classify as questions
  const nonQuestions = [
    "When I got home, I felt sick.",
    "Where we stayed was really noisy.",
    "What I meant was next Tuesday.",
    "Why she left is still unclear.",
    "How he fixed it surprised everyone.",
    "Have a great weekend.",
    "Did my best today.",
    "Was a really rough morning.",
    "Had a doctor's appointment earlier.",
  ];

  for (const text of nonQuestions) {
    const inspected = inspectUtteranceForEvaluation(text);
    assert.equal(
      inspected.hasQuestionCue,
      false,
      `Expected declarative statement not to trigger hasQuestionCue: "${text}"`,
    );
    assert.equal(
      inspected.hasPromptCue,
      false,
      `Expected declarative statement not to trigger hasPromptCue: "${text}"`,
    );
  }

  // Real questions (even without trailing '?') MUST still classify as questions/prompts
  const realQuestions = [
    "What did you do today",
    "Where did you go earlier",
    "When are we leaving",
    "How much did it cost",
    "Did you have time today",
    "Are you free later",
    "Could you send that over",
    "How are things",
    "What about Thursday",
  ];

  for (const text of realQuestions) {
    const inspected = inspectUtteranceForEvaluation(text);
    assert.equal(
      inspected.hasQuestionCue || inspected.hasPromptCue,
      true,
      `Expected real unpunctuated question/prompt to trigger cue: "${text}"`,
    );
    assert.equal(
      assessResponseOpportunity(makeTurn(1, text), []).shouldEvaluate,
      true,
    );
  }
});

test("P2.2 Rhetorical, self-answered, and abandoned questions", () => {
  // Rhetorical remarks do not open prompts or trigger suggestions
  for (const text of ["Who knows.", "Isn't that crazy?", "What can you do."]) {
    const inspected = inspectUtteranceForEvaluation(text);
    assert.equal(inspected.isRhetorical, true, `Expected rhetorical: "${text}"`);
    assert.equal(assessResponseOpportunity(makeTurn(1, text), []).shouldEvaluate, false);
  }

  // Self-answered questions in a single turn stay closed
  for (const text of [
    "What time is it? Oh, it's already five.",
    "Where are my keys? Oh wait, they're in my jacket.",
  ]) {
    const inspected = inspectUtteranceForEvaluation(text);
    assert.equal(inspected.isSelfAnswered, true, `Expected self-answered: "${text}"`);
    assert.equal(assessResponseOpportunity(makeTurn(1, text), []).shouldEvaluate, false);
  }

  // Question + supporting context in the same turn remains open for the user
  const openWithContext = inspectUtteranceForEvaluation(
    "Do you want coffee? I made a fresh pot.",
  );
  assert.equal(openWithContext.hasQuestionCue, true);
  assert.equal(openWithContext.isSelfAnswered, false);

  // Mid-turn cut-off + abandonment and standalone closures ("Forget it.", "Never mind.")
  const midTurnAbandoned = inspectUtteranceForEvaluation(
    "Did you— actually never mind.",
  );
  assert.equal(midTurnAbandoned.isAbandonmentOrClosure, true);
  assert.equal(
    assessResponseOpportunity(makeTurn(1, "Did you— actually never mind."), [])
      .shouldEvaluate,
    false,
  );

  for (const closure of ["Forget it.", "Never mind.", "Doesn't matter."]) {
    const q = makeTurn(1, "What did you do today?");
    const c = makeTurn(2, closure);
    const assessment = assessResponseOpportunity(c, [q]);
    assert.equal(assessment.shouldEvaluate, false, `Closure "${closure}" should not evaluate`);
    assert.equal(
      deriveOpenPromptState([q, c]).outcome,
      "abandoned",
      `Closure "${closure}" must transition open prompt to abandoned`,
    );
    // Subsequent "Yeah." must not reopen the abandoned question
    assert.equal(
      assessResponseOpportunity(makeTurn(3, "Yeah."), [q, c]).shouldEvaluate,
      false,
    );
  }
});

test("P2.3 Open-prompt lifecycle distinguishes still_open partial threads from topic shifts, self-answers, and user resolution", () => {
  // Partial continuation/elaboration (>3 words) keeps prompt still_open
  const q1 = makeTurn(1, "Do you want to meet on Thursday?");
  const elaboration = makeTurn(2, "Because I'm free after three on Thursday.");
  const stateStillOpen = deriveOpenPromptState([q1, elaboration]);
  assert.equal(stateStillOpen.outcome, "still_open");
  assert.equal(stateStillOpen.activePromptTurn?.turnKey, q1.turnKey);

  // Explicit topic shift closes prompt cleanly
  const explicitShift = makeTurn(2, "By the way, did I tell you about my sister's cat?");
  const bareShift = makeTurn(2, "By the way, I finished that report.");
  assert.equal(deriveOpenPromptState([q1, bareShift]).outcome, "topic_shifted");
  assert.equal(deriveOpenPromptState([q1, explicitShift]).outcome, "still_open"); // new question opens!

  // Unrelated multi-word narrative closes prompt with topic_shifted
  const unrelatedStory = makeTurn(
    2,
    "My dog chased a squirrel up an oak tree this morning.",
  );
  assert.equal(deriveOpenPromptState([q1, unrelatedStory]).outcome, "topic_shifted");
  assert.equal(deriveOpenPromptState([q1, unrelatedStory]).activePromptTurn, null);

  // Self-answer across turns closes with self_answered
  const memQ = makeTurn(1, "Where did I put my phone?");
  const selfRes = makeTurn(2, "Oh wait, it's in my jacket pocket.");
  assert.equal(deriveOpenPromptState([memQ, selfRes]).outcome, "self_answered");
  assert.equal(deriveOpenPromptState([memQ, selfRes]).activePromptTurn, null);

  // Confirmed/attributed user turn closes with answered_or_resolved
  const userReply = makeTurn(2, "Thursday at three works for me.", "user");
  assert.equal(deriveOpenPromptState([q1, userReply]).outcome, "answered_or_resolved");
  assert.equal(deriveOpenPromptState([q1, userReply]).activePromptTurn, null);

  // Backchannel expiration after 2 non-prompt turns
  const ack1 = makeTurn(2, "Yeah.");
  const ack2 = makeTurn(3, "Okay.");
  assert.equal(deriveOpenPromptState([q1, ack1, ack2]).activePromptTurn, null);
});

test("P2.4 Contextual backchannels vs. substantive answers and composite greetings", () => {
  // Four categories classified explicitly
  assert.equal(
    inspectUtteranceForEvaluation("I see.").backchannelCategory,
    "passive_backchannel",
  );
  assert.equal(
    inspectUtteranceForEvaluation("Yeah, that's great.").backchannelCategory,
    "phatic_reaction",
  );
  assert.equal(
    inspectUtteranceForEvaluation("Yeah.").backchannelCategory,
    "confirm_or_ack_token",
  );
  assert.equal(
    inspectUtteranceForEvaluation("Yeah, I'm fine.").backchannelCategory,
    "routine_status_reply",
  );

  // Passive & phatic backchannels stay local even after statements/questions
  const ynQ = makeTurn(1, "Did you go to the clinic?");
  assert.equal(assessResponseOpportunity(makeTurn(2, "I see."), [ynQ]).shouldEvaluate, false);
  assert.equal(
    assessResponseOpportunity(makeTurn(2, "Yeah, that's great."), [ynQ]).shouldEvaluate,
    false,
  );
  // Conservative default: minimal "Yeah." after yes/no question stays local
  assert.equal(assessResponseOpportunity(makeTurn(2, "Yeah."), [ynQ]).shouldEvaluate, false);

  // Explicit prompt/confirmation nudge ("Right.") right after proposal still evaluates
  const proposal = makeTurn(1, "Did you want to meet at noon?");
  assert.equal(
    assessResponseOpportunity(makeTurn(2, "Right."), [proposal]).shouldEvaluate,
    true,
  );

  // Utterances with a new question or meaningful content are NOT suppressed
  assert.equal(
    assessResponseOpportunity(
      makeTurn(2, "Yeah, that's great. When are we meeting?"),
      [ynQ],
    ).shouldEvaluate,
    true,
  );
  assert.equal(
    assessResponseOpportunity(
      makeTurn(2, "Yes, I went to the clinic earlier this morning."),
      [ynQ],
    ).shouldEvaluate,
    true,
  );

  // Composite greeting preserved
  assert.equal(
    assessResponseOpportunity(makeTurn(2, "Yeah, I'm fine."), [
      makeTurn(1, "How are you?"),
    ]).shouldEvaluate,
    false,
  );
  assert.equal(
    assessResponseOpportunity(makeTurn(2, "I'm fine. How are you?"), [
      makeTurn(1, "How are you?"),
    ]).shouldEvaluate,
    true,
  );
  assert.equal(
    assessResponseOpportunity(makeTurn(3, "Not bad."), [
      makeTurn(1, "How are you?"),
      makeTurn(2, "I'm fine. How are you?"),
    ]).shouldEvaluate,
    false,
  );
});

test("P2.5 Immediate suggestion clearing, draft preservation, late response rejection, and confirmation anchoring", () => {
  const u4 = makeUtterance(4, "Do you want coffee?");
  const u5 = makeUtterance(5, "Or would you prefer tea?");
  const u6 = makeUtterance(6, "We also have sparkling water.");
  const target4: SuggestionTargetTurn = createSuggestionTargetTurn(
    { turnKey: u4.id, text: u4.text, timestamp: u4.timestamp },
    [u4],
  );
  const target5: SuggestionTargetTurn = createSuggestionTargetTurn(
    { turnKey: u5.id, text: u5.text, timestamp: u5.timestamp },
    [u4, u5],
  );

  // 1. User stages an edited draft for Turn 4
  const guard = createDraftGuard();
  const staged = guard.stage("custom-opaque-cand-id", "Coffee sounds great.", target4);
  assert.equal(staged?.targetTurn?.turnKey, "utt-4");

  // 2. Starting evaluation for Turn 5 immediately clears stale suggestions & reason
  //    while preserving the actively selected/edited draft and its targetTurn!
  const prevView: SuggestionViewSnapshot = {
    status: "ready",
    targetTurn: target4,
    suggestionsTurn: target4,
    suggestions: [
      { id: "opaque-1", rank: 1, text: "Coffee, please.", relevanceScore: 0.9 },
    ],
    opportunityReason: "Direct question.",
    error: null,
    selectedResponse: "Coffee sounds great.",
    selectedDraftTargetTurn: target4,
  };
  const evaluatingView = beginSuggestionEvaluationState(prevView, target5);
  assert.equal(evaluatingView.status, "evaluating");
  assert.deepEqual(evaluatingView.suggestions, []);
  assert.equal(evaluatingView.suggestionsTurn, null);
  assert.equal(evaluatingView.opportunityReason, null);
  assert.equal(evaluatingView.targetTurn?.turnKey, "utt-5");
  assert.equal(evaluatingView.selectedResponse, "Coffee sounds great.");
  assert.equal(evaluatingView.selectedDraftTargetTurn?.turnKey, "utt-4");

  // 3. Delayed response from seq 1 / utt-4 cannot overwrite seq 2 / utt-5
  assert.equal(
    isSuggestionResponseCurrent({
      aborted: false,
      activeSeq: 2,
      responseSeq: 1,
      activeTargetTurnKey: "utt-5",
      responseTargetTurnKey: "utt-4",
    }),
    false,
  );
  assert.equal(
    isSuggestionResponseCurrent({
      aborted: false,
      activeSeq: 2,
      responseSeq: 2,
      activeTargetTurnKey: "utt-5",
      responseTargetTurnKey: "utt-4",
    }),
    false,
  );
  assert.equal(
    isSuggestionResponseCurrent({
      aborted: false,
      activeSeq: 2,
      responseSeq: 2,
      activeTargetTurnKey: "utt-5",
      responseTargetTurnKey: "utt-5",
    }),
    true,
  );

  // 4. Confirming the draft after Turn 5 and Turn 6 arrived still anchors to Turn 4
  //    using staged.targetTurn (without parsing candidate IDs!)
  const confirmed = guard.consumeForConfirmation("utt-6", "12:00:10");
  assert.ok(confirmed);
  assert.match(confirmed.turnKey, /::after::utt-4$/);

  const merged = buildAllFinalTurns([u4, u5, u6], [confirmed]);
  assert.deepEqual(
    merged.map((t) => `${t.role}:${t.turnKey}`),
    [
      "speaker:utt-4",
      `user:${confirmed.turnKey}`,
      "speaker:utt-5",
      "speaker:utt-6",
    ],
  );
});

test("P2.6 Manual speaker role override, undo, duplicate prevention, and context-summary consistency", () => {
  const u1 = makeUtterance(1, "Did you hear what happened at the club?");
  const u2 = makeUtterance(2, "Uh, No, I didn't hear. Can you tell me more?");
  const utterances = [u1, u2];
  const target2 = createSuggestionTargetTurn(
    { turnKey: u2.id, text: u2.text, timestamp: u2.timestamp },
    utterances,
  );

  const initialSummary: ConversationContextSummary = {
    currentTopic: "Club conversation",
    summaryLine: 'Speaker noted: "Uh, No, I didn\'t hear. Can you tell me more?"',
    discussionPoints: [
      'Speaker noted: "Did you hear what happened at the club?"',
      'Speaker noted: "Uh, No, I didn\'t hear. Can you tell me more?"',
    ],
  };

  const view: SuggestionViewSnapshot = {
    status: "ready",
    targetTurn: target2,
    suggestionsTurn: target2,
    suggestions: [
      { id: "utt-2:cand:1", rank: 1, text: "Sure, let me explain.", relevanceScore: 0.9 },
      { id: "utt-2:cand:2", rank: 2, text: "Yes, it was pretty busy.", relevanceScore: 0.8 },
      { id: "utt-2:cand:3", rank: 3, text: "I can tell you later.", relevanceScore: 0.7 },
    ],
    opportunityReason: "Direct question detected.",
    error: null,
    selectedResponse: null,
    selectedDraftTargetTurn: null,
  };

  // Mark u2 as user speech
  const overrides: SpeakerRoleOverrides = {};
  const overrideResult = applySpeakerRoleOverride({
    utterance: u2,
    utterances,
    userTurns: [],
    roleOverrides: overrides,
    contextSummary: initialSummary,
    view,
    activeRequestTurnKey: "utt-2",
  });

  assert.equal(overrideResult.nextRole, "user");
  assert.equal(overrideResult.nextRoleOverrides["utt-2"], "user");
  assert.equal(overrideResult.shouldCancelActiveRequest, true);
  assert.deepEqual(overrideResult.nextView.suggestions, []);
  assert.equal(overrideResult.nextView.status, "no_opportunity");

  // Raw transcript text is untouched and utterance appears ONCE (no duplicates)
  assert.equal(u2.text, "Uh, No, I didn't hear. Can you tell me more?");
  assert.equal(overrideResult.allTurns.length, 2);
  assert.deepEqual(
    overrideResult.allTurns.map((t) => ({ key: t.turnKey, role: t.role, text: t.text })),
    [
      { key: "utt-1", role: "speaker", text: u1.text },
      { key: "utt-2", role: "user", text: u2.text },
    ],
  );

  // Open prompt from u1 is now closed (answered_or_resolved) because u2 is role "user"
  assert.equal(
    deriveOpenPromptState(overrideResult.allTurns).outcome,
    "answered_or_resolved",
  );
  assert.equal(deriveOpenPromptState(overrideResult.allTurns).activePromptTurn, null);

  // Context summary reconciled cleanly without duplicating u2
  assert.ok(overrideResult.nextContextSummary);
  const matchingPoints = overrideResult.nextContextSummary.discussionPoints.filter((p) =>
    p.includes("didn't hear"),
  );
  assert.equal(matchingPoints.length, 1);
  assert.match(matchingPoints[0], /^User confirmed:/);
  assert.match(overrideResult.nextContextSummary.summaryLine, /User replied:/);

  // Live context reflects role override cleanly
  const liveAfterOverride = buildLiveConversationContext(
    utterances,
    [],
    "",
    overrideResult.nextRoleOverrides,
  );
  assert.equal(liveAfterOverride.turns[1].role, "user");

  // Undo restores speaker role and reconciles context summary cleanly
  const undoResult = applySpeakerRoleOverride({
    utterance: u2,
    utterances,
    userTurns: [],
    roleOverrides: overrideResult.nextRoleOverrides,
    contextSummary: overrideResult.nextContextSummary,
    view: overrideResult.nextView,
    activeRequestTurnKey: null,
  });

  assert.equal(undoResult.nextRole, "speaker");
  assert.equal(undoResult.nextRoleOverrides["utt-2"], undefined);
  assert.equal(undoResult.allTurns[1].role, "speaker");
  const restoredPoints =
    undoResult.nextContextSummary?.discussionPoints.filter((p) =>
      p.includes("didn't hear"),
    ) ?? [];
  assert.equal(restoredPoints.length, 1);
  assert.match(restoredPoints[0], /^Speaker noted:/);
  assert.doesNotMatch(undoResult.nextContextSummary?.summaryLine ?? "", /User replied:/);

  // Reconcile helper stays deduplicated across repeated toggles
  const manualRecheck = reconcileContextSummaryForRoleChange(
    undoResult.nextContextSummary,
    undoResult.allTurns[1],
    undoResult.allTurns,
  );
  assert.equal(
    manualRecheck?.discussionPoints.filter((p) => p.includes("didn't hear")).length,
    1,
  );
});

test("P2.7 Best recent conversation scenario regression replay (greetings, temporal correction, abandonment, backchannels, and attribution)", () => {
  const script: Array<{
    text: string;
    manualUser?: boolean;
    expectedShouldEvaluate: boolean;
    expectedPromptActiveAfter?: boolean;
  }> = [
    { text: "How are you?", expectedShouldEvaluate: true, expectedPromptActiveAfter: true },
    { text: "Yeah, I'm fine.", expectedShouldEvaluate: false, expectedPromptActiveAfter: false },
    { text: "I'm fine. How are you?", expectedShouldEvaluate: true, expectedPromptActiveAfter: true },
    { text: "Not bad.", expectedShouldEvaluate: false, expectedPromptActiveAfter: false },
    { text: "Yesterday I went to the club to play football.", expectedShouldEvaluate: true, expectedPromptActiveAfter: false },
    {
      text: "Uh, No, I didn't hear. Can you tell me more?",
      manualUser: true,
      expectedShouldEvaluate: false,
      expectedPromptActiveAfter: false,
    },
    { text: "When I got home, I felt sick.", expectedShouldEvaluate: true, expectedPromptActiveAfter: false },
    { text: "Yeah, that's great.", expectedShouldEvaluate: false, expectedPromptActiveAfter: false },
    { text: "Did you— actually never mind.", expectedShouldEvaluate: false, expectedPromptActiveAfter: false },
    { text: "What did you do today?", expectedShouldEvaluate: true, expectedPromptActiveAfter: true },
    { text: "Forget it.", expectedShouldEvaluate: false, expectedPromptActiveAfter: false },
    { text: "Yeah.", expectedShouldEvaluate: false, expectedPromptActiveAfter: false },
    { text: "So I have to call you just tomorrow.", expectedShouldEvaluate: true, expectedPromptActiveAfter: false },
    { text: "Okay, thank you.", expectedShouldEvaluate: false, expectedPromptActiveAfter: false },
  ];

  const history: ConversationTurn[] = [];
  for (let i = 0; i < script.length; i += 1) {
    const step = script[i];
    const turn: ConversationTurn = {
      turnKey: `replay-${i + 1}`,
      role: step.manualUser ? "user" : "speaker",
      text: step.text,
      timestamp: `12:01:${String(i).padStart(2, "0")}`,
      isFinal: true,
    };

    const assessment = assessResponseOpportunity(turn, history);
    assert.equal(
      assessment.shouldEvaluate,
      step.expectedShouldEvaluate,
      `Step ${i + 1} ("${step.text}") expected shouldEvaluate=${step.expectedShouldEvaluate}, got ${assessment.shouldEvaluate} (${assessment.reason})`,
    );

    history.push(turn);
    if (step.expectedPromptActiveAfter !== undefined) {
      const promptAfter = deriveOpenPromptState(history);
      assert.equal(
        promptAfter.activePromptTurn !== null,
        step.expectedPromptActiveAfter,
        `Step ${i + 1} ("${step.text}") promptActiveAfter mismatch (outcome=${promptAfter.outcome})`,
      );
    }
  }
});

test("P2.8 Suppressed-utterance persistence: single backchannel/filler preserves open target; second backchannel & abandonment clear it", () => {
  const u1 = makeUtterance(1, "Do you want to meet on Thursday?");
  const u2 = makeUtterance(2, "I see.");
  const u3 = makeUtterance(3, "Uh-huh.");
  const uAbandon = makeUtterance(2, "Forget it.");
  const uFiller = makeUtterance(2, "Um.");

  const t1: ConversationTurn = {
    turnKey: u1.id,
    role: "speaker",
    text: u1.text,
    timestamp: u1.timestamp,
    isFinal: true,
  };
  const t2: ConversationTurn = {
    turnKey: u2.id,
    role: "speaker",
    text: u2.text,
    timestamp: u2.timestamp,
    isFinal: true,
  };
  const t3: ConversationTurn = {
    turnKey: u3.id,
    role: "speaker",
    text: u3.text,
    timestamp: u3.timestamp,
    isFinal: true,
  };
  const tAbandon: ConversationTurn = {
    turnKey: uAbandon.id,
    role: "speaker",
    text: uAbandon.text,
    timestamp: uAbandon.timestamp,
    isFinal: true,
  };
  const tFiller: ConversationTurn = {
    turnKey: uFiller.id,
    role: "speaker",
    text: uFiller.text,
    timestamp: uFiller.timestamp,
    isFinal: true,
  };

  const target1 = createSuggestionTargetTurn(t1, [u1]);
  const readyView: SuggestionViewSnapshot = {
    status: "ready",
    targetTurn: target1,
    suggestionsTurn: target1,
    suggestions: [
      { id: "utt-1:cand:1", rank: 1, text: "Yes, Thursday works.", relevanceScore: 0.9 },
      { id: "utt-1:cand:2", rank: 2, text: "What time works best?", relevanceScore: 0.85 },
      { id: "utt-1:cand:3", rank: 3, text: "Let me check my calendar.", relevanceScore: 0.8 },
    ],
    opportunityReason: "Direct question.",
    error: null,
    selectedResponse: null,
    selectedDraftTargetTurn: null,
  };

  // 1. First listener backchannel preserves open-question suggestions
  const a2 = assessResponseOpportunity(t2, [t1]);
  assert.equal(a2.shouldEvaluate, false);
  const afterOneBackchannel = resolveSuppressedUtteranceState({
    prev: readyView,
    activeRequestTurnKey: null,
    latestTurn: t2,
    priorTurns: [t1],
    utterances: [u1, u2],
    assessment: a2,
  });
  assert.equal(afterOneBackchannel.preserveExistingTarget, true);
  assert.equal(afterOneBackchannel.shouldAbortActiveRequest, false);
  assert.equal(afterOneBackchannel.nextView.status, "ready");
  assert.equal(afterOneBackchannel.nextView.suggestions.length, 3);
  assert.equal(afterOneBackchannel.nextView.suggestionsTurn?.turnKey, "utt-1");

  // 1b. Pure filler during an in-flight evaluation preserves the active request
  const evaluatingView: SuggestionViewSnapshot = {
    ...readyView,
    status: "evaluating",
    suggestionsTurn: null,
    suggestions: [],
    opportunityReason: null,
  };
  const aFiller = assessResponseOpportunity(tFiller, [t1]);
  const afterFillerDuringEval = resolveSuppressedUtteranceState({
    prev: evaluatingView,
    activeRequestTurnKey: "utt-1",
    latestTurn: tFiller,
    priorTurns: [t1],
    utterances: [u1, uFiller],
    assessment: aFiller,
  });
  assert.equal(afterFillerDuringEval.preserveExistingTarget, true);
  assert.equal(afterFillerDuringEval.shouldAbortActiveRequest, false);
  assert.equal(afterFillerDuringEval.nextView.status, "evaluating");

  // 2. Second consecutive backchannel expires the open prompt target
  const a3 = assessResponseOpportunity(t3, [t1, t2]);
  assert.equal(a3.shouldEvaluate, false);
  const afterTwoBackchannels = resolveSuppressedUtteranceState({
    prev: afterOneBackchannel.nextView,
    activeRequestTurnKey: null,
    latestTurn: t3,
    priorTurns: [t1, t2],
    utterances: [u1, u2, u3],
    assessment: a3,
  });
  assert.equal(afterTwoBackchannels.preserveExistingTarget, false);
  assert.equal(afterTwoBackchannels.shouldAbortActiveRequest, true);
  assert.equal(afterTwoBackchannels.nextView.status, "no_opportunity");
  assert.deepEqual(afterTwoBackchannels.nextView.suggestions, []);
  assert.equal(afterTwoBackchannels.nextView.suggestionsTurn, null);

  // 3. Explicit abandonment immediately clears existing suggestions
  const aAbandon = assessResponseOpportunity(tAbandon, [t1]);
  assert.equal(aAbandon.shouldEvaluate, false);
  const afterAbandon = resolveSuppressedUtteranceState({
    prev: readyView,
    activeRequestTurnKey: null,
    latestTurn: tAbandon,
    priorTurns: [t1],
    utterances: [u1, uAbandon],
    assessment: aAbandon,
  });
  assert.equal(afterAbandon.preserveExistingTarget, false);
  assert.equal(afterAbandon.shouldAbortActiveRequest, true);
  assert.equal(afterAbandon.nextView.status, "no_opportunity");
  assert.deepEqual(afterAbandon.nextView.suggestions, []);
});

test("P2.9 Draft invalidation on role override vs. preservation of unrelated drafts and confirmed-reply cleanup", () => {
  const u1 = makeUtterance(1, "Do you want coffee?");
  const u2 = makeUtterance(2, "We also have sparkling water.");
  const target1 = createSuggestionTargetTurn(
    { turnKey: u1.id, text: u1.text, timestamp: u1.timestamp },
    [u1],
  );
  const target2 = createSuggestionTargetTurn(
    { turnKey: u2.id, text: u2.text, timestamp: u2.timestamp },
    [u1, u2],
  );

  // Scenario A: Draft anchored to utt-1 while UI moved on to utt-2.
  // Marking utt-1 as mine invalidates the staged draft without touching utt-2's suggestions.
  const viewWithDraftOnTurn1: SuggestionViewSnapshot = {
    status: "ready",
    targetTurn: target2,
    suggestionsTurn: target2,
    suggestions: [
      { id: "utt-2:cand:1", rank: 1, text: "Sparkling water is fine.", relevanceScore: 0.9 },
      { id: "utt-2:cand:2", rank: 2, text: "Just water, thanks.", relevanceScore: 0.8 },
      { id: "utt-2:cand:3", rank: 3, text: "No thank you.", relevanceScore: 0.7 },
    ],
    opportunityReason: "Substantive statement.",
    error: null,
    selectedResponse: "Coffee sounds great.",
    selectedDraftTargetTurn: target1,
  };

  const markTurn1Mine = applySpeakerRoleOverride({
    utterance: u1,
    utterances: [u1, u2],
    userTurns: [],
    roleOverrides: {},
    contextSummary: null,
    view: viewWithDraftOnTurn1,
    activeRequestTurnKey: null,
  });
  assert.equal(markTurn1Mine.shouldClearStagedDraft, true);
  assert.equal(markTurn1Mine.shouldCancelActiveRequest, false);
  assert.equal(markTurn1Mine.nextView.selectedResponse, null);
  assert.equal(markTurn1Mine.nextView.selectedDraftTargetTurn, null);
  assert.equal(markTurn1Mine.nextView.status, "ready");
  assert.equal(markTurn1Mine.nextView.suggestions.length, 3);

  // Scenario B: Marking utt-2 as mine preserves the unrelated draft anchored to utt-1
  const markTurn2Mine = applySpeakerRoleOverride({
    utterance: u2,
    utterances: [u1, u2],
    userTurns: [],
    roleOverrides: {},
    contextSummary: null,
    view: viewWithDraftOnTurn1,
    activeRequestTurnKey: null,
  });
  assert.equal(markTurn2Mine.shouldClearStagedDraft, false);
  assert.equal(markTurn2Mine.shouldCancelActiveRequest, true);
  assert.equal(markTurn2Mine.nextView.selectedResponse, "Coffee sounds great.");
  assert.equal(markTurn2Mine.nextView.selectedDraftTargetTurn?.turnKey, "utt-1");

  // Scenario C: Confirming a draft clears suggestions for the answered target (utt-1),
  // but preserves suggestions belonging to a newer target (utt-2)
  const confirmedSameTarget = resolveConfirmedDraftView({
    prev: {
      ...viewWithDraftOnTurn1,
      targetTurn: target1,
      suggestionsTurn: target1,
    },
    activeRequestTurnKey: null,
    answeredTurnKey: "utt-1",
  });
  assert.equal(confirmedSameTarget.shouldClearAnsweredSuggestions, true);
  assert.equal(confirmedSameTarget.nextView.status, "no_opportunity");
  assert.deepEqual(confirmedSameTarget.nextView.suggestions, []);
  assert.equal(confirmedSameTarget.nextView.suggestionsTurn, null);
  assert.equal(confirmedSameTarget.nextView.selectedResponse, null);

  const confirmedOlderTargetWhileTurn2Ready = resolveConfirmedDraftView({
    prev: viewWithDraftOnTurn1,
    activeRequestTurnKey: null,
    answeredTurnKey: "utt-1",
  });
  assert.equal(confirmedOlderTargetWhileTurn2Ready.shouldClearAnsweredSuggestions, false);
  assert.equal(confirmedOlderTargetWhileTurn2Ready.shouldAbortActiveRequest, false);
  assert.equal(confirmedOlderTargetWhileTurn2Ready.nextView.status, "ready");
  assert.equal(confirmedOlderTargetWhileTurn2Ready.nextView.suggestions.length, 3);
  assert.equal(confirmedOlderTargetWhileTurn2Ready.nextView.suggestionsTurn?.turnKey, "utt-2");
  assert.equal(confirmedOlderTargetWhileTurn2Ready.nextView.selectedResponse, null);
  assert.equal(confirmedOlderTargetWhileTurn2Ready.nextView.selectedDraftTargetTurn, null);
});

test("P2.10 Dependent-turn suffix reassessment after restoring an earlier speaker override", () => {
  const u1 = makeUtterance(1, "Did you want to meet at noon?");
  const u2 = makeUtterance(2, "Right.");
  const initialSummary: ConversationContextSummary = {
    currentTopic: "Lunch meeting",
    summaryLine: 'Speaker noted: "Right." User replied: "Did you want to meet at noon?".',
    discussionPoints: [
      'User confirmed: "Did you want to meet at noon?"',
      'Speaker noted: "Right."',
    ],
  };

  // While u1 was marked as user speech, u2 ("Right.") was suppressed as confirm_or_ack_token
  const turnsWhileOverridden = buildAllFinalTurns([u1, u2], [], { "utt-1": "user" });
  assert.equal(assessResponseOpportunity(turnsWhileOverridden[1], [turnsWhileOverridden[0]]).shouldEvaluate, false);

  // Restoring u1 back to speaker speech via undo must reassess the suffix (u2) without
  // duplicating turns or context-summary entries
  const undoResult = applySpeakerRoleOverride({
    utterance: u1,
    utterances: [u1, u2],
    userTurns: [],
    roleOverrides: { "utt-1": "user" },
    contextSummary: initialSummary,
    view: {
      status: "no_opportunity",
      targetTurn: createSuggestionTargetTurn(turnsWhileOverridden[1], [u1, u2]),
      suggestionsTurn: null,
      suggestions: [],
      opportunityReason: "Suppressed while earlier turn was user speech.",
      error: null,
      selectedResponse: null,
      selectedDraftTargetTurn: null,
    },
    activeRequestTurnKey: null,
  });

  assert.equal(undoResult.nextRole, "speaker");
  assert.deepEqual(
    undoResult.allTurns.map((t) => `${t.role}:${t.turnKey}`),
    ["speaker:utt-1", "speaker:utt-2"],
  );
  assert.equal(
    undoResult.nextContextSummary?.discussionPoints.filter((p) => p.includes("meet at noon")).length,
    1,
  );

  const suffixDecision = reassessAfterRoleChange(undoResult.allTurns, "utt-1");
  assert.equal(suffixDecision.action, "evaluate");
  assert.equal(suffixDecision.targetTurn.turnKey, "utt-2");

  // If u1 is an open question followed by a passive backchannel u2 ("Uh-huh."),
  // restoring u1 identifies u1 itself as the unresolved evaluation target
  const q1 = makeTurn(1, "When are we leaving?", "speaker");
  const bc2 = makeTurn(2, "Uh-huh.", "speaker");
  const backchannelSuffix = reassessAfterRoleChange([q1, bc2], q1.turnKey);
  assert.equal(backchannelSuffix.action, "evaluate");
  assert.equal(backchannelSuffix.targetTurn.turnKey, q1.turnKey);

  // If a user reply already exists after u1, no suffix re-evaluation is triggered
  const userReply = makeTurn(3, "Around four.", "user");
  const resolvedSuffix = reassessAfterRoleChange([q1, bc2, userReply], q1.turnKey);
  assert.equal(resolvedSuffix.action, "none");
});

test("P2.11 Compound hyphenated words and anchored indirect-request matching", () => {
  // Intra-word ASCII hyphens remain unified clauses
  const compoundA = inspectUtteranceForEvaluation(
    "Yeah, I heard you got twenty-five minutes.",
  );
  assert.equal(compoundA.speechAct, "declarative_statement");

  const compoundB = inspectUtteranceForEvaluation(
    "Let's schedule the follow-up meeting.",
  );
  assert.equal(compoundB.speechAct, "declarative_statement");

  const compoundQuestion = inspectUtteranceForEvaluation(
    "Do you want sugar-free coffee?",
  );
  assert.equal(compoundQuestion.speechAct, "direct_question");
  assert.equal(compoundQuestion.hasQuestionCue, true);

  const uhHuhComma = inspectUtteranceForEvaluation("Uh-huh, I see.");
  assert.equal(uhHuhComma.speechAct, "passive_backchannel");

  // Dash-based cut-offs (single trailing/spaced hyphen and double hyphen) still split as abandonments
  for (const cutoff of [
    "Did you- actually never mind.",
    "Did you - actually never mind.",
    "Did you-- actually never mind.",
  ]) {
    const inspected = inspectUtteranceForEvaluation(cutoff);
    assert.equal(
      inspected.isAbandonmentOrClosure,
      true,
      `Expected cut-off abandonment for "${cutoff}", got ${inspected.speechAct}`,
    );
  }

  // Embedded "can you" / "did you" / "have you" inside declarative clauses must NOT trigger indirect_request
  const declarativeFalsePositives = [
    "If you can you should rest.",
    "You know what I did you saw on Tuesday.",
    "Everything we have you can use tomorrow.",
    "What I did you probably heard about.",
  ];
  for (const text of declarativeFalsePositives) {
    const inspected = inspectUtteranceForEvaluation(text);
    assert.equal(
      inspected.hasQuestionCue,
      false,
      `Did not expect hasQuestionCue for "${text}"`,
    );
    assert.equal(
      inspected.hasPromptCue,
      false,
      `Did not expect hasPromptCue for "${text}"`,
    );
    assert.equal(inspected.speechAct, "declarative_statement");
  }

  // Genuine indirect requests and comma-delimited prompts continue to evaluate
  const genuineRequests = [
    "When you get home, let me know.",
    "If you have time, could you send that.",
    "I was wondering if we should reschedule.",
    "Please tell me what works for you.",
    "Can you send that over",
  ];
  for (const text of genuineRequests) {
    const inspected = inspectUtteranceForEvaluation(text);
    assert.equal(
      inspected.hasQuestionCue || inspected.hasPromptCue,
      true,
      `Expected genuine prompt/question cue for "${text}", got ${inspected.speechAct}`,
    );
    assert.equal(
      assessResponseOpportunity(makeTurn(1, text), []).shouldEvaluate,
      true,
    );
  }
});
