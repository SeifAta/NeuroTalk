import type { FinalizedUtterance } from "../types/transcription";
import type {
  ConversationContextSummary,
  ConversationTurn,
  EarlyOpportunitySignal,
  LiveConversationContext,
  OpportunityAssessment,
} from "../types/suggestions";

export const MAX_ROLLING_TURNS = 14;
export const MAX_SUMMARY_HISTORY_TURNS = 8;
export const MAX_REQUEST_HISTORY_TURNS = 24;

/**
 * Purely for evaluation/filtering inspection. Never mutates or replaces
 * stored/displayed transcript text.
 */
const FILLER_WORDS = new Set([
  "um",
  "uh",
  "uhh",
  "umm",
  "er",
  "erm",
  "ah",
  "hmm",
  "hm",
  "well",
  "like",
  "basically",
  "actually",
  "literally",
]);

const FILLER_PHRASES = [
  "you know",
  "i mean",
  "sort of",
  "kind of",
];

const SHORT_ACKNOWLEDGMENTS = new Set([
  "yeah",
  "yes",
  "yep",
  "yup",
  "no",
  "nope",
  "nah",
  "ok",
  "okay",
  "sure",
  "right",
  "true",
  "uh-huh",
  "uh huh",
  "mm-hmm",
  "mmhmm",
  "mhm",
  "gotcha",
  "alright",
  "all right",
  "fine",
  "thanks",
  "thank you",
  "cool",
  "nice",
  "good",
  "sounds good",
  "sounds great",
  "all good",
  "no problem",
  "got it",
  "makes sense",
  "for sure",
  "of course",
  "you bet",
  "no worries",
  "fair enough",
  "that works",
]);

const ROUTINE_STATUS_REPLIES = new Set([
  "i'm fine",
  "i'm good",
  "i'm okay",
  "i'm ok",
  "i'm alright",
  "i'm all right",
  "i'm doing good",
  "i'm doing well",
  "i'm doing fine",
  "i'm not bad",
  "doing good",
  "doing well",
  "doing fine",
  "doing okay",
  "doing alright",
  "not bad",
  "pretty good",
  "pretty well",
  "can't complain",
]);

const LEADING_ACK_PREFIXES = new Set([
  "yeah",
  "yes",
  "yep",
  "ok",
  "okay",
  "oh",
  "ah",
  "sure",
  "alright",
]);

const GREETING_INQUIRY_RE =
  /^(?:(?:hey|hi|hello|morning|good morning|good afternoon|good evening)\b[\s,]*)*(?:how are you(?: doing)?|how're you(?: doing)?|how's it going|how is it going|how have you been|how ya doing|what's up|how are things)[?!.\s]*$/i;

const GREETING_OPENERS = new Set([
  "hey",
  "hi",
  "hello",
  "morning",
  "good morning",
  "good afternoon",
  "good evening",
]);

const RECIPROCAL_GREETING_SUFFIX_RE =
  /(?:^|[.!?,;:\u2013\u2014-]\s*|,\s*)(?:(?:and|so)\s+)?(?:how are you(?: doing)?|how're you(?: doing)?|how's it going|how is it going|how have you been|how ya doing|how are things|how about you|what about you)[?!.\s]*$/i;

const QUESTION_STARTERS =
  /^(who|what|where|when|why|how|which|whose|whom|is|are|was|were|do|does|did|can|could|would|will|should|shall|have|has|had|may|might)\b/i;

const DIRECT_PROMPT_CUES =
  /\b(what do you think|do you want|would you like|could you|can you|are you|have you|did you|let me know|tell me|your thoughts|make sense|how are you|how're you|how are things|how's it going|how about you|what about you)\b/i;

function tokenizeWithContractions(text: string): string[] {
  return text
    .replace(/[\u2018\u2019]/g, "'")
    .replace(/[.,!?;:"()[\]{}\u2013\u2014]/g, " ")
    .split(/\s+/)
    .map((token) => token.replace(/^'+|'+$/g, ""))
    .filter(Boolean);
}

function stripLeadingNonStatusTokens(tokens: string[]): string[] {
  let start = 0;
  while (start < tokens.length) {
    const twoWord =
      start + 1 < tokens.length ? `${tokens[start]} ${tokens[start + 1]}` : "";
    if (twoWord && GREETING_OPENERS.has(twoWord)) {
      start += 2;
      continue;
    }
    if (
      GREETING_OPENERS.has(tokens[start]) ||
      LEADING_ACK_PREFIXES.has(tokens[start]) ||
      FILLER_WORDS.has(tokens[start])
    ) {
      start += 1;
      continue;
    }
    break;
  }
  return tokens.slice(start);
}

function isRoutineGreetingPrefix(prefix: string): boolean {
  const rawTokens = tokenizeWithContractions(prefix.toLowerCase());
  if (rawTokens.length === 0) return false;

  const strippedFromFront = stripLeadingNonStatusTokens(rawTokens);
  if (strippedFromFront.length === 0) {
    return true;
  }

  const candidate = strippedFromFront.join(" ");
  if (
    ROUTINE_STATUS_REPLIES.has(candidate) ||
    SHORT_ACKNOWLEDGMENTS.has(candidate)
  ) {
    return true;
  }

  const filtered = strippedFromFront.filter((t) => !FILLER_WORDS.has(t));
  if (filtered.length === 0) return true;
  const filteredCandidate = filtered.join(" ");
  return (
    ROUTINE_STATUS_REPLIES.has(filteredCandidate) ||
    SHORT_ACKNOWLEDGMENTS.has(filteredCandidate)
  );
}

export function isRoutineGreetingInquiryTurn(rawText: string): boolean {
  const normalized = rawText.trim().replace(/[\u2018\u2019]/g, "'");
  if (!normalized) return false;
  if (GREETING_INQUIRY_RE.test(normalized)) {
    return true;
  }

  const match = RECIPROCAL_GREETING_SUFFIX_RE.exec(normalized);
  if (!match) return false;

  const prefix = normalized.slice(0, match.index).trim();
  if (!prefix) return false;

  return isRoutineGreetingPrefix(prefix);
}

/**
 * Produces an evaluation-only view of an utterance by stripping punctuation
 * and filler words while keeping contractions (e.g. "I'm") as single units.
 * Original transcript strings remain untouched everywhere in UI and history.
 */
export function inspectUtteranceForEvaluation(rawText: string): {
  trimmedRaw: string;
  strippedWithoutFillers: string;
  contentWords: string[];
  isPureFiller: boolean;
  isShortAcknowledgment: boolean;
  isRoutineStatusReply: boolean;
  hasQuestionCue: boolean;
  hasPromptCue: boolean;
} {
  const trimmedRaw = rawText.trim();
  let working = trimmedRaw.toLowerCase().replace(/[\u2018\u2019]/g, "'");

  for (const phrase of FILLER_PHRASES) {
    const escaped = phrase.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
    working = working.replace(new RegExp(`\\b${escaped}\\b`, "gi"), " ");
  }

  const rawTokens = tokenizeWithContractions(working);
  const contentWords = rawTokens.filter((token) => !FILLER_WORDS.has(token));
  const strippedWithoutFillers = contentWords.join(" ").trim();

  const isPureFiller = rawTokens.length > 0 && contentWords.length === 0;
  const hasQuestionCue =
    trimmedRaw.includes("?") || QUESTION_STARTERS.test(strippedWithoutFillers);
  const hasPromptCue = DIRECT_PROMPT_CUES.test(trimmedRaw);

  const normalizedRawNoEndPunct = trimmedRaw
    .toLowerCase()
    .replace(/[\u2018\u2019]/g, "'")
    .replace(/[.!,?]+$/g, "")
    .trim();

  const tailAfterPrefix =
    contentWords.length >= 2 && LEADING_ACK_PREFIXES.has(contentWords[0])
      ? contentWords.slice(1).join(" ")
      : "";

  const rawLeadingStripped = stripLeadingNonStatusTokens(rawTokens).join(" ");

  const isRoutineStatusReply =
    !hasQuestionCue &&
    !hasPromptCue &&
    (ROUTINE_STATUS_REPLIES.has(strippedWithoutFillers) ||
      ROUTINE_STATUS_REPLIES.has(normalizedRawNoEndPunct) ||
      (rawLeadingStripped.length > 0 &&
        ROUTINE_STATUS_REPLIES.has(rawLeadingStripped)) ||
      (tailAfterPrefix.length > 0 &&
        ROUTINE_STATUS_REPLIES.has(tailAfterPrefix)));

  const isShortAcknowledgment =
    !hasQuestionCue &&
    !hasPromptCue &&
    contentWords.length > 0 &&
    (SHORT_ACKNOWLEDGMENTS.has(strippedWithoutFillers) ||
      SHORT_ACKNOWLEDGMENTS.has(normalizedRawNoEndPunct) ||
      (tailAfterPrefix.length > 0 && SHORT_ACKNOWLEDGMENTS.has(tailAfterPrefix)));

  return {
    trimmedRaw,
    strippedWithoutFillers,
    contentWords,
    isPureFiller,
    isShortAcknowledgment,
    isRoutineStatusReply,
    hasQuestionCue,
    hasPromptCue,
  };
}

/**
 * Pure helper to classify a developing partial utterance without mutating it.
 */
export function classifyPartialSignal(rawPartial: string): EarlyOpportunitySignal {
  const trimmed = rawPartial.trim();
  if (!trimmed) return "none";

  const inspection = inspectUtteranceForEvaluation(trimmed);
  if (inspection.hasQuestionCue) {
    return "developing_question";
  }
  if (inspection.hasPromptCue) {
    return "developing_request";
  }
  if (inspection.contentWords.length >= 3) {
    return "developing_statement";
  }
  return "none";
}

/**
 * Merges finalized speaker utterances, user-confirmed responses, and at most one
 * active partial transcript into a single chronological rolling conversation
 * history. Partial and finalized versions of the same active utterance share
 * one turn slot and never become duplicate turns.
 */
export function buildLiveConversationContext(
  finalizedUtterances: FinalizedUtterance[],
  userTurns: ConversationTurn[],
  partialTranscript: string,
): LiveConversationContext {
  const mergedFinalTurns = buildAllFinalTurns(finalizedUtterances, userTurns);

  const trimmedPartial = partialTranscript.trim();
  const hasActivePartial = trimmedPartial.length > 0;

  // Avoid creating a duplicate turn if the active partial matches the latest
  // finalized utterance that just landed.
  const latestFinal = mergedFinalTurns[mergedFinalTurns.length - 1];
  const isDuplicateOfLatestFinal =
    hasActivePartial &&
    latestFinal?.role === "speaker" &&
    latestFinal.text === trimmedPartial;

  const turns = mergedFinalTurns.slice(-MAX_ROLLING_TURNS);
  let earlySignal: EarlyOpportunitySignal = "none";

  if (hasActivePartial && !isDuplicateOfLatestFinal) {
    earlySignal = classifyPartialSignal(trimmedPartial);

    const partialTurn: ConversationTurn = {
      turnKey: "active-partial-turn",
      role: "speaker",
      text: trimmedPartial,
      timestamp: "Live",
      isFinal: false,
    };

    return {
      turns: [...turns.slice(-(MAX_ROLLING_TURNS - 1)), partialTurn],
      hasActivePartial: true,
      activePartialText: trimmedPartial,
      earlySignal,
    };
  }

  return {
    turns,
    hasActivePartial: false,
    activePartialText: "",
    earlySignal,
  };
}

/**
 * Finds whether there is still an *active* unanswered question or prompt in
 * prior turns. Scanning stops if the user already replied, or if a newer
 * non-question substantive speaker turn shifted the topic past an earlier
 * unanswered question.
 */
function getActiveOpenPromptTurn(
  priorTurns: ConversationTurn[],
): ConversationTurn | null {
  const recentWindow = priorTurns.slice(-5);
  for (let i = recentWindow.length - 1; i >= 0; i -= 1) {
    const turn = recentWindow[i];
    if (turn.role === "user") {
      return null;
    }

    const inspect = inspectUtteranceForEvaluation(turn.text);
    if (!inspect.trimmedRaw || inspect.isPureFiller) {
      continue;
    }

    if (inspect.hasQuestionCue || inspect.hasPromptCue) {
      return turn;
    }

    // If the most recent substantive speaker turn is a declarative statement or
    // narrative rather than a question/prompt, any older question before it has
    // already been superseded by continuing speech or a topic shift.
    if (
      !inspect.isShortAcknowledgment &&
      !inspect.isRoutineStatusReply &&
      inspect.contentWords.length >= 3
    ) {
      return null;
    }
  }
  return null;
}

/**
 * Context-aware check for whether a finalized speaker utterance warrants
 * evaluating response suggestions with Gemini.
 *
 * Crucially:
 * - Short acknowledgments ("yeah", "okay", "sure", "right") are NEVER removed
 *   from conversation history, and they ARE evaluated when an active open
 *   question, confirmation check, or proposal precedes them.
 * - Routine greeting/status replies ("Yeah, I'm fine.", "Not bad.", "Doing good.",
 *   "Sounds good.") without an unresolved non-greeting prompt return no
 *   opportunity locally.
 * - Superseded unanswered questions followed by a topic change or story do not
 *   cause later backchannels ("yeah", "right") to be treated as active prompts.
 * - Pure non-lexical fillers ("um", "uh") alone do not trigger suggestions.
 */
export function assessResponseOpportunity(
  latestFinalUtterance: ConversationTurn,
  priorTurns: ConversationTurn[],
): OpportunityAssessment {
  const inspection = inspectUtteranceForEvaluation(latestFinalUtterance.text);

  if (!inspection.trimmedRaw || inspection.isPureFiller) {
    return {
      shouldEvaluate: false,
      isShortAcknowledgment: false,
      hasPendingPromptInHistory: false,
      reason: "Pure hesitation/filler with no substantive prompt yet",
    };
  }

  const activePromptTurn = getActiveOpenPromptTurn(priorTurns);
  const hasPendingPromptInHistory = activePromptTurn !== null;

  if (inspection.hasQuestionCue || inspection.hasPromptCue) {
    return {
      shouldEvaluate: true,
      isShortAcknowledgment: inspection.isShortAcknowledgment,
      hasPendingPromptInHistory,
      reason: "Direct question or conversational prompt detected",
    };
  }

  if (inspection.isRoutineStatusReply) {
    const isRoutineGreetingExchange =
      activePromptTurn !== null &&
      isRoutineGreetingInquiryTurn(activePromptTurn.text);

    if (!hasPendingPromptInHistory || isRoutineGreetingExchange) {
      return {
        shouldEvaluate: false,
        isShortAcknowledgment: true,
        hasPendingPromptInHistory: false,
        reason:
          "Routine greeting or status acknowledgment without an open conversational prompt",
      };
    }

    return {
      shouldEvaluate: true,
      isShortAcknowledgment: true,
      hasPendingPromptInHistory: true,
      reason:
        "Status reply responds to an active conversational prompt in context",
    };
  }

  if (inspection.isShortAcknowledgment) {
    if (hasPendingPromptInHistory) {
      return {
        shouldEvaluate: true,
        isShortAcknowledgment: true,
        hasPendingPromptInHistory: true,
        reason:
          "Short acknowledgment responds to an active question or proposal in context",
      };
    }

    return {
      shouldEvaluate: false,
      isShortAcknowledgment: true,
      hasPendingPromptInHistory: false,
      reason:
        "Brief backchannel acknowledgment without an active preceding question or proposal",
    };
  }

  // Substantive multi-word statement (even if surrounded by fillers like "well, um...")
  if (inspection.contentWords.length >= 3) {
    return {
      shouldEvaluate: true,
      isShortAcknowledgment: false,
      hasPendingPromptInHistory,
      reason: "Substantive conversational turn eligible for context check",
    };
  }

  return {
    shouldEvaluate: hasPendingPromptInHistory,
    isShortAcknowledgment: false,
    hasPendingPromptInHistory,
    reason: hasPendingPromptInHistory
      ? "Short follow-up to an active question or prompt"
      : "Brief fragment without an open conversational prompt",
  };
}

/**
 * Returns chronological finalized turns merging both finalized speaker
 * utterances and confirmed user turns without applying the 14-turn display cap.
 */
export function buildAllFinalTurns(
  finalizedUtterances: FinalizedUtterance[],
  userTurns: ConversationTurn[],
): ConversationTurn[] {
  const speakerTurns: ConversationTurn[] = finalizedUtterances
    .filter((u) => u.text.trim().length > 0)
    .map((u) => ({
      turnKey: u.id,
      role: "speaker",
      text: u.text.trim(),
      timestamp: u.timestamp,
      isFinal: true,
    }));

  const merged: ConversationTurn[] = [...speakerTurns];
  for (const userTurn of userTurns) {
    const insertAfterTurnKey = userTurn.turnKey.split("::after::")[1];
    if (insertAfterTurnKey) {
      const anchorIndex = merged.findIndex(
        (t) => t.turnKey === insertAfterTurnKey,
      );
      if (anchorIndex !== -1) {
        let insertAt = anchorIndex + 1;
        while (
          insertAt < merged.length &&
          merged[insertAt].role === "user" &&
          merged[insertAt].turnKey.endsWith(`::after::${insertAfterTurnKey}`)
        ) {
          insertAt += 1;
        }
        merged.splice(insertAt, 0, userTurn);
        continue;
      }
    }
    merged.push(userTurn);
  }

  return merged;
}

export interface BuildHistoryOptions {
  maxTurns?: number;
  hasContextSummary?: boolean;
}

/**
 * Selects the rolling window of finalized turns for Gemini evaluation.
 * - When a compact context summary is already populated, limits raw history
 *   to the latest 8 finalized turns to cut prompt tokens and latency.
 * - When no context summary exists yet, keeps the 14-turn rolling window plus
 *   any unsummarized turns (capped at maxTurns).
 */
export function buildHistoryForSuggestionRequest(
  allFinalTurns: ConversationTurn[],
  summarizedTurnSignatures: ReadonlyMap<string, string>,
  maxTurnsOrOptions: number | BuildHistoryOptions = MAX_REQUEST_HISTORY_TURNS,
): ConversationTurn[] {
  if (allFinalTurns.length === 0) return [];

  const options: BuildHistoryOptions =
    typeof maxTurnsOrOptions === "number"
      ? { maxTurns: maxTurnsOrOptions, hasContextSummary: false }
      : maxTurnsOrOptions;

  if (options.hasContextSummary) {
    const summaryCap = Math.min(
      MAX_SUMMARY_HISTORY_TURNS,
      options.maxTurns ?? MAX_SUMMARY_HISTORY_TURNS,
    );
    return allFinalTurns.slice(-summaryCap);
  }

  const maxTurns = options.maxTurns ?? MAX_REQUEST_HISTORY_TURNS;
  const rollingStartIdx = Math.max(0, allFinalTurns.length - MAX_ROLLING_TURNS);
  const selected = allFinalTurns.filter(
    (turn, index) =>
      index >= rollingStartIdx ||
      summarizedTurnSignatures.get(turn.turnKey) !== turn.text,
  );

  return selected.slice(-maxTurns);
}

function formatSnippet(text: string, maxLen: number): string {
  const clean = text.trim().replace(/\s+/g, " ");
  if (clean.length <= maxLen) return clean;
  return `${clean.slice(0, maxLen - 1).trimEnd()}…`;
}

/**
 * Deterministically synchronizes the compact context summary whenever a user
 * confirms a reply or a finalized speaker turn is locally skipped without a
 * Gemini call, preserving existing topic context without extra API requests.
 */
export function syncContextSummaryWithTurn(
  previous: ConversationContextSummary | null,
  turn: ConversationTurn,
): ConversationContextSummary | null {
  const trimmed = turn.text.trim();
  if (!trimmed) return previous;

  if (turn.role === "speaker") {
    const inspection = inspectUtteranceForEvaluation(trimmed);
    if (inspection.isPureFiller) {
      return previous;
    }
  }

  const snippet = formatSnippet(trimmed, 120);
  const point =
    turn.role === "user"
      ? `User confirmed: "${snippet}"`
      : `Speaker noted: "${snippet}"`;

  if (!previous) {
    return {
      currentTopic: "Ongoing conversation",
      summaryLine: point,
      discussionPoints: [point],
    };
  }

  const existingPoints = previous.discussionPoints.filter((p) => p !== point);
  const nextPoints = [...existingPoints, point].slice(-4);

  let nextSummaryLine = previous.summaryLine;
  if (turn.role === "user") {
    const baseWithoutOldReply = previous.summaryLine
      .replace(/\s*User replied:\s*"[^"]*"\.?$/i, "")
      .trim();
    const replySuffix = `User replied: "${formatSnippet(trimmed, 100)}".`;
    const maxBaseLength = Math.max(40, 360 - replySuffix.length - 1);
    const boundedBase =
      baseWithoutOldReply.length > maxBaseLength
        ? `${baseWithoutOldReply.slice(0, maxBaseLength - 1).trimEnd()}…`
        : baseWithoutOldReply;
    nextSummaryLine = boundedBase
      ? `${boundedBase} ${replySuffix}`
      : replySuffix;
  }

  return {
    currentTopic: previous.currentTopic,
    summaryLine: nextSummaryLine,
    discussionPoints: nextPoints,
  };
}
