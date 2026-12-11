import type { FinalizedUtterance } from "../types/transcription";
import type {
  ConversationContextSummary,
  ConversationTurn,
  EarlyOpportunitySignal,
  LiveConversationContext,
  OpportunityAssessment,
} from "../types/suggestions";

export const MAX_ROLLING_TURNS = 14;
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
]);

const QUESTION_STARTERS =
  /^(who|what|where|when|why|how|which|whose|whom|is|are|was|were|do|does|did|can|could|would|will|should|shall|have|has|had|may|might)\b/i;

const DIRECT_PROMPT_CUES =
  /\b(what do you think|do you want|would you like|could you|can you|are you|have you|did you|let me know|tell me|your thoughts|sounds good|make sense)\b/i;

/**
 * Produces an evaluation-only view of an utterance by stripping punctuation
 * and filler words solely to inspect conversational intent.
 * Original transcript strings remain untouched everywhere in UI and history.
 */
export function inspectUtteranceForEvaluation(rawText: string): {
  trimmedRaw: string;
  strippedWithoutFillers: string;
  contentWords: string[];
  isPureFiller: boolean;
  isShortAcknowledgment: boolean;
  hasQuestionCue: boolean;
  hasPromptCue: boolean;
} {
  const trimmedRaw = rawText.trim();
  let working = trimmedRaw.toLowerCase();

  for (const phrase of FILLER_PHRASES) {
    const escaped = phrase.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
    working = working.replace(new RegExp(`\\b${escaped}\\b`, "gi"), " ");
  }

  const rawTokens = working
    .replace(/[.,!?;:"'()[\]{}]/g, " ")
    .split(/\s+/)
    .filter(Boolean);

  const contentWords = rawTokens.filter((token) => !FILLER_WORDS.has(token));
  const strippedWithoutFillers = contentWords.join(" ").trim();

  const isPureFiller = rawTokens.length > 0 && contentWords.length === 0;
  const isShortAcknowledgment =
    contentWords.length > 0 &&
    contentWords.length <= 2 &&
    (SHORT_ACKNOWLEDGMENTS.has(strippedWithoutFillers) ||
      SHORT_ACKNOWLEDGMENTS.has(
        trimmedRaw.toLowerCase().replace(/[.!,?]+$/g, "").trim(),
      ));

  const hasQuestionCue =
    trimmedRaw.includes("?") || QUESTION_STARTERS.test(strippedWithoutFillers);
  const hasPromptCue = DIRECT_PROMPT_CUES.test(trimmedRaw);

  return {
    trimmedRaw,
    strippedWithoutFillers,
    contentWords,
    isPureFiller,
    isShortAcknowledgment,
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
function hasActiveOpenPromptInHistory(priorTurns: ConversationTurn[]): boolean {
  const recentWindow = priorTurns.slice(-5);
  for (let i = recentWindow.length - 1; i >= 0; i -= 1) {
    const turn = recentWindow[i];
    if (turn.role === "user") {
      return false;
    }

    const inspect = inspectUtteranceForEvaluation(turn.text);
    if (!inspect.trimmedRaw || inspect.isPureFiller) {
      continue;
    }

    if (inspect.hasQuestionCue || inspect.hasPromptCue) {
      return true;
    }

    // If the most recent substantive speaker turn is a declarative statement or
    // narrative rather than a question/prompt, any older question before it has
    // already been superseded by continuing speech or a topic shift.
    if (!inspect.isShortAcknowledgment && inspect.contentWords.length >= 3) {
      return false;
    }
  }
  return false;
}

/**
 * Context-aware check for whether a finalized speaker utterance warrants
 * evaluating response suggestions with Gemini.
 *
 * Crucially:
 * - Short acknowledgments ("yeah", "okay", "sure", "right") are NEVER removed
 *   from conversation history, and they ARE evaluated when an active open
 *   question, confirmation check, or proposal precedes them.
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

  const hasPendingPromptInHistory = hasActiveOpenPromptInHistory(priorTurns);

  if (inspection.hasQuestionCue || inspection.hasPromptCue) {
    return {
      shouldEvaluate: true,
      isShortAcknowledgment: inspection.isShortAcknowledgment,
      hasPendingPromptInHistory,
      reason: "Direct question or conversational prompt detected",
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

/**
 * Selects the rolling window of finalized turns plus any unsummarized turns
 * (e.g., locally skipped turns or confirmed user replies) so they are sent to
 * Gemini on the next request instead of dropping silently past MAX_ROLLING_TURNS.
 */
export function buildHistoryForSuggestionRequest(
  allFinalTurns: ConversationTurn[],
  summarizedTurnSignatures: ReadonlyMap<string, string>,
  maxTurns: number = MAX_REQUEST_HISTORY_TURNS,
): ConversationTurn[] {
  if (allFinalTurns.length === 0) return [];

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
