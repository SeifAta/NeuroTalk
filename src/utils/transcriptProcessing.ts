import type {
  FinalizedUtterance,
  UtteranceAcousticMetadata,
  UtteranceWordTiming,
} from "../types/transcription";
import type {
  BackchannelCategory,
  ContinuationAssemblyGroup,
  ConversationContextSummary,
  ConversationRole,
  ConversationTurn,
  EarlyOpportunitySignal,
  LiveConversationContext,
  OpenPromptKind,
  OpenPromptState,
  OpportunityAssessment,
  SpeakerRoleOverrides,
  SpeechActKind,
  SuggestionMode,
  SuggestionTargetTurn,
  UtteranceCaptureModes,
} from "../types/suggestions";

export const MAX_ROLLING_TURNS = 14;
export const MAX_SUMMARY_HISTORY_TURNS = 8;
export const MAX_REQUEST_HISTORY_TURNS = 24;

export const CONTINUATION_IDLE_WAIT_MS = 750;
export const CONTINUATION_PARTIAL_EXTEND_MS = 450;
export const MAX_CONTINUATION_BUFFER_MS = 1600;
export const IN_FLIGHT_MERGE_WINDOW_MS = 2200;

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

const PASSIVE_BACKCHANNELS = new Set([
  "uh-huh",
  "uh huh",
  "mm-hmm",
  "mmhmm",
  "mhm",
  "i see",
  "oh i see",
  "gotcha",
  "got it",
  "makes sense",
  "that makes sense",
  "fair enough",
  "true",
  "i hear you",
  "good to know",
]);

const CONFIRM_OR_ACK_TOKENS = new Set([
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
  "alright",
  "all right",
  "fine",
  "thanks",
  "thank you",
  "cool",
  "nice",
  "good",
  "all good",
  "no problem",
  "for sure",
  "of course",
  "you bet",
  "no worries",
  "that works",
  "sounds good",
  "sounds great",
]);

/**
 * Subset of confirm_or_ack_token that act as explicit prompt/confirmation
 * nudges when immediately following a yes/no question or proposal.
 * Minimal affirmative receipts ("yeah", "yes", "yep", "yup") stay suppressed
 * by conservative default so partner backchannels do not falsely re-trigger.
 */
const ADJACENT_PROMPT_NUDGE_TOKENS = new Set([
  "right",
  "okay",
  "ok",
  "sure",
  "alright",
  "all right",
  "that works",
  "no problem",
  "for sure",
  "of course",
]);

const SHORT_ACKNOWLEDGMENTS = new Set([
  ...PASSIVE_BACKCHANNELS,
  ...CONFIRM_OR_ACK_TOKENS,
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
  "wow",
  "really",
  "uh-huh",
  "mm-hmm",
  "mmhmm",
  "mhm",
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

const PHATIC_REACTION_RE =
  /^(?:(?:yeah|yes|yep|oh|ah|wow|really|hmm|hm|well|okay|ok|sure)[\s,]+)*(?:that's|that is|it's|it is|sounds|looks|seems|feels)\s+(?:(?:really|so|very|pretty|super)\s+)?(?:great|good|nice|cool|awesome|wonderful|amazing|fine|fair|true|wild|crazy|interesting|tough|hard|rough|awful|terrible|sad|funny|sweet|helpful|neat|smart|weird)(?:\s+(?:though|too|to hear|news))?[!.\s]*$/i;

const CLOSURE_ABANDONMENT_RE =
  /^(?:(?:oh|ah|well|actually|wait|okay|ok|alright|yeah|no)[\s,]+)*(?:forget it|never\s*mind|nevermind|leave it|drop it|doesn't matter|does not matter|don't worry about it|do not worry about it|scratch that|cancel that|all good then|no worries then)[!.\s]*$/i;

const RHETORICAL_IDIOM_RE =
  /^(?:(?:well|oh|man|honestly|like)[\s,]+)*(?:who knows|who cares|what can you do|what do you know|can you believe (?:it|that)|could you imagine|isn't that (?:crazy|wild|weird|funny|something|insane)|aren't we all|you know what i mean)[?!.\s]*$/i;

const WH_AUX_QUESTION_RE =
  /^(?:who|what|where|when|why|how|which|whose|whom)(?:'s|'re|'d|'ll|'ve|\s+(?:is|are|was|were|am|do|does|did|can|could|would|will|should|shall|have|has|had|may|might|isn't|aren't|wasn't|weren't|don't|doesn't|didn't|can't|couldn't|wouldn't|won't|shouldn't|haven't|hasn't|hadn't))\b/i;

const WH_SPECIFIER_QUESTION_RE =
  /^(?:(?:what|which|whose)\s+(?:time|day|date|month|year|kind|sort|type|color|size|one|way|part|place|room|floor|number|name)\s+(?:is|are|was|were|do|does|did|can|could|would|will|should|have|has|had|isn't|aren't|wasn't|weren't|don't|doesn't|didn't)\b|(?:how)\s+(?:much|many|long|often|far|old|soon|early|late|tall|fast)\s+(?:is|are|was|were|do|does|did|can|could|would|will|should|have|has|had|isn't|aren't|wasn't|weren't|don't|doesn't|didn't)\b|(?:what|how)\s+about\b|what\s+if\b|why\s+not\b|how\s+come\b|(?:who|what|which)\s+(?:happened|called|worked|changed|matters)[?\s]*$)/i;

const PSEUDO_CLEFT_DECLARATIVE_RE =
  /^what\s+(?:is|was|are|were|'s)\s+.+\s+(?:is|was|are|were)\b/i;

const AUX_INVERTED_YN_RE =
  /^(?:is|are|was|were|am|do|does|did|can|could|would|will|should|shall|have|has|had|may|might|isn't|aren't|wasn't|weren't|don't|doesn't|didn't|can't|couldn't|wouldn't|won't|shouldn't|haven't|hasn't|hadn't)\s+(?:you|we|they|he|she|it|i|there|this|that|these|those|anyone|anybody|someone|somebody|everyone|everybody|your|the|a|an|my|our|his|her|their)\b/i;

const NON_QUESTION_ELLIPTICAL_AUX_RE =
  /^(?:have\s+(?:a|an)\s+(?:good|great|nice|wonderful|safe|happy|lovely)\b|have\s+fun\b|(?:had|was)\s+(?:a|an)\s+\w+|(?:did|had|have)\s+(?:my|our)\s+(?:best|part|own)\b)/i;

const ELLIPTICAL_YES_NO_RE =
  /^(?:you\s+(?:ready|good|okay|ok|sure|free|coming|hungry|tired)|any\s+(?:idea|updates?|news|luck|chance|questions?)|sound\s+good|everything\s+(?:okay|ok|good|alright))\b/i;

const INDIRECT_REQUEST_RE =
  /(?:(?:^|,\s*)(?:(?:please|just|maybe|so|hey|well)\s+)*(?:let me know|tell me|feel free to|what do you think|do you want|would you like|could you|can you|will you|are you free|are you available|are you going|are you coming|does (?:that|it) make sense|how about|what about)\b|\b(?:i was wondering if|i'd like to know|would love your thoughts)\b)/i;

const QUESTION_TAG_SUFFIX_RE =
  /,\s*(?:right|okay|ok|sound good|make sense|isn't it|aren't you|aren't we|didn't you|don't you|won't you|wouldn't you|can't we)\??\s*$/i;

const TOPIC_SHIFT_CUE_RE =
  /\b(?:by the way|anyway|on another note|changing the subject|speaking of|before i forget|unrelated)\b/i;

const SELF_ANSWER_OPENING_RE =
  /^(?:oh|ah|wait|actually|oh wait|oh right|oh yeah|never mind|nevermind|i remember|got it|found it)\b[\s,]+(?:i|it|they|we|he|she|that|there|my)\b/i;

const CONTINUATION_CONNECTOR_RE =
  /^(?:because|so|since|though|although|but|unless|except|especially|specifically|meaning|maybe|probably|around|at|on|in|for)\b/i;

const DISCOURSE_STOPWORDS = new Set([
  ...FILLER_WORDS,
  ...LEADING_ACK_PREFIXES,
  "i",
  "me",
  "my",
  "mine",
  "you",
  "your",
  "yours",
  "we",
  "us",
  "our",
  "they",
  "them",
  "their",
  "he",
  "him",
  "his",
  "she",
  "her",
  "it",
  "its",
  "this",
  "that",
  "these",
  "those",
  "a",
  "an",
  "the",
  "and",
  "or",
  "but",
  "so",
  "if",
  "to",
  "of",
  "in",
  "on",
  "at",
  "for",
  "with",
  "from",
  "by",
  "about",
  "as",
  "into",
  "is",
  "am",
  "are",
  "was",
  "were",
  "be",
  "been",
  "being",
  "do",
  "does",
  "did",
  "have",
  "has",
  "had",
  "will",
  "would",
  "can",
  "could",
  "should",
  "may",
  "might",
  "not",
  "no",
  "yes",
  "what",
  "when",
  "where",
  "who",
  "why",
  "how",
  "which",
  "there",
  "here",
  "just",
  "very",
  "really",
  "still",
  "already",
  "also",
  "then",
  "too",
  "got",
  "get",
  "went",
  "going",
]);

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

function stripLeadingClauseDiscourse(text: string): string {
  let result = text
    .trim()
    .replace(/[\u2018\u2019]/g, "'")
    .toLowerCase();

  let changed = true;
  while (changed) {
    changed = false;
    const next = result
      .replace(
        /^(?:good morning|good afternoon|good evening|hey|hi|hello|morning|yeah|yes|yep|ok|okay|oh|ah|wait|so|well|uh|um|umm|uhh|er|erm|hmm|hm|alright|sure)\b[\s,]*/i,
        "",
      )
      .trim();
    if (next !== result && next.length > 0) {
      result = next;
      changed = true;
    }
  }
  return result;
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

interface ClauseAnalysis {
  raw: string;
  endedWithDash: boolean;
  kind:
    | "pure_filler"
    | "closure_abandonment"
    | "rhetorical_question"
    | "direct_question"
    | "indirect_request"
    | "routine_greeting_inquiry"
    | "routine_status_reply"
    | "passive_backchannel"
    | "phatic_reaction"
    | "confirm_or_ack_token"
    | "declarative_statement"
    | "brief_fragment";
  isYesNoOrProposal: boolean;
}

function splitIntoClauses(rawText: string): Array<{ raw: string; endedWithDash: boolean }> {
  const normalized = rawText.trim().replace(/[\u2018\u2019]/g, "'");
  if (!normalized) return [];

  // Preserve sentence-ending ?/! and intra-word single hyphens (e.g. "twenty-five",
  // "follow-up", "Uh-huh") while splitting on em/en-dashes, "--", spaced " - ", and trailing cut-offs.
  const segments: Array<{ raw: string; endedWithDash: boolean }> = [];
  const boundaryRe =
    /((?:[^\n.!?;—–-]|(?<=\S)-(?=[^\s-]))+(?:[?!.]+|[;]+|[—–]|--|\s+-\s+|-(?=\s|$))?)/g;
  const rawParts = normalized.match(boundaryRe) ?? [normalized];

  for (const part of rawParts) {
    const trimmedPart = part.trim();
    if (!trimmedPart) continue;

    // Split mid-clause self-correction pivots such as ", actually never mind, ..."
    const pivotParts = trimmedPart
      .split(/(?<=,|\s)(?=(?:actually|wait),?\s+(?:never\s*mind|nevermind|forget it|scratch that|cancel that|no\b))/i)
      .flatMap((chunk) =>
        chunk.split(/(?<=,\s*)(?=(?:never\s*mind|nevermind|forget it|scratch that)\b)/i),
      );

    for (let i = 0; i < pivotParts.length; i += 1) {
      const piece = pivotParts[i].trim();
      if (!piece) continue;
      const endedWithDash = /(?:[—–]|--|(?:\s|^)-|(?<=\S)-)$/.test(piece);
      const cleaned = piece
        .replace(/(?:[—–]+|--+|\s+-+|(?<=\S)-+)$/g, "")
        .trim();
      if (cleaned) {
        segments.push({ raw: cleaned, endedWithDash });
      }
    }
  }

  return segments.length > 0 ? segments : [{ raw: normalized, endedWithDash: false }];
}

function analyzeSingleClause(
  clauseRaw: string,
  endedWithDash: boolean,
): ClauseAnalysis {
  const trimmed = clauseRaw.trim();
  const lower = trimmed.toLowerCase().replace(/[\u2018\u2019]/g, "'");

  let working = lower;
  for (const phrase of FILLER_PHRASES) {
    const escaped = phrase.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
    working = working.replace(new RegExp(`\\b${escaped}\\b`, "gi"), " ");
  }

  const rawTokens = tokenizeWithContractions(working);
  const contentWords = rawTokens.filter((t) => !FILLER_WORDS.has(t));
  const stripped = contentWords.join(" ").trim();
  const normalizedNoEndPunct = lower.replace(/[.!,?]+$/g, "").trim();

  if (rawTokens.length > 0 && contentWords.length === 0) {
    return { raw: trimmed, endedWithDash, kind: "pure_filler", isYesNoOrProposal: false };
  }

  if (CLOSURE_ABANDONMENT_RE.test(lower)) {
    return {
      raw: trimmed,
      endedWithDash,
      kind: "closure_abandonment",
      isYesNoOrProposal: false,
    };
  }

  const hasExplicitQuestionMark = trimmed.includes("?");
  if (RHETORICAL_IDIOM_RE.test(lower)) {
    return {
      raw: trimmed,
      endedWithDash,
      kind: "rhetorical_question",
      isYesNoOrProposal: false,
    };
  }

  if (isRoutineGreetingInquiryTurn(trimmed)) {
    return {
      raw: trimmed,
      endedWithDash,
      kind: "routine_greeting_inquiry",
      isYesNoOrProposal: false,
    };
  }

  const leadingStripped = stripLeadingClauseDiscourse(stripped || normalizedNoEndPunct);
  const tailAfterPrefix =
    contentWords.length >= 2 && LEADING_ACK_PREFIXES.has(contentWords[0])
      ? contentWords.slice(1).join(" ")
      : "";
  const statusStripped = stripLeadingNonStatusTokens(rawTokens).join(" ");

  const hasRequestCue =
    INDIRECT_REQUEST_RE.test(lower) || INDIRECT_REQUEST_RE.test(leadingStripped);

  const isWhQuestion =
    !PSEUDO_CLEFT_DECLARATIVE_RE.test(leadingStripped) &&
    (WH_AUX_QUESTION_RE.test(leadingStripped) ||
      WH_SPECIFIER_QUESTION_RE.test(leadingStripped));

  const isAuxYnQuestion =
    !NON_QUESTION_ELLIPTICAL_AUX_RE.test(leadingStripped) &&
    (AUX_INVERTED_YN_RE.test(leadingStripped) ||
      ELLIPTICAL_YES_NO_RE.test(leadingStripped));

  const hasQuestionTag = QUESTION_TAG_SUFFIX_RE.test(lower);

  if (
    hasExplicitQuestionMark ||
    isWhQuestion ||
    isAuxYnQuestion ||
    hasQuestionTag
  ) {
    const isYesNo =
      !isWhQuestion &&
      (isAuxYnQuestion || hasQuestionTag || hasRequestCue || hasExplicitQuestionMark);
    return {
      raw: trimmed,
      endedWithDash,
      kind: hasRequestCue && !isWhQuestion && !isAuxYnQuestion ? "indirect_request" : "direct_question",
      isYesNoOrProposal: isYesNo,
    };
  }

  if (hasRequestCue) {
    return {
      raw: trimmed,
      endedWithDash,
      kind: "indirect_request",
      isYesNoOrProposal: true,
    };
  }

  if (
    ROUTINE_STATUS_REPLIES.has(stripped) ||
    ROUTINE_STATUS_REPLIES.has(normalizedNoEndPunct) ||
    (statusStripped.length > 0 && ROUTINE_STATUS_REPLIES.has(statusStripped)) ||
    (tailAfterPrefix.length > 0 && ROUTINE_STATUS_REPLIES.has(tailAfterPrefix))
  ) {
    return {
      raw: trimmed,
      endedWithDash,
      kind: "routine_status_reply",
      isYesNoOrProposal: false,
    };
  }

  if (
    PASSIVE_BACKCHANNELS.has(stripped) ||
    PASSIVE_BACKCHANNELS.has(normalizedNoEndPunct) ||
    (tailAfterPrefix.length > 0 && PASSIVE_BACKCHANNELS.has(tailAfterPrefix))
  ) {
    return {
      raw: trimmed,
      endedWithDash,
      kind: "passive_backchannel",
      isYesNoOrProposal: false,
    };
  }

  if (
    contentWords.length <= 6 &&
    (PHATIC_REACTION_RE.test(lower) || PHATIC_REACTION_RE.test(stripped))
  ) {
    return {
      raw: trimmed,
      endedWithDash,
      kind: "phatic_reaction",
      isYesNoOrProposal: false,
    };
  }

  if (
    contentWords.length > 0 &&
    (CONFIRM_OR_ACK_TOKENS.has(stripped) ||
      CONFIRM_OR_ACK_TOKENS.has(normalizedNoEndPunct) ||
      (tailAfterPrefix.length > 0 && CONFIRM_OR_ACK_TOKENS.has(tailAfterPrefix)))
  ) {
    return {
      raw: trimmed,
      endedWithDash,
      kind: "confirm_or_ack_token",
      isYesNoOrProposal: false,
    };
  }

  if (contentWords.length >= 3) {
    return {
      raw: trimmed,
      endedWithDash,
      kind: "declarative_statement",
      isYesNoOrProposal: false,
    };
  }

  return {
    raw: trimmed,
    endedWithDash,
    kind: "brief_fragment",
    isYesNoOrProposal: false,
  };
}

function classifyPromptKindForClause(clause: ClauseAnalysis): OpenPromptKind {
  if (clause.kind === "routine_greeting_inquiry") return "greeting_inquiry";
  if (clause.kind === "indirect_request") return "indirect_request";
  return clause.isYesNoOrProposal ? "yn_question" : "wh_question";
}

function isSelfDirectedMemoryQuestion(clauseRaw: string): boolean {
  return /\b(?:did i|where did i|what did i|when did i|who was|what time is it|where are my|where is my)\b/i.test(
    clauseRaw,
  );
}

export interface UtteranceInspection {
  trimmedRaw: string;
  strippedWithoutFillers: string;
  contentWords: string[];
  isPureFiller: boolean;
  isShortAcknowledgment: boolean;
  isRoutineStatusReply: boolean;
  hasQuestionCue: boolean;
  hasPromptCue: boolean;
  speechAct: SpeechActKind;
  backchannelCategory: BackchannelCategory;
  isPassiveBackchannel: boolean;
  isPhaticReaction: boolean;
  isConfirmOrAckToken: boolean;
  isAbandonmentOrClosure: boolean;
  isRhetorical: boolean;
  isSelfAnswered: boolean;
  isAbandonedQuestion: boolean;
  promptKind: OpenPromptKind | null;
}

/**
 * Produces an evaluation-only view of an utterance by stripping punctuation
 * and filler words while keeping contractions (e.g. "I'm") as single units.
 * Original transcript strings remain untouched everywhere in UI and history.
 */
export function inspectUtteranceForEvaluation(rawText: string): UtteranceInspection {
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

  if (!trimmedRaw || isPureFiller) {
    return {
      trimmedRaw,
      strippedWithoutFillers,
      contentWords,
      isPureFiller,
      isShortAcknowledgment: false,
      isRoutineStatusReply: false,
      hasQuestionCue: false,
      hasPromptCue: false,
      speechAct: "pure_filler",
      backchannelCategory: "none",
      isPassiveBackchannel: false,
      isPhaticReaction: false,
      isConfirmOrAckToken: false,
      isAbandonmentOrClosure: false,
      isRhetorical: false,
      isSelfAnswered: false,
      isAbandonedQuestion: false,
      promptKind: null,
    };
  }

  const rawClauses = splitIntoClauses(trimmedRaw);
  const analyzedClauses = rawClauses.map((c) =>
    analyzeSingleClause(c.raw, c.endedWithDash),
  );
  const substantiveClauses = analyzedClauses.filter(
    (c) => c.kind !== "pure_filler",
  );

  // Check whole-utterance routine greeting inquiry first so composite turns
  // like "I'm fine, how are you?" preserve exact Task C behavior.
  const wholeIsRoutineGreeting = isRoutineGreetingInquiryTurn(trimmedRaw);
  const wholeClause = analyzeSingleClause(trimmedRaw, false);

  let speechAct: SpeechActKind = wholeClause.kind;
  let promptKind: OpenPromptKind | null = null;
  let isSelfAnswered = false;
  let isAbandonedQuestion = false;

  if (wholeIsRoutineGreeting) {
    speechAct = "routine_greeting_inquiry";
    promptKind = "greeting_inquiry";
  } else if (substantiveClauses.length > 1) {
    const lastClause = substantiveClauses[substantiveClauses.length - 1];
    const hasCutOffOrQuestionEarlier = substantiveClauses
      .slice(0, -1)
      .some(
        (c) =>
          c.endedWithDash ||
          c.kind === "direct_question" ||
          c.kind === "indirect_request",
      );
    const earlierQuestionClause = substantiveClauses
      .slice(0, -1)
      .find((c) => c.kind === "direct_question" || c.kind === "indirect_request");

    if (lastClause.kind === "closure_abandonment") {
      speechAct = hasCutOffOrQuestionEarlier
        ? "abandoned_question"
        : "closure_abandonment";
      isAbandonedQuestion = hasCutOffOrQuestionEarlier;
    } else if (
      lastClause.kind === "direct_question" ||
      lastClause.kind === "indirect_request" ||
      lastClause.kind === "routine_greeting_inquiry"
    ) {
      speechAct = lastClause.kind;
      promptKind = classifyPromptKindForClause(lastClause);
    } else if (earlierQuestionClause) {
      const trailingText = lastClause.raw.toLowerCase();
      const hasExplicitSelfAnswer =
        SELF_ANSWER_OPENING_RE.test(trailingText) ||
        isSelfDirectedMemoryQuestion(earlierQuestionClause.raw) ||
        substantiveClauses.some((c) => c.kind === "closure_abandonment");

      if (hasExplicitSelfAnswer) {
        speechAct = "self_answered_question";
        isSelfAnswered = true;
      } else if (lastClause.kind === "declarative_statement" || lastClause.kind === "brief_fragment") {
        // Question followed by supporting context (e.g., "Do you want coffee? I made a fresh pot.")
        speechAct = earlierQuestionClause.kind;
        promptKind = classifyPromptKindForClause(earlierQuestionClause);
      } else {
        speechAct = lastClause.kind;
      }
    } else {
      speechAct = lastClause.kind;
      if (
        speechAct === "declarative_statement" &&
        wholeClause.kind === "phatic_reaction"
      ) {
        speechAct = "phatic_reaction";
      }
    }
  } else if (substantiveClauses.length === 1) {
    const onlyClause = substantiveClauses[0];
    speechAct = onlyClause.kind;
    if (
      onlyClause.kind === "direct_question" ||
      onlyClause.kind === "indirect_request" ||
      onlyClause.kind === "routine_greeting_inquiry"
    ) {
      promptKind = classifyPromptKindForClause(onlyClause);
    }
  }

  // Ensure multi-clause utterances like "Yeah, I'm fine." or "Oh, I see." stay unified
  if (
    speechAct !== "direct_question" &&
    speechAct !== "indirect_request" &&
    speechAct !== "routine_greeting_inquiry" &&
    speechAct !== "abandoned_question" &&
    speechAct !== "self_answered_question" &&
    speechAct !== "closure_abandonment" &&
    speechAct !== "rhetorical_question"
  ) {
    if (wholeClause.kind === "routine_status_reply") {
      speechAct = "routine_status_reply";
    } else if (wholeClause.kind === "passive_backchannel") {
      speechAct = "passive_backchannel";
    } else if (wholeClause.kind === "phatic_reaction") {
      speechAct = "phatic_reaction";
    } else if (wholeClause.kind === "confirm_or_ack_token") {
      speechAct = "confirm_or_ack_token";
    }
  }

  const hasQuestionCue =
    speechAct === "direct_question" ||
    speechAct === "routine_greeting_inquiry";
  const hasPromptCue = speechAct === "indirect_request";

  const isRoutineStatusReply = speechAct === "routine_status_reply";
  const isPassiveBackchannel = speechAct === "passive_backchannel";
  const isPhaticReaction = speechAct === "phatic_reaction";
  const isConfirmOrAckToken = speechAct === "confirm_or_ack_token";
  const isAbandonmentOrClosure =
    speechAct === "closure_abandonment" || speechAct === "abandoned_question";
  const isRhetorical = speechAct === "rhetorical_question";

  const backchannelCategory: BackchannelCategory = isPassiveBackchannel
    ? "passive_backchannel"
    : isPhaticReaction
      ? "phatic_reaction"
      : isConfirmOrAckToken
        ? "confirm_or_ack_token"
        : isRoutineStatusReply
          ? "routine_status_reply"
          : "none";

  const isShortAcknowledgment =
    isPassiveBackchannel || isPhaticReaction || isConfirmOrAckToken;

  return {
    trimmedRaw,
    strippedWithoutFillers,
    contentWords,
    isPureFiller,
    isShortAcknowledgment,
    isRoutineStatusReply,
    hasQuestionCue,
    hasPromptCue,
    speechAct,
    backchannelCategory,
    isPassiveBackchannel,
    isPhaticReaction,
    isConfirmOrAckToken,
    isAbandonmentOrClosure,
    isRhetorical,
    isSelfAnswered,
    isAbandonedQuestion,
    promptKind,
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
  roleOverrides?: SpeakerRoleOverrides,
  utteranceModes?: UtteranceCaptureModes,
  replacedUtteranceKeys?: ReadonlySet<string>,
  activeMode: SuggestionMode = "reply",
): LiveConversationContext {
  const mergedFinalTurns = buildAllFinalTurns(
    finalizedUtterances,
    userTurns,
    roleOverrides,
    utteranceModes,
    replacedUtteranceKeys,
    activeMode,
  );

  const trimmedPartial = partialTranscript.trim();
  const hasActivePartial = trimmedPartial.length > 0;
  const partialRole: ConversationRole =
    activeMode === "reconstruct" ? "user" : "speaker";

  // Avoid creating a duplicate turn if the active partial matches the latest
  // finalized utterance that just landed.
  const latestFinal = mergedFinalTurns[mergedFinalTurns.length - 1];
  const isDuplicateOfLatestFinal =
    hasActivePartial &&
    latestFinal?.text === trimmedPartial &&
    (latestFinal.role === partialRole ||
      (replacedUtteranceKeys?.size ?? 0) > 0);

  const turns = mergedFinalTurns.slice(-MAX_ROLLING_TURNS);
  let earlySignal: EarlyOpportunitySignal = "none";

  if (hasActivePartial && !isDuplicateOfLatestFinal) {
    earlySignal = classifyPartialSignal(trimmedPartial);

    const partialTurn: ConversationTurn = {
      turnKey: "active-partial-turn",
      role: partialRole,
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

function extractSignificantKeywords(text: string): Set<string> {
  const tokens = tokenizeWithContractions(text.toLowerCase());
  const keywords = new Set<string>();
  for (const token of tokens) {
    if (token.length < 3 || DISCOURSE_STOPWORDS.has(token)) continue;
    keywords.add(token);
  }
  return keywords;
}

function hasLexicalOverlap(aText: string, bText: string): boolean {
  const aSet = extractSignificantKeywords(aText);
  if (aSet.size === 0) return false;
  const bSet = extractSignificantKeywords(bText);
  for (const kw of bSet) {
    if (aSet.has(kw)) return true;
  }
  return false;
}

function looksLikeExplicitSelfResolution(
  statementText: string,
  promptText: string,
): boolean {
  const lower = statementText.trim().toLowerCase();
  if (SELF_ANSWER_OPENING_RE.test(lower)) {
    return true;
  }
  if (
    isSelfDirectedMemoryQuestion(promptText) &&
    /\b(?:it's|they're|that's|i left|i put|it was)\b/i.test(lower)
  ) {
    return true;
  }
  return false;
}

/**
 * Forward-scanning contextual state machine for the active open-prompt
 * lifecycle. Distinguishes answered_or_resolved, topic_shifted, abandoned,
 * self_answered, and still_open without blindly closing on every 3+ word
 * declarative statement or relying on a fixed 5-turn lookback.
 */
export function deriveOpenPromptState(
  priorTurns: ConversationTurn[],
): OpenPromptState {
  let activePromptTurn: ConversationTurn | null = null;
  let promptKind: OpenPromptKind | null = null;
  let outcome: OpenPromptState["outcome"] = "answered_or_resolved";
  let turnsSincePrompt = 0;
  let unrelatedDeclarativeCount = 0;

  for (const turn of priorTurns) {
    if (turn.role === "user") {
      activePromptTurn = null;
      promptKind = null;
      outcome = "answered_or_resolved";
      turnsSincePrompt = 0;
      unrelatedDeclarativeCount = 0;
      continue;
    }

    const inspect = inspectUtteranceForEvaluation(turn.text);
    if (!inspect.trimmedRaw || inspect.isPureFiller) {
      continue;
    }

    if (inspect.isAbandonmentOrClosure) {
      activePromptTurn = null;
      promptKind = null;
      outcome = "abandoned";
      turnsSincePrompt = 0;
      unrelatedDeclarativeCount = 0;
      continue;
    }

    if (inspect.isSelfAnswered) {
      activePromptTurn = null;
      promptKind = null;
      outcome = "self_answered";
      turnsSincePrompt = 0;
      unrelatedDeclarativeCount = 0;
      continue;
    }

    if (inspect.promptKind !== null) {
      activePromptTurn = turn;
      promptKind = inspect.promptKind;
      outcome = "still_open";
      turnsSincePrompt = 0;
      unrelatedDeclarativeCount = 0;
      continue;
    }

    if (!activePromptTurn) {
      continue;
    }

    if (inspect.isRhetorical) {
      turnsSincePrompt += 1;
      if (turnsSincePrompt >= 2) {
        activePromptTurn = null;
        promptKind = null;
        outcome = "topic_shifted";
        turnsSincePrompt = 0;
        unrelatedDeclarativeCount = 0;
      }
      continue;
    }

    if (inspect.isRoutineStatusReply) {
      if (promptKind === "greeting_inquiry") {
        activePromptTurn = null;
        promptKind = null;
        outcome = "answered_or_resolved";
        turnsSincePrompt = 0;
        unrelatedDeclarativeCount = 0;
      } else {
        turnsSincePrompt += 1;
      }
      continue;
    }

    if (inspect.isShortAcknowledgment) {
      turnsSincePrompt += 1;
      if (turnsSincePrompt >= 2) {
        activePromptTurn = null;
        promptKind = null;
        outcome = "topic_shifted";
        turnsSincePrompt = 0;
        unrelatedDeclarativeCount = 0;
      }
      continue;
    }

    // Declarative statements or fragments: evaluate continuity vs. shift/resolution
    if (looksLikeExplicitSelfResolution(turn.text, activePromptTurn.text)) {
      activePromptTurn = null;
      promptKind = null;
      outcome = "self_answered";
      turnsSincePrompt = 0;
      unrelatedDeclarativeCount = 0;
      continue;
    }

    if (TOPIC_SHIFT_CUE_RE.test(turn.text)) {
      activePromptTurn = null;
      promptKind = null;
      outcome = "topic_shifted";
      turnsSincePrompt = 0;
      unrelatedDeclarativeCount = 0;
      continue;
    }

    const strippedLower = inspect.strippedWithoutFillers.toLowerCase();
    const sharesThreadTopic = hasLexicalOverlap(activePromptTurn.text, turn.text);
    const hasElaborationConnector = CONTINUATION_CONNECTOR_RE.test(strippedLower);
    const isShortImmediateClarification =
      turnsSincePrompt === 0 && inspect.contentWords.length <= 4;

    if (
      sharesThreadTopic ||
      (hasElaborationConnector && unrelatedDeclarativeCount === 0) ||
      isShortImmediateClarification
    ) {
      turnsSincePrompt += 1;
      unrelatedDeclarativeCount = 0;
      if (turnsSincePrompt >= 4) {
        activePromptTurn = null;
        promptKind = null;
        outcome = "topic_shifted";
        turnsSincePrompt = 0;
      }
      continue;
    }

    // Unrelated declarative statement
    unrelatedDeclarativeCount += 1;
    turnsSincePrompt += 1;
    const isFullUnrelatedNarrative = inspect.contentWords.length >= 6;
    if (isFullUnrelatedNarrative || unrelatedDeclarativeCount >= 2) {
      activePromptTurn = null;
      promptKind = null;
      outcome = "topic_shifted";
      turnsSincePrompt = 0;
      unrelatedDeclarativeCount = 0;
    }
  }

  return {
    activePromptTurn,
    promptKind,
    outcome,
    turnsSincePrompt,
  };
}

/**
 * Context-aware check for whether a finalized speaker utterance warrants
 * evaluating response suggestions with Gemini.
 */
export function assessResponseOpportunity(
  latestFinalUtterance: ConversationTurn,
  priorTurns: ConversationTurn[],
): OpportunityAssessment {
  const inspection = inspectUtteranceForEvaluation(latestFinalUtterance.text);
  const promptState = deriveOpenPromptState(priorTurns);

  if (latestFinalUtterance.role === "user") {
    return {
      shouldEvaluate: false,
      isShortAcknowledgment: false,
      hasPendingPromptInHistory: false,
      reason: "Turn is marked as your own speech",
      speechAct: inspection.speechAct,
      backchannelCategory: inspection.backchannelCategory,
      promptState,
    };
  }

  if (!inspection.trimmedRaw || inspection.isPureFiller) {
    return {
      shouldEvaluate: false,
      isShortAcknowledgment: false,
      hasPendingPromptInHistory: promptState.activePromptTurn !== null,
      reason: "Pure hesitation/filler with no substantive prompt yet",
      speechAct: "pure_filler",
      backchannelCategory: "none",
      promptState,
    };
  }

  if (inspection.isAbandonmentOrClosure) {
    return {
      shouldEvaluate: false,
      isShortAcknowledgment: false,
      hasPendingPromptInHistory: false,
      reason: "Speaker closed or abandoned the preceding question",
      speechAct: inspection.speechAct,
      backchannelCategory: "none",
      promptState: {
        activePromptTurn: null,
        promptKind: null,
        outcome: "abandoned",
        turnsSincePrompt: 0,
      },
    };
  }

  if (inspection.isSelfAnswered) {
    return {
      shouldEvaluate: false,
      isShortAcknowledgment: false,
      hasPendingPromptInHistory: false,
      reason: "Speaker answered or resolved their own question in the same turn",
      speechAct: "self_answered_question",
      backchannelCategory: "none",
      promptState: {
        activePromptTurn: null,
        promptKind: null,
        outcome: "self_answered",
        turnsSincePrompt: 0,
      },
    };
  }

  if (inspection.isRhetorical) {
    return {
      shouldEvaluate: false,
      isShortAcknowledgment: false,
      hasPendingPromptInHistory: promptState.activePromptTurn !== null,
      reason: "Rhetorical remark does not require a direct reply",
      speechAct: "rhetorical_question",
      backchannelCategory: "none",
      promptState,
    };
  }

  const hasPendingPromptInHistory = promptState.activePromptTurn !== null;

  if (inspection.hasQuestionCue || inspection.hasPromptCue) {
    return {
      shouldEvaluate: true,
      isShortAcknowledgment: false,
      hasPendingPromptInHistory,
      reason: "Direct question or conversational prompt detected",
      speechAct: inspection.speechAct,
      backchannelCategory: "none",
      promptState,
    };
  }

  if (inspection.isRoutineStatusReply) {
    const isRoutineGreetingExchange =
      promptState.promptKind === "greeting_inquiry";

    if (!hasPendingPromptInHistory || isRoutineGreetingExchange) {
      return {
        shouldEvaluate: false,
        isShortAcknowledgment: true,
        hasPendingPromptInHistory: false,
        reason:
          "Routine greeting or status acknowledgment without an open conversational prompt",
        speechAct: "routine_status_reply",
        backchannelCategory: "routine_status_reply",
        promptState,
      };
    }

    return {
      shouldEvaluate: true,
      isShortAcknowledgment: true,
      hasPendingPromptInHistory: true,
      reason:
        "Status reply responds to an active conversational prompt in context",
      speechAct: "routine_status_reply",
      backchannelCategory: "routine_status_reply",
      promptState,
    };
  }

  if (inspection.isPassiveBackchannel) {
    return {
      shouldEvaluate: false,
      isShortAcknowledgment: true,
      hasPendingPromptInHistory: false,
      reason: "Passive listener acknowledgment without a turn handoff",
      speechAct: "passive_backchannel",
      backchannelCategory: "passive_backchannel",
      promptState,
    };
  }

  if (inspection.isPhaticReaction) {
    return {
      shouldEvaluate: false,
      isShortAcknowledgment: true,
      hasPendingPromptInHistory: false,
      reason: "Brief evaluative reaction without a new question or request",
      speechAct: "phatic_reaction",
      backchannelCategory: "phatic_reaction",
      promptState,
    };
  }

  if (inspection.isConfirmOrAckToken) {
    const normalizedToken = inspection.strippedWithoutFillers.toLowerCase();
    const isAdjacentPromptNudge =
      hasPendingPromptInHistory &&
      promptState.turnsSincePrompt === 0 &&
      (promptState.promptKind === "yn_question" ||
        promptState.promptKind === "indirect_request") &&
      ADJACENT_PROMPT_NUDGE_TOKENS.has(normalizedToken);

    if (isAdjacentPromptNudge) {
      return {
        shouldEvaluate: true,
        isShortAcknowledgment: true,
        hasPendingPromptInHistory: true,
        reason:
          "Confirmation prompt responds immediately to an active yes/no question or proposal",
        speechAct: "confirm_or_ack_token",
        backchannelCategory: "confirm_or_ack_token",
        promptState,
      };
    }

    return {
      shouldEvaluate: false,
      isShortAcknowledgment: true,
      hasPendingPromptInHistory: false,
      reason:
        "Brief backchannel acknowledgment without an active confirmation prompt",
      speechAct: "confirm_or_ack_token",
      backchannelCategory: "confirm_or_ack_token",
      promptState,
    };
  }

  // Substantive multi-word statement (even if surrounded by fillers like "well, um...")
  if (inspection.contentWords.length >= 3) {
    return {
      shouldEvaluate: true,
      isShortAcknowledgment: false,
      hasPendingPromptInHistory,
      reason: "Substantive conversational turn eligible for context check",
      speechAct: inspection.speechAct,
      backchannelCategory: "none",
      promptState,
    };
  }

  return {
    shouldEvaluate: hasPendingPromptInHistory,
    isShortAcknowledgment: false,
    hasPendingPromptInHistory,
    reason: hasPendingPromptInHistory
      ? "Short follow-up to an active question or prompt"
      : "Brief fragment without an open conversational prompt",
    speechAct: inspection.speechAct,
    backchannelCategory: "none",
    promptState,
  };
}

/**
 * Evaluates whether a finalized user ASR turn in reconstruction mode should
 * be sent to Gemini. Short meaningful utterances ("Water please", "Need help",
 * "Pain left", "Want water", "I see") are ALWAYS evaluated; only empty text,
 * pure hesitation/filler, or turns manually marked as partner speech are skipped.
 */
export function assessReconstructionOpportunity(
  latestFinalUtterance: ConversationTurn,
): OpportunityAssessment {
  const inspection = inspectUtteranceForEvaluation(latestFinalUtterance.text);

  if (latestFinalUtterance.role === "speaker") {
    return {
      shouldEvaluate: false,
      isShortAcknowledgment: false,
      hasPendingPromptInHistory: false,
      reason: "Turn is marked as partner speech",
      speechAct: inspection.speechAct,
      backchannelCategory: inspection.backchannelCategory,
    };
  }

  if (!inspection.trimmedRaw || inspection.isPureFiller) {
    return {
      shouldEvaluate: false,
      isShortAcknowledgment: false,
      hasPendingPromptInHistory: false,
      reason: "Pure hesitation/filler with no speech content to reconstruct",
      speechAct: "pure_filler",
      backchannelCategory: "none",
    };
  }

  return {
    shouldEvaluate: true,
    isShortAcknowledgment: inspection.isShortAcknowledgment,
    hasPendingPromptInHistory: false,
    reason: "User speech eligible for contextual message reconstruction",
    speechAct: inspection.speechAct,
    backchannelCategory: inspection.backchannelCategory,
  };
}

/**
 * Returns chronological finalized turns merging both finalized utterances
 * (with capture-mode defaults and optional manual role overrides) and
 * confirmed user turns without applying the 14-turn display cap.
 * Raw utterances superseded by a confirmed reconstruction (`replacedUtteranceKeys`)
 * are omitted from the conversational history while leaving raw transcript records intact.
 */
export function buildAllFinalTurns(
  finalizedUtterances: FinalizedUtterance[],
  userTurns: ConversationTurn[],
  roleOverrides?: SpeakerRoleOverrides,
  utteranceModes?: UtteranceCaptureModes,
  replacedUtteranceKeys?: ReadonlySet<string>,
  defaultMode: SuggestionMode = "reply",
): ConversationTurn[] {
  const speakerTurns: ConversationTurn[] = finalizedUtterances
    .filter((u) => u.text.trim().length > 0)
    .map((u) => {
      const captureMode: SuggestionMode = utteranceModes?.[u.id] ?? defaultMode;
      const defaultRole: ConversationRole =
        captureMode === "reconstruct" ? "user" : "speaker";
      const resolvedRole: ConversationRole =
        roleOverrides?.[u.id] ?? defaultRole;
      return {
        turnKey: u.id,
        role: resolvedRole,
        text: u.text.trim(),
        timestamp: u.timestamp,
        isFinal: true,
        ...(u.acousticMetadata ? { acousticMetadata: u.acousticMetadata } : {}),
      };
    });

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

  if (replacedUtteranceKeys && replacedUtteranceKeys.size > 0) {
    return merged.filter((t) => !replacedUtteranceKeys.has(t.turnKey));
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

function buildPointForTurn(turn: ConversationTurn): string {
  const snippet = formatSnippet(turn.text, 120);
  return turn.role === "user"
    ? `User confirmed: "${snippet}"`
    : `Speaker noted: "${snippet}"`;
}

/**
 * Deterministically synchronizes the compact context summary whenever a user
 * confirms a reply or a finalized speaker turn is locally skipped without a
 * Gemini call, preserving existing topic context without extra API requests.
 */
export function syncContextSummaryWithTurn(
  previous: ConversationContextSummary | null,
  turn: ConversationTurn,
  options?: { replacedRawTexts?: string[] },
): ConversationContextSummary | null {
  const trimmed = turn.text.trim();
  if (!trimmed) return previous;

  const inspection = inspectUtteranceForEvaluation(trimmed);
  if (inspection.isPureFiller) {
    return previous;
  }

  const point = buildPointForTurn(turn);
  const replacedPoints = new Set<string>();
  for (const rawText of options?.replacedRawTexts ?? []) {
    const rawSnippet = formatSnippet(rawText, 120);
    if (!rawSnippet) continue;
    replacedPoints.add(`User confirmed: "${rawSnippet}"`);
    replacedPoints.add(`Speaker noted: "${rawSnippet}"`);
  }

  if (!previous) {
    return {
      currentTopic: "Ongoing conversation",
      summaryLine: point,
      discussionPoints: [point],
    };
  }

  const snippet = formatSnippet(trimmed, 120);
  const altPoint =
    turn.role === "user"
      ? `Speaker noted: "${snippet}"`
      : `User confirmed: "${snippet}"`;

  const existingPoints = previous.discussionPoints.filter(
    (p) => p !== point && p !== altPoint && !replacedPoints.has(p),
  );
  const nextPoints = [...existingPoints, point].slice(-4);

  let nextSummaryLine = previous.summaryLine;
  if (turn.role === "user") {
    const baseWithoutOldReply = previous.summaryLine
      .replace(/\s*User replied:\s*"[^"]*"\.?$/i, "")
      .trim();
    const cleanedBase = replacedPoints.has(baseWithoutOldReply)
      ? ""
      : baseWithoutOldReply;
    const replySuffix = `User replied: "${formatSnippet(trimmed, 100)}".`;
    const maxBaseLength = Math.max(40, 360 - replySuffix.length - 1);
    const boundedBase =
      cleanedBase.length > maxBaseLength
        ? `${cleanedBase.slice(0, maxBaseLength - 1).trimEnd()}…`
        : cleanedBase;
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

/**
 * Deterministically reconciles the compact context summary after a manual
 * speaker-role override (or undo) without mutating raw transcripts or adding
 * duplicate entries for the same utterance.
 */
export function reconcileContextSummaryForRoleChange(
  previous: ConversationContextSummary | null,
  changedTurn: ConversationTurn,
  allTurns: ConversationTurn[],
): ConversationContextSummary | null {
  if (!previous) return null;

  const snippet120 = formatSnippet(changedTurn.text, 120);
  const snippet100 = formatSnippet(changedTurn.text, 100);
  const speakerPoint = `Speaker noted: "${snippet120}"`;
  const userPoint = `User confirmed: "${snippet120}"`;
  const targetPoint = changedTurn.role === "user" ? userPoint : speakerPoint;

  let replacedExistingPoint = false;
  const dedupedPoints: string[] = [];
  const seen = new Set<string>();

  for (const existing of previous.discussionPoints) {
    const mapped =
      existing === speakerPoint || existing === userPoint
        ? ((replacedExistingPoint = true), targetPoint)
        : existing;
    if (!seen.has(mapped)) {
      seen.add(mapped);
      dedupedPoints.push(mapped);
    }
  }

  if (!replacedExistingPoint && !seen.has(targetPoint)) {
    dedupedPoints.push(targetPoint);
  }

  const nextPoints = dedupedPoints.slice(-4);
  const latestUserTurn = [...allTurns]
    .reverse()
    .find((turn) => turn.role === "user" && turn.text.trim().length > 0);

  let nextSummaryLine = previous.summaryLine
    .replace(/\s*User replied:\s*"[^"]*"\.?$/i, "")
    .trim();

  if (nextSummaryLine === speakerPoint || nextSummaryLine === userPoint) {
    nextSummaryLine = targetPoint;
  }

  if (latestUserTurn) {
    const replySuffix = `User replied: "${formatSnippet(latestUserTurn.text, 100)}".`;
    const maxBaseLength = Math.max(40, 360 - replySuffix.length - 1);
    const boundedBase =
      nextSummaryLine.length > maxBaseLength
        ? `${nextSummaryLine.slice(0, maxBaseLength - 1).trimEnd()}…`
        : nextSummaryLine;
    nextSummaryLine = boundedBase
      ? `${boundedBase} ${replySuffix}`
      : replySuffix;
  } else if (nextSummaryLine.includes(`"${snippet100}"`) && !nextSummaryLine) {
    nextSummaryLine = targetPoint;
  }

  return {
    currentTopic: previous.currentTopic,
    summaryLine: nextSummaryLine || targetPoint,
    discussionPoints: nextPoints,
  };
}

export type RoleChangeSuffixDecision =
  | { action: "none" }
  | { action: "evaluate"; targetTurn: ConversationTurn }
  | { action: "no_opportunity"; targetTurn: ConversationTurn; reason: string };

/**
 * Deterministically reassesses the conversation suffix from `changedTurnKey`
 * onward after a speaker-role change/undo without mutating or reordering turns.
 */
export function reassessAfterRoleChange(
  allTurns: ConversationTurn[],
  changedTurnKey: string,
  activeMode: SuggestionMode = "reply",
): RoleChangeSuffixDecision {
  const changedIndex = allTurns.findIndex((t) => t.turnKey === changedTurnKey);
  if (changedIndex === -1 || allTurns.length === 0) {
    return { action: "none" };
  }

  const lastTurn = allTurns[allTurns.length - 1];

  if (activeMode === "reconstruct") {
    if (lastTurn.role === "speaker") {
      return {
        action: "no_opportunity",
        targetTurn: lastTurn,
        reason: "Turn is marked as partner speech.",
      };
    }
    if (lastTurn.turnKey.startsWith("user:")) {
      return { action: "none" };
    }
    const assessment = assessReconstructionOpportunity(lastTurn);
    if (assessment.shouldEvaluate) {
      return { action: "evaluate", targetTurn: lastTurn };
    }
    return {
      action: "no_opportunity",
      targetTurn: lastTurn,
      reason: assessment.reason,
    };
  }

  if (lastTurn.role === "user") {
    return { action: "none" };
  }

  const lastTurnPrior = allTurns.slice(0, -1);
  const lastAssessment = assessResponseOpportunity(lastTurn, lastTurnPrior);
  if (lastAssessment.shouldEvaluate) {
    return { action: "evaluate", targetTurn: lastTurn };
  }

  const promptStateAtEnd = deriveOpenPromptState(allTurns);
  if (promptStateAtEnd.activePromptTurn) {
    const activePromptIndex = allTurns.findIndex(
      (t) => t.turnKey === promptStateAtEnd.activePromptTurn?.turnKey,
    );
    if (activePromptIndex >= changedIndex) {
      return {
        action: "evaluate",
        targetTurn: promptStateAtEnd.activePromptTurn,
      };
    }
  }

  return {
    action: "no_opportunity",
    targetTurn: lastTurn,
    reason: lastAssessment.reason,
  };
}

// ---------------------------------------------------------------------------
// Task B: Conservative continuation-aware buffering and evaluation assembly
// ---------------------------------------------------------------------------

const TRAILING_CUTOFF_DASH_RE = /(?:[—–]|--|(?:\s|^)-|(?<=\S)-)$/;
const DANGLING_NON_PREPOSITION_END_RE =
  /\b(?:the|a|an|my|your|our|their|its|and|or|but|because|since|although|unless|while|if|when|whether|until|that)\s*$/i;
const DANGLING_PREPOSITION_END_RE =
  /\b(?:to|for|with|from|into|about|of)\s*$/i;
const SUBORDINATE_OPENER_RE =
  /^(?:because|since|although|though|unless|while|whereas|whenever|wherever|until|before|after|once|if|when)\b/i;
const SUBORDINATE_SECOND_CLAUSE_RE =
  /^(?:because|since|although|though|unless|while|whereas|whenever|wherever|until|before|after|once|if|when)\s+\S+(?:\s+\S+){1,6}\s+(?:i|i'm|i've|i'd|i'll|we|we're|we've|you|you're|he|he's|she|she's|they|they're|it|it's|there)\s+\w+/i;
const CONTINUATION_COORDINATOR_RE =
  /^(?:and|but|or|so|because|plus|though|although|except|especially|unless)\b/i;
const CONTINUATION_PREPOSITION_LEAD_RE =
  /^(?:to|for|with|from|into|about|which|who|where)\b/i;
const SELF_CORRECTION_LEAD_RE =
  /^(?:(?:oh|ah|uh|wait|sorry),?\s+)*(?:actually,?\s+(?:no|wait|i meant|sorry|never\s*mind|nevermind|forget it|scratch that|cancel that)\b|(?:i meant|what i meant|sorry,?\s*i meant|no,?\s*(?:wait|actually|i meant|sorry)|wait,?\s*(?:no|actually|i meant)|or rather)\b)/i;

export function getTurnSessionPrefix(turnKey: string): string | null {
  const colonIdx = turnKey.indexOf(":");
  if (colonIdx <= 0) return null;
  const prefix = turnKey.slice(0, colonIdx);
  return /^\d+$/.test(prefix) ? prefix : null;
}

export function assembleContinuationTexts(texts: string[]): string {
  return texts
    .map((t) => t.trim())
    .filter(Boolean)
    .join(" ")
    .replace(/\s+/g, " ")
    .trim();
}

export function isSelfCorrectionContinuation(rawText: string): boolean {
  return SELF_CORRECTION_LEAD_RE.test(rawText.trim());
}

/**
 * Returns true only when an utterance has clear linguistic incompleteness
 * (cut-off dash, dangling determiner/conjunction/preposition, unclosed
 * subordinate clause, or brief non-backchannel fragment) warranting a short
 * continuation wait. Standalone backchannels, greetings, closures, and
 * complete questions/statements return false immediately.
 */
export function isUtteranceIncompleteForEvaluation(rawText: string): boolean {
  const trimmed = rawText.trim();
  if (!trimmed) return false;

  if (TRAILING_CUTOFF_DASH_RE.test(trimmed)) {
    return true;
  }

  const inspect = inspectUtteranceForEvaluation(trimmed);
  if (
    inspect.isPureFiller ||
    inspect.isShortAcknowledgment ||
    inspect.isRoutineStatusReply ||
    inspect.isAbandonmentOrClosure ||
    inspect.isRhetorical ||
    inspect.isSelfAnswered ||
    inspect.speechAct === "routine_greeting_inquiry"
  ) {
    return false;
  }

  const hasTerminalQuestionOrExclaim = /[?!]+$/.test(trimmed);
  const noPunct = trimmed.replace(/[.!,?]+$/g, "").trim();
  if (!noPunct) return false;

  if (DANGLING_NON_PREPOSITION_END_RE.test(noPunct)) {
    return true;
  }

  if (hasTerminalQuestionOrExclaim) {
    return false;
  }

  const leadingLower = stripLeadingClauseDiscourse(noPunct);
  const isWhClause =
    WH_AUX_QUESTION_RE.test(leadingLower) ||
    WH_SPECIFIER_QUESTION_RE.test(leadingLower);

  if (!isWhClause && DANGLING_PREPOSITION_END_RE.test(noPunct)) {
    return true;
  }

  if (!isWhClause && SUBORDINATE_OPENER_RE.test(noPunct)) {
    const hasCommaMainClause = /,\s*\S+/.test(trimmed);
    const hasSecondClause = SUBORDINATE_SECOND_CLAUSE_RE.test(noPunct);
    const wordCount = noPunct.split(/\s+/).filter(Boolean).length;
    if (!hasCommaMainClause && !hasSecondClause && wordCount <= 8) {
      return true;
    }
  }

  if (inspect.speechAct === "brief_fragment") {
    return true;
  }

  return false;
}

function isConfirmedUserTurn(turn: ConversationTurn): boolean {
  return turn.role === "user" && turn.turnKey.startsWith("user:");
}

export function shouldMergeContinuationTurn(params: {
  prevTurns: ConversationTurn[];
  nextTurn: ConversationTurn;
  gapMs: number;
  prevWasBufferedIncomplete: boolean;
  hasInterveningUserTurn?: boolean;
  mode?: SuggestionMode;
}): boolean {
  const { prevTurns, nextTurn, gapMs, prevWasBufferedIncomplete } = params;
  const mode: SuggestionMode = params.mode ?? "reply";
  if (prevTurns.length === 0 || params.hasInterveningUserTurn) {
    return false;
  }
  if (prevTurns.some((t) => t.turnKey === nextTurn.turnKey)) {
    return false;
  }

  if (mode === "reconstruct") {
    if (
      prevTurns.some((t) => t.role !== "user" || isConfirmedUserTurn(t)) ||
      nextTurn.role !== "user" ||
      isConfirmedUserTurn(nextTurn)
    ) {
      return false;
    }
  } else {
    if (
      prevTurns.some((t) => t.role === "user") ||
      nextTurn.role === "user"
    ) {
      return false;
    }
  }

  const prevLast = prevTurns[prevTurns.length - 1];
  const prevSession = getTurnSessionPrefix(prevLast.turnKey);
  const nextSession = getTurnSessionPrefix(nextTurn.turnKey);
  if (prevSession && nextSession && prevSession !== nextSession) {
    return false;
  }

  if (!prevWasBufferedIncomplete && gapMs > IN_FLIGHT_MERGE_WINDOW_MS) {
    return false;
  }

  const nextTrimmed = nextTurn.text.trim();
  if (!nextTrimmed || TOPIC_SHIFT_CUE_RE.test(nextTrimmed)) {
    return false;
  }

  const nextInspect = inspectUtteranceForEvaluation(nextTrimmed);
  if (
    nextInspect.isPureFiller ||
    nextInspect.speechAct === "routine_greeting_inquiry" ||
    nextInspect.speechAct === "routine_status_reply" ||
    nextInspect.speechAct === "passive_backchannel" ||
    nextInspect.speechAct === "phatic_reaction" ||
    nextInspect.speechAct === "confirm_or_ack_token" ||
    nextInspect.speechAct === "rhetorical_question"
  ) {
    return false;
  }

  const prevAssembledText = assembleContinuationTexts(
    prevTurns.map((t) => t.text),
  );
  const prevIncomplete =
    prevWasBufferedIncomplete ||
    isUtteranceIncompleteForEvaluation(prevAssembledText);
  const prevInspect = inspectUtteranceForEvaluation(prevAssembledText);
  const isSelfCorrection = isSelfCorrectionContinuation(nextTrimmed);

  if (prevIncomplete) {
    // Allow completing fragments, repairs, or explicit mid-thought abandonments
    return (
      !nextInspect.isSelfAnswered ||
      isSelfCorrection ||
      nextInspect.isAbandonmentOrClosure
    );
  }

  // Previous unit is already complete: block merging complete questions/prompts/closures
  // unless the incoming fragment is an explicit self-correction.
  if (
    prevInspect.hasQuestionCue ||
    prevInspect.hasPromptCue ||
    prevInspect.isAbandonmentOrClosure ||
    prevInspect.isSelfAnswered
  ) {
    return isSelfCorrection || nextInspect.isAbandonmentOrClosure;
  }

  if (isSelfCorrection) {
    return true;
  }

  // Previous unit is a complete statement: merge only when the follow-up is a
  // connected clause/fragment (coordinating/subordinating lead or preposition/lowercase lead),
  // never when it opens an independent question or unrelated complete statement.
  if (nextInspect.hasQuestionCue || nextInspect.hasPromptCue) {
    return false;
  }

  const startsLowercase = /^[a-z]/.test(nextTrimmed);
  const hasCoordinatorLead = CONTINUATION_COORDINATOR_RE.test(nextTrimmed);
  const nextLower = stripLeadingClauseDiscourse(nextTrimmed);
  const isWhNext =
    WH_AUX_QUESTION_RE.test(nextLower) ||
    WH_SPECIFIER_QUESTION_RE.test(nextLower);
  const hasPrepositionLead =
    !isWhNext && CONTINUATION_PREPOSITION_LEAD_RE.test(nextTrimmed);

  return startsLowercase || hasCoordinatorLead || hasPrepositionLead;
}

export interface ContinuationBuffer {
  turns: ConversationTurn[];
  startedAtMs: number;
  lastUpdatedAtMs: number;
}

export interface RecentEvaluatedUnit {
  turns: ConversationTurn[];
  arrivedAtMs: number;
}

export type BufferStepResult =
  | {
      kind: "hold";
      buffer: ContinuationBuffer;
      waitMs: number;
    }
  | {
      kind: "ignore_filler_keep_buffer";
      buffer: ContinuationBuffer;
      waitMs: number;
    }
  | {
      kind: "flush_and_hold_next";
      flushedTurns: ConversationTurn[];
      nextBuffer: ContinuationBuffer;
      waitMs: number;
    }
  | {
      kind: "flush_now";
      turnsToEvaluate: ConversationTurn[];
      mergedWithRecent: boolean;
      invalidatedPreviousTurnKey: string | null;
    }
  | {
      kind: "flush_previous_then_evaluate_next";
      flushedTurns: ConversationTurn[];
      nextTurn: ConversationTurn;
    };

export function computeContinuationWaitMs(
  buffer: ContinuationBuffer,
  nowMs: number,
  options?: { hasActivePartial?: boolean },
): number {
  const maxRemaining = Math.max(
    0,
    buffer.startedAtMs + MAX_CONTINUATION_BUFFER_MS - nowMs,
  );
  if (maxRemaining === 0) return 0;
  const idleWait = options?.hasActivePartial
    ? CONTINUATION_PARTIAL_EXTEND_MS
    : CONTINUATION_IDLE_WAIT_MS;
  return Math.min(idleWait, maxRemaining);
}

/**
 * Pure continuation-buffer state transition for incoming finalized turns.
 */
export function stepContinuationBuffer(params: {
  buffer: ContinuationBuffer | null;
  recentUnit: RecentEvaluatedUnit | null;
  nextTurn: ConversationTurn;
  nowMs: number;
  hasInterveningUserTurn?: boolean;
  mode?: SuggestionMode;
}): BufferStepResult {
  const { buffer, recentUnit, nextTurn, nowMs, hasInterveningUserTurn } = params;
  const mode: SuggestionMode = params.mode ?? "reply";

  const bypassBuffering =
    mode === "reconstruct"
      ? nextTurn.role !== "user" || isConfirmedUserTurn(nextTurn)
      : nextTurn.role === "user";

  if (bypassBuffering) {
    if (buffer) {
      return {
        kind: "flush_previous_then_evaluate_next",
        flushedTurns: buffer.turns,
        nextTurn,
      };
    }
    return {
      kind: "flush_now",
      turnsToEvaluate: [nextTurn],
      mergedWithRecent: false,
      invalidatedPreviousTurnKey: null,
    };
  }

  const nextInspect = inspectUtteranceForEvaluation(nextTurn.text);
  if (nextInspect.isPureFiller) {
    if (buffer) {
      return {
        kind: "ignore_filler_keep_buffer",
        buffer,
        waitMs: computeContinuationWaitMs(buffer, nowMs),
      };
    }
    return {
      kind: "flush_now",
      turnsToEvaluate: [nextTurn],
      mergedWithRecent: false,
      invalidatedPreviousTurnKey: null,
    };
  }

  if (buffer) {
    const canMerge = shouldMergeContinuationTurn({
      prevTurns: buffer.turns,
      nextTurn,
      gapMs: Math.max(0, nowMs - buffer.lastUpdatedAtMs),
      prevWasBufferedIncomplete: true,
      hasInterveningUserTurn,
      mode,
    });

    if (canMerge) {
      const mergedTurns = [...buffer.turns, nextTurn];
      const nextBuffer: ContinuationBuffer = {
        turns: mergedTurns,
        startedAtMs: buffer.startedAtMs,
        lastUpdatedAtMs: nowMs,
      };
      const assembledText = assembleContinuationTexts(
        mergedTurns.map((t) => t.text),
      );
      const waitRemaining = computeContinuationWaitMs(nextBuffer, nowMs);
      if (isUtteranceIncompleteForEvaluation(assembledText) && waitRemaining > 0) {
        return {
          kind: "hold",
          buffer: nextBuffer,
          waitMs: waitRemaining,
        };
      }
      return {
        kind: "flush_now",
        turnsToEvaluate: mergedTurns,
        mergedWithRecent: false,
        invalidatedPreviousTurnKey: null,
      };
    }

    if (isUtteranceIncompleteForEvaluation(nextTurn.text)) {
      const nextBuffer: ContinuationBuffer = {
        turns: [nextTurn],
        startedAtMs: nowMs,
        lastUpdatedAtMs: nowMs,
      };
      return {
        kind: "flush_and_hold_next",
        flushedTurns: buffer.turns,
        nextBuffer,
        waitMs: CONTINUATION_IDLE_WAIT_MS,
      };
    }

    return {
      kind: "flush_previous_then_evaluate_next",
      flushedTurns: buffer.turns,
      nextTurn,
    };
  }

  if (
    recentUnit &&
    shouldMergeContinuationTurn({
      prevTurns: recentUnit.turns,
      nextTurn,
      gapMs: Math.max(0, nowMs - recentUnit.arrivedAtMs),
      prevWasBufferedIncomplete: false,
      hasInterveningUserTurn,
      mode,
    })
  ) {
    const mergedTurns = [...recentUnit.turns, nextTurn];
    const previousTailKey =
      recentUnit.turns[recentUnit.turns.length - 1]?.turnKey ?? null;
    return {
      kind: "flush_now",
      turnsToEvaluate: mergedTurns,
      mergedWithRecent: true,
      invalidatedPreviousTurnKey: previousTailKey,
    };
  }

  if (isUtteranceIncompleteForEvaluation(nextTurn.text)) {
    const nextBuffer: ContinuationBuffer = {
      turns: [nextTurn],
      startedAtMs: nowMs,
      lastUpdatedAtMs: nowMs,
    };
    return {
      kind: "hold",
      buffer: nextBuffer,
      waitMs: CONTINUATION_IDLE_WAIT_MS,
    };
  }

  return {
    kind: "flush_now",
    turnsToEvaluate: [nextTurn],
    mergedWithRecent: false,
    invalidatedPreviousTurnKey: null,
  };
}

export function mergeAcousticMetadata(
  turns: ConversationTurn[],
): UtteranceAcousticMetadata | undefined {
  const metas = turns
    .map((t) => t.acousticMetadata)
    .filter((m): m is UtteranceAcousticMetadata => Boolean(m));
  if (metas.length === 0) return undefined;
  if (metas.length === 1) return metas[0];

  const allWords: UtteranceWordTiming[] = [];
  for (const meta of metas) {
    if (meta.words) {
      for (const w of meta.words) {
        allWords.push(w);
      }
    }
  }

  const wordCount =
    allWords.length > 0
      ? allWords.length
      : metas.reduce((sum, m) => sum + (m.wordCount || 0), 0);

  let durationMs: number | undefined;
  if (allWords.length > 0) {
    const minStart = Math.min(...allWords.map((w) => w.startMs));
    const maxEnd = Math.max(...allWords.map((w) => w.endMs));
    durationMs = Math.max(0, maxEnd - minStart);
  } else {
    const durations = metas
      .map((m) => m.durationMs)
      .filter((d): d is number => typeof d === "number" && Number.isFinite(d));
    if (durations.length > 0) {
      durationMs = durations.reduce((sum, d) => sum + d, 0);
    }
  }

  let avgWordConfidence: number | undefined;
  let minWordConfidence: number | undefined;
  if (allWords.length > 0) {
    const totalConf = allWords.reduce((sum, w) => sum + w.confidence, 0);
    avgWordConfidence =
      Math.round((totalConf / allWords.length) * 1000) / 1000;
    minWordConfidence =
      Math.round(Math.min(...allWords.map((w) => w.confidence)) * 1000) / 1000;
  } else {
    const avgs = metas
      .map((m) => m.avgWordConfidence)
      .filter((c): c is number => typeof c === "number" && Number.isFinite(c));
    if (avgs.length > 0) {
      avgWordConfidence =
        Math.round((avgs.reduce((s, c) => s + c, 0) / avgs.length) * 1000) / 1000;
    }
    const mins = metas
      .map((m) => m.minWordConfidence)
      .filter((c): c is number => typeof c === "number" && Number.isFinite(c));
    if (mins.length > 0) {
      minWordConfidence = Math.min(...mins);
    }
  }

  const lowSeen = new Set<string>();
  const lowConfidenceWords: string[] = [];
  for (const meta of metas) {
    for (const word of meta.lowConfidenceWords ?? []) {
      const key = word.toLowerCase();
      if (!lowSeen.has(key) && lowConfidenceWords.length < 12) {
        lowSeen.add(key);
        lowConfidenceWords.push(word);
      }
    }
  }

  const lastMeta = metas[metas.length - 1];

  return {
    ...(durationMs !== undefined ? { durationMs } : {}),
    wordCount,
    ...(avgWordConfidence !== undefined ? { avgWordConfidence } : {}),
    ...(minWordConfidence !== undefined ? { minWordConfidence } : {}),
    ...(lastMeta.endOfTurnConfidence !== undefined
      ? { endOfTurnConfidence: lastMeta.endOfTurnConfidence }
      : {}),
    ...(lowConfidenceWords.length > 0 ? { lowConfidenceWords } : {}),
    ...(allWords.length > 0 ? { words: allWords.slice(0, 64) } : {}),
  };
}

/**
 * Projects raw chronological turns into evaluation-only turns by collapsing
 * contiguous speaker-attributed continuation groups without mutating or
 * duplicating raw transcript entries. Groups break automatically if any member
 * is marked as `"user"` or a user turn intervenes.
 */
export function buildEvaluationTurns(
  allFinalTurns: ConversationTurn[],
  groups: ContinuationAssemblyGroup[],
): ConversationTurn[] {
  if (groups.length === 0 || allFinalTurns.length === 0) {
    return allFinalTurns;
  }

  const groupByFirstKey = new Map<string, ContinuationAssemblyGroup>();
  for (const g of groups) {
    if (g.contributingTurnKeys.length > 1) {
      groupByFirstKey.set(g.contributingTurnKeys[0], g);
    }
  }

  const result: ConversationTurn[] = [];
  let i = 0;
  while (i < allFinalTurns.length) {
    const turn = allFinalTurns[i];
    const group = groupByFirstKey.get(turn.turnKey);
    const expectedRole: ConversationRole = group?.role ?? "speaker";

    if (
      group &&
      turn.role === expectedRole &&
      !isConfirmedUserTurn(turn) &&
      i + group.contributingTurnKeys.length <= allFinalTurns.length
    ) {
      const slice = allFinalTurns.slice(
        i,
        i + group.contributingTurnKeys.length,
      );
      const matchesExactly = slice.every(
        (candidate, idx) =>
          candidate.role === expectedRole &&
          !isConfirmedUserTurn(candidate) &&
          candidate.turnKey === group.contributingTurnKeys[idx],
      );
      if (matchesExactly) {
        const lastSliceTurn = slice[slice.length - 1];
        const mergedAcoustic = mergeAcousticMetadata(slice);
        result.push({
          turnKey: lastSliceTurn.turnKey,
          role: expectedRole,
          text: assembleContinuationTexts(slice.map((t) => t.text)),
          timestamp: lastSliceTurn.timestamp,
          isFinal: true,
          ...(mergedAcoustic ? { acousticMetadata: mergedAcoustic } : {}),
        });
        i += slice.length;
        continue;
      }
    }

    result.push(turn);
    i += 1;
  }

  return result;
}

export function buildTargetTurnFromGroup(
  turns: ConversationTurn[],
  utterances: FinalizedUtterance[],
): SuggestionTargetTurn {
  const lastTurn = turns[turns.length - 1];
  const lastIndex = utterances.findIndex((u) => u.id === lastTurn.turnKey);
  const firstTurn = turns[0];
  const firstIndex = utterances.findIndex((u) => u.id === firstTurn.turnKey);
  const assembledText = assembleContinuationTexts(turns.map((t) => t.text));

  return {
    turnKey: lastTurn.turnKey,
    ...(lastIndex !== -1 ? { turnNumber: lastIndex + 1 } : {}),
    ...(turns.length > 1 && firstIndex !== -1
      ? { startTurnNumber: firstIndex + 1 }
      : {}),
    ...(turns.length > 1
      ? { contributingTurnKeys: turns.map((t) => t.turnKey) }
      : {}),
    text: assembledText,
    timestamp: lastTurn.timestamp,
  };
}

export function targetTurnReferencesUtterance(
  target: SuggestionTargetTurn | null | undefined,
  utteranceId: string,
): boolean {
  if (!target) return false;
  if (target.turnKey === utteranceId) return true;
  return Boolean(target.contributingTurnKeys?.includes(utteranceId));
}


