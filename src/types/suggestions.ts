import type { UtteranceAcousticMetadata } from "./transcription";

export type ConversationRole = "speaker" | "user";

/**
 * A single conversational turn in NeuroTalk's rolling context.
 * `text` is always stored verbatim (preserving fillers and disfluencies).
 */
export interface ConversationTurn {
  turnKey: string;
  role: ConversationRole;
  text: string;
  timestamp: string;
  isFinal: boolean;
  acousticMetadata?: UtteranceAcousticMetadata;
}

export type EarlyOpportunitySignal =
  | "none"
  | "developing_question"
  | "developing_request"
  | "developing_statement";

export interface LiveConversationContext {
  turns: ConversationTurn[];
  hasActivePartial: boolean;
  activePartialText: string;
  earlySignal: EarlyOpportunitySignal;
}

export interface OpportunityDecision {
  shouldSuggest: boolean;
  reason: string;
}

export interface ConversationContextSummary {
  currentTopic: string;
  summaryLine: string;
  discussionPoints: string[];
}

export type SuggestionMode = "reconstruct" | "reply";

export type ReconstructionCandidateKind =
  | "reconstruction"
  | "alternative"
  | "clarification";

export type ReconstructionUncertaintyLevel = "clear" | "uncertain";

export interface SuggestedResponse {
  id: string;
  rank: number;
  text: string;
  intentLabel?: string;
  candidateKind?: ReconstructionCandidateKind;
  relevanceScore: number;
}

export interface PhoneticEvidence {
  ipaSequence: string;
  tokenCount: number;
  sampleDurationMs: number;
  truncated: boolean;
  source: string;
  confidenceNote: string;
}

export interface SuggestionRequestPayload {
  mode?: SuggestionMode;
  history: ConversationTurn[];
  latestFinalUtterance: ConversationTurn;
  activePartialText?: string;
  previousContextSummary?: ConversationContextSummary | null;
  forceSuggest?: boolean;
  phoneticEvidence?: PhoneticEvidence;
}

export interface SuggestionApiResponse {
  mode?: SuggestionMode;
  opportunity: OpportunityDecision;
  context: ConversationContextSummary;
  suggestions: SuggestedResponse[];
  uncertaintyLevel?: ReconstructionUncertaintyLevel;
  uncertaintyReason?: string;
  requiresClarification?: boolean;
  clarificationPrompt?: string;
}

export type SuggestionStatus =
  | "idle"
  | "evaluating"
  | "ready"
  | "no_opportunity"
  | "error";

export interface SuggestionError {
  code: string;
  message: string;
}

export type SpeechActKind =
  | "pure_filler"
  | "direct_question"
  | "indirect_request"
  | "rhetorical_question"
  | "abandoned_question"
  | "self_answered_question"
  | "closure_abandonment"
  | "passive_backchannel"
  | "phatic_reaction"
  | "confirm_or_ack_token"
  | "routine_status_reply"
  | "routine_greeting_inquiry"
  | "declarative_statement"
  | "brief_fragment";

export type BackchannelCategory =
  | "none"
  | "passive_backchannel"
  | "phatic_reaction"
  | "confirm_or_ack_token"
  | "routine_status_reply";

export type OpenPromptOutcome =
  | "still_open"
  | "answered_or_resolved"
  | "topic_shifted"
  | "abandoned"
  | "self_answered";

export type OpenPromptKind =
  | "yn_question"
  | "wh_question"
  | "indirect_request"
  | "greeting_inquiry";

export interface OpenPromptState {
  activePromptTurn: ConversationTurn | null;
  promptKind: OpenPromptKind | null;
  outcome: OpenPromptOutcome;
  turnsSincePrompt: number;
}

export interface SuggestionTargetTurn {
  turnKey: string;
  turnNumber?: number;
  startTurnNumber?: number;
  contributingTurnKeys?: string[];
  text: string;
  timestamp: string;
}

export interface ContinuationAssemblyGroup {
  targetTurnKey: string;
  contributingTurnKeys: string[];
  role?: ConversationRole;
}

export type SpeakerRoleOverrides = Record<string, ConversationRole>;

export type UtteranceCaptureModes = Record<string, SuggestionMode>;

export type ReconstructedTurnReplacements = Record<string, string[]>;

export interface OpportunityAssessment {
  shouldEvaluate: boolean;
  isShortAcknowledgment: boolean;
  hasPendingPromptInHistory: boolean;
  reason: string;
  speechAct?: SpeechActKind;
  backchannelCategory?: BackchannelCategory;
  promptState?: OpenPromptState;
}

