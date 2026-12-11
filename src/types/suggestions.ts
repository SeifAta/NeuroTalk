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

export interface SuggestedResponse {
  id: string;
  rank: number;
  text: string;
  intentLabel?: string;
  relevanceScore: number;
}

export interface SuggestionRequestPayload {
  history: ConversationTurn[];
  latestFinalUtterance: ConversationTurn;
  activePartialText?: string;
  previousContextSummary?: ConversationContextSummary | null;
  forceSuggest?: boolean;
}

export interface SuggestionApiResponse {
  opportunity: OpportunityDecision;
  context: ConversationContextSummary;
  suggestions: SuggestedResponse[];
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

export interface OpportunityAssessment {
  shouldEvaluate: boolean;
  isShortAcknowledgment: boolean;
  hasPendingPromptInHistory: boolean;
  reason: string;
}
