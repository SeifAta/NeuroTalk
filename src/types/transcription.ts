export type ListeningStatus =
  | "idle"
  | "requesting_permission"
  | "connecting"
  | "listening"
  | "stopping"
  | "error";

export type TranscriptionErrorCategory =
  | "permission"
  | "auth"
  | "connection"
  | "audio";

export interface TranscriptionError {
  category: TranscriptionErrorCategory;
  title: string;
  message: string;
}

export interface UtteranceWordTiming {
  text: string;
  startMs: number;
  endMs: number;
  confidence: number;
}

export interface UtteranceAcousticMetadata {
  durationMs?: number;
  wordCount: number;
  avgWordConfidence?: number;
  minWordConfidence?: number;
  endOfTurnConfidence?: number;
  lowConfidenceWords?: string[];
  words?: UtteranceWordTiming[];
}

export interface FinalizedUtterance {
  id: string;
  turnOrder: number;
  text: string;
  timestamp: string;
  acousticMetadata?: UtteranceAcousticMetadata;
}
