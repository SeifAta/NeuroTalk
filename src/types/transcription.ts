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

export interface FinalizedUtterance {
  id: string;
  turnOrder: number;
  text: string;
  timestamp: string;
}
