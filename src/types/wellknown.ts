export type WellknownCapabilityCategoryId =
  | "speech_recognition"
  | "audio_transcription"
  | "phoneme_analysis"
  | "speech_synthesis"
  | "semantic_language"
  | "all_speech";

export type WellknownResourceKind = "agent" | "mcp_server" | "tool" | "api" | "unknown";

export type WellknownProtocol = "mcp" | "a2a" | "openapi" | "http";

export type WellknownObservedStatus =
  | "live"
  | "recently_observed"
  | "unavailable"
  | "unknown";

export interface WellknownCapabilityItem {
  slug: string;
  name: string;
  confidence?: number;
  provenance: "declared" | "derived" | "claimed";
}

export interface DiscoveredToolResource {
  id: string;
  handle: string;
  name: string;
  description: string | null;
  resourceType: WellknownResourceKind;
  protocols: WellknownProtocol[];
  endpointUrl: string | null;
  endpointDisplay: string | null;
  wellknownRecordUrl: string;
  publisherName: string | null;
  declaredCapabilities: WellknownCapabilityItem[];
  derivedCapabilities: WellknownCapabilityItem[];
  declaredTools: string[];
  observedStatus: WellknownObservedStatus;
  observedStatusReason: string | null;
  lastCheckedAt: string | null;
  lastObservedOkAt: string | null;
  publisherVerified: boolean;
  publisherVerifiedAt: string | null;
  provenanceSources: Array<{
    source: string;
    fetchedAt: string | null;
  }>;
  score: number | null;
  isCallableRecommendation?: boolean;
}

export interface WellknownResolveRecommendation {
  agentName: string;
  id: string;
  endpointUrl: string | null;
  confidence: "observed" | "unverified";
  basis: string;
}

export interface DiscoverToolsRequestPayload {
  category?: WellknownCapabilityCategoryId;
  query?: string;
  limit?: number;
  includeResolve?: boolean;
}

export interface DiscoverToolsResponse {
  queryUsed: string;
  category: WellknownCapabilityCategoryId | null;
  totalMatching: number;
  returnedCount: number;
  cached: boolean;
  fetchedAt: string;
  operationsUsed: string[];
  results: DiscoveredToolResource[];
  recommendation: WellknownResolveRecommendation | null;
  note: string;
}
