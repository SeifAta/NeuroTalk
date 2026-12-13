import type {
  DiscoverToolsRequestPayload,
  DiscoverToolsResponse,
  DiscoveredToolResource,
  WellknownCapabilityCategoryId,
  WellknownCapabilityItem,
  WellknownObservedStatus,
  WellknownProtocol,
  WellknownResolveRecommendation,
  WellknownResourceKind,
} from "../src/types/wellknown.ts";

export const WELLKNOWN_API_BASE_URL = "https://wellknown.network/api/v1";
export const WELLKNOWN_WEB_BASE_URL = "https://wellknown.network";
export const WELLKNOWN_REQUEST_TIMEOUT_MS = 6000;
export const SEARCH_CACHE_TTL_MS = 5 * 60 * 1000;
export const AGENT_CACHE_TTL_MS = 10 * 60 * 1000;
export const MAX_CACHE_ENTRIES = 100;
export const DEFAULT_DISCOVERY_LIMIT = 5;
export const MAX_DISCOVERY_LIMIT = 5;
export const MAX_QUERY_LENGTH = 120;

export type WellknownServiceErrorCode =
  | "INVALID_DISCOVERY_REQUEST"
  | "WELLKNOWN_RATE_LIMITED"
  | "WELLKNOWN_TIMEOUT"
  | "WELLKNOWN_MALFORMED_RESPONSE"
  | "WELLKNOWN_UPSTREAM_ERROR"
  | "WELLKNOWN_NETWORK_ERROR";

export class WellknownServiceError extends Error {
  code: WellknownServiceErrorCode;
  status: number;

  constructor(
    code: WellknownServiceErrorCode,
    status: number,
    message: string,
  ) {
    super(message);
    this.name = "WellknownServiceError";
    this.code = code;
    this.status = status;
  }
}

export interface CategorySearchPreset {
  id: WellknownCapabilityCategoryId;
  label: string;
  query: string;
  categoryParam?: string;
  capabilityParam?: string;
  resolveNeed: string;
}

export const WELLKNOWN_CATEGORY_PRESETS: Record<
  WellknownCapabilityCategoryId,
  CategorySearchPreset
> = {
  all_speech: {
    id: "all_speech",
    label: "All Speech & Language",
    query: "speech recognition speech synthesis transcription",
    categoryParam: "media",
    resolveNeed: "speech recognition transcription and text-to-speech",
  },
  speech_recognition: {
    id: "speech_recognition",
    label: "Speech Recognition (STT / ASR)",
    query: "speech recognition speech-to-text",
    capabilityParam: "media.speech-recognition",
    resolveNeed: "speech recognition speech-to-text transcription",
  },
  audio_transcription: {
    id: "audio_transcription",
    label: "Audio Processing & Transcription",
    query: "audio processing transcription",
    categoryParam: "media",
    resolveNeed: "audio processing and speech transcription",
  },
  phoneme_analysis: {
    id: "phoneme_analysis",
    label: "Phoneme & Pronunciation Analysis",
    query: "phoneme phonetic pronunciation",
    categoryParam: "media",
    resolveNeed: "phoneme phonetic and pronunciation analysis",
  },
  speech_synthesis: {
    id: "speech_synthesis",
    label: "Speech Synthesis (TTS)",
    query: "speech synthesis text-to-speech",
    capabilityParam: "media.speech-synthesis",
    resolveNeed: "text to speech synthesis",
  },
  semantic_language: {
    id: "semantic_language",
    label: "Semantic & Language Processing",
    query: "language processing text summarization",
    categoryParam: "content",
    resolveNeed: "natural language processing and semantic text summarization",
  },
};

const ALLOWED_CATEGORIES = new Set<string>(
  Object.keys(WELLKNOWN_CATEGORY_PRESETS),
);
const SAFE_RECORD_ID_PATTERN = /^[A-Za-z0-9][A-Za-z0-9_-]{0,79}$/;
const URL_IN_QUERY_PATTERN = /(https?:\/\/|ftp:\/\/|javascript:|data:|file:)/i;

/**
 * Strips control, bidirectional override, zero-width, and Unicode tag characters
 * from untrusted third-party registry text.
 */
export function sanitizeUntrustedText(
  raw: unknown,
  maxLength = 400,
): string | null {
  if (typeof raw !== "string") return null;
  // Remove ASCII control chars, bidi overrides, zero-width chars, and Unicode tag chars (U+E0000..U+E007F)
  let cleaned = "";
  for (const ch of raw) {
    const code = ch.codePointAt(0) ?? 0;
    if (
      (code >= 0x00 && code <= 0x1f) ||
      code === 0x7f ||
      (code >= 0x200b && code <= 0x200f) ||
      (code >= 0x202a && code <= 0x202e) ||
      (code >= 0x2066 && code <= 0x2069) ||
      code === 0xfeff ||
      (code >= 0xe0000 && code <= 0xe007f)
    ) {
      cleaned += " ";
    } else {
      cleaned += ch;
    }
  }
  const normalized = cleaned.replace(/\s+/g, " ").trim();
  if (!normalized) return null;
  return normalized.length > maxLength
    ? `${normalized.slice(0, maxLength - 1).trimEnd()}…`
    : normalized;
}

export function sanitizePublicHttpUrl(raw: unknown): string | null {
  if (typeof raw !== "string") return null;
  const trimmed = raw.trim();
  if (!trimmed || trimmed.length > 500) return null;
  try {
    const parsed = new URL(trimmed);
    if (parsed.protocol !== "https:" && parsed.protocol !== "http:") {
      return null;
    }
    return parsed.toString();
  } catch {
    return null;
  }
}

export function normalizeResourceKind(raw: unknown): WellknownResourceKind {
  if (
    raw === "agent" ||
    raw === "mcp_server" ||
    raw === "tool" ||
    raw === "api"
  ) {
    return raw;
  }
  return "unknown";
}

export function normalizeProtocols(raw: unknown): WellknownProtocol[] {
  if (!Array.isArray(raw)) return [];
  const valid: WellknownProtocol[] = [];
  for (const item of raw) {
    if (
      (item === "mcp" ||
        item === "a2a" ||
        item === "openapi" ||
        item === "http") &&
      !valid.includes(item)
    ) {
      valid.push(item);
    }
  }
  return valid;
}

export function normalizeObservedStatus(
  raw: unknown,
): WellknownObservedStatus {
  if (
    raw === "live" ||
    raw === "recently_observed" ||
    raw === "unavailable" ||
    raw === "unknown"
  ) {
    return raw;
  }
  return "unknown";
}

function normalizeCapabilityArray(raw: unknown): {
  declared: WellknownCapabilityItem[];
  derived: WellknownCapabilityItem[];
} {
  const declared: WellknownCapabilityItem[] = [];
  const derived: WellknownCapabilityItem[] = [];

  if (!Array.isArray(raw)) {
    return { declared, derived };
  }

  for (const item of raw) {
    if (!item || typeof item !== "object" || Array.isArray(item)) continue;
    const obj = item as Record<string, unknown>;
    const slug = sanitizeUntrustedText(obj.slug, 80);
    const name = sanitizeUntrustedText(obj.name, 80) ?? slug;
    if (!slug || !name) continue;

    const provenance =
      obj.provenance === "declared" ||
      obj.provenance === "claimed" ||
      obj.provenance === "derived"
        ? obj.provenance
        : "derived";

    const cap: WellknownCapabilityItem = {
      slug,
      name,
      ...(typeof obj.confidence === "number" && Number.isFinite(obj.confidence)
        ? { confidence: Math.max(0, Math.min(1, obj.confidence)) }
        : {}),
      provenance,
    };

    if (provenance === "declared" || provenance === "claimed") {
      if (!declared.some((c) => c.slug === cap.slug)) {
        declared.push(cap);
      }
    } else if (!derived.some((c) => c.slug === cap.slug)) {
      derived.push(cap);
    }
  }

  return { declared, derived };
}

export interface ValidatedDiscoveryInput {
  category: WellknownCapabilityCategoryId | null;
  query: string;
  categoryParam?: string;
  capabilityParam?: string;
  resolveNeed: string;
  limit: number;
  includeResolve: boolean;
}

export function validateDiscoverToolsPayload(
  rawBody: unknown,
):
  | { ok: true; value: ValidatedDiscoveryInput }
  | { ok: false; status: number; code: string; error: string } {
  if (!rawBody || typeof rawBody !== "object" || Array.isArray(rawBody)) {
    return {
      ok: false,
      status: 400,
      code: "INVALID_DISCOVERY_REQUEST",
      error: "Request body must be a JSON object.",
    };
  }

  const body = rawBody as Record<string, unknown>;

  let category: WellknownCapabilityCategoryId | null = null;
  if (body.category !== undefined && body.category !== null) {
    if (
      typeof body.category !== "string" ||
      !ALLOWED_CATEGORIES.has(body.category)
    ) {
      return {
        ok: false,
        status: 400,
        code: "INVALID_DISCOVERY_REQUEST",
        error: "Invalid capability category specified.",
      };
    }
    category = body.category as WellknownCapabilityCategoryId;
  }

  let customQuery: string | null = null;
  if (body.query !== undefined && body.query !== null) {
    if (typeof body.query !== "string") {
      return {
        ok: false,
        status: 400,
        code: "INVALID_DISCOVERY_REQUEST",
        error: "query must be a string when provided.",
      };
    }
    const sanitized = sanitizeUntrustedText(body.query, MAX_QUERY_LENGTH + 1);
    if (sanitized !== null) {
      if (sanitized.length > MAX_QUERY_LENGTH) {
        return {
          ok: false,
          status: 400,
          code: "INVALID_DISCOVERY_REQUEST",
          error: `Search query must be at most ${MAX_QUERY_LENGTH} characters.`,
        };
      }
      if (URL_IN_QUERY_PATTERN.test(sanitized)) {
        return {
          ok: false,
          status: 400,
          code: "INVALID_DISCOVERY_REQUEST",
          error:
            "Arbitrary URLs are not permitted in discovery search queries.",
        };
      }
      customQuery = sanitized;
    }
  }

  if (!category && !customQuery) {
    category = "all_speech";
  }

  let limit = DEFAULT_DISCOVERY_LIMIT;
  if (body.limit !== undefined && body.limit !== null) {
    if (
      typeof body.limit !== "number" ||
      !Number.isInteger(body.limit) ||
      body.limit < 1 ||
      body.limit > MAX_DISCOVERY_LIMIT
    ) {
      return {
        ok: false,
        status: 400,
        code: "INVALID_DISCOVERY_REQUEST",
        error: `limit must be an integer between 1 and ${MAX_DISCOVERY_LIMIT}.`,
      };
    }
    limit = body.limit;
  }

  if (
    body.includeResolve !== undefined &&
    typeof body.includeResolve !== "boolean"
  ) {
    return {
      ok: false,
      status: 400,
      code: "INVALID_DISCOVERY_REQUEST",
      error: "includeResolve must be a boolean when provided.",
    };
  }

  const preset = category ? WELLKNOWN_CATEGORY_PRESETS[category] : null;
  const query = customQuery ?? preset!.query;

  return {
    ok: true,
    value: {
      category,
      query,
      // Only apply preset capability/category filters when using the preset query directly
      ...(preset && !customQuery
        ? {
            categoryParam: preset.categoryParam,
            capabilityParam: preset.capabilityParam,
          }
        : {}),
      resolveNeed: customQuery ?? preset!.resolveNeed,
      limit,
      includeResolve: body.includeResolve === true,
    },
  };
}

interface CacheEntry<T> {
  value: T;
  expiresAt: number;
}

class TtlCache<T> {
  private map = new Map<string, CacheEntry<T>>();
  private ttlMs: number;
  private maxEntries: number;

  constructor(ttlMs: number, maxEntries: number) {
    this.ttlMs = ttlMs;
    this.maxEntries = maxEntries;
  }

  get(key: string, now = Date.now()): T | undefined {
    const entry = this.map.get(key);
    if (!entry) return undefined;
    if (now >= entry.expiresAt) {
      this.map.delete(key);
      return undefined;
    }
    // Refresh LRU order
    this.map.delete(key);
    this.map.set(key, entry);
    return entry.value;
  }

  set(key: string, value: T, now = Date.now()): void {
    if (this.map.has(key)) {
      this.map.delete(key);
    } else if (this.map.size >= this.maxEntries) {
      const oldestKey = this.map.keys().next().value;
      if (oldestKey !== undefined) {
        this.map.delete(oldestKey);
      }
    }
    this.map.set(key, { value, expiresAt: now + this.ttlMs });
  }

  clear(): void {
    this.map.clear();
  }
}

export type WellknownFetchFn = typeof fetch;

export interface WellknownServiceOptions {
  fetchFn?: WellknownFetchFn;
  timeoutMs?: number;
  enrichTopN?: number;
  now?: () => number;
}

interface RawSearchResponse {
  total?: unknown;
  count?: unknown;
  results?: unknown;
}

interface RawAgentRecord {
  id?: unknown;
  handle?: unknown;
  url?: unknown;
  kind?: unknown;
  declared?: {
    name?: unknown;
    summary?: unknown;
    description?: unknown;
    publisher?: { name?: unknown } | null;
    protocols?: unknown;
    tags?: unknown;
    tools?: unknown;
    endpoints?: Array<{ url?: unknown; listed?: unknown }>;
  };
  derived?: {
    capabilities?: unknown;
  };
  observed?: {
    status?: unknown;
    statusReason?: unknown;
    lastProbedAt?: unknown;
    lastOkAt?: unknown;
  };
  verification?: {
    claimed?: unknown;
    claimedAt?: unknown;
  };
  provenance?: {
    sources?: Array<{ source?: unknown; fetchedAt?: unknown }>;
  };
}

interface RawStatusResponse {
  status?: unknown;
  statusReason?: unknown;
  lastOkAt?: unknown;
  lastProbedAt?: unknown;
}

interface RawResolveResponse {
  recommendation?: {
    agent?: unknown;
    id?: unknown;
    endpoint?: unknown;
    confidence?: unknown;
    basis?: unknown;
  } | null;
  candidates?: Array<{
    id?: unknown;
    callable?: unknown;
  }>;
}

async function fetchWellknownJson<T>(
  url: string,
  init: RequestInit,
  fetchFn: WellknownFetchFn,
  timeoutMs: number,
  externalSignal?: AbortSignal,
): Promise<T> {
  // Enforce hardcoded Wellknown host — never allow fetching arbitrary URLs
  const parsedUrl = new URL(url);
  if (parsedUrl.origin !== WELLKNOWN_WEB_BASE_URL) {
    throw new WellknownServiceError(
      "INVALID_DISCOVERY_REQUEST",
      400,
      "Disallowed target origin.",
    );
  }

  const controller = new AbortController();
  let timedOut = false;

  const onExternalAbort = () => {
    controller.abort(externalSignal?.reason);
  };
  if (externalSignal) {
    if (externalSignal.aborted) {
      controller.abort(externalSignal.reason);
    } else {
      externalSignal.addEventListener("abort", onExternalAbort, { once: true });
    }
  }

  const timer = setTimeout(() => {
    timedOut = true;
    controller.abort(new Error("Wellknown request timed out"));
  }, timeoutMs);

  let response: Response;
  try {
    response = await fetchFn(parsedUrl.toString(), {
      ...init,
      signal: controller.signal,
      headers: {
        Accept: "application/json",
        ...(init.headers ?? {}),
      },
    });
  } catch (error) {
    if (timedOut) {
      throw new WellknownServiceError(
        "WELLKNOWN_TIMEOUT",
        504,
        "The Wellknown discovery directory took too long to respond. Please try again.",
      );
    }
    throw new WellknownServiceError(
      "WELLKNOWN_NETWORK_ERROR",
      502,
      error instanceof Error && error.name === "AbortError"
        ? "Discovery request was cancelled."
        : "Unable to reach the Wellknown discovery service right now.",
    );
  } finally {
    clearTimeout(timer);
    if (externalSignal) {
      externalSignal.removeEventListener("abort", onExternalAbort);
    }
  }

  if (response.status === 429) {
    const retryAfter = response.headers.get("retry-after");
    throw new WellknownServiceError(
      "WELLKNOWN_RATE_LIMITED",
      429,
      retryAfter
        ? `Wellknown public discovery limit reached. Please retry after ${sanitizeUntrustedText(retryAfter, 20) ?? "a short pause"}.`
        : "Wellknown public discovery limit reached. Please wait a moment and try again.",
    );
  }

  if (!response.ok) {
    throw new WellknownServiceError(
      "WELLKNOWN_UPSTREAM_ERROR",
      response.status >= 500 ? 502 : response.status,
      `Wellknown returned an error response (HTTP ${response.status}).`,
    );
  }

  let parsedBody: unknown;
  try {
    parsedBody = await response.json();
  } catch {
    throw new WellknownServiceError(
      "WELLKNOWN_MALFORMED_RESPONSE",
      502,
      "Received malformed JSON from the Wellknown API.",
    );
  }

  if (!parsedBody || typeof parsedBody !== "object") {
    throw new WellknownServiceError(
      "WELLKNOWN_MALFORMED_RESPONSE",
      502,
      "Received an unexpected response structure from Wellknown.",
    );
  }

  return parsedBody as T;
}

export function normalizeSearchHit(rawHit: unknown): DiscoveredToolResource | null {
  if (!rawHit || typeof rawHit !== "object" || Array.isArray(rawHit)) {
    return null;
  }
  const hit = rawHit as Record<string, unknown>;
  const id = sanitizeUntrustedText(hit.id, 80);
  const name = sanitizeUntrustedText(hit.name, 140);
  if (!id || !name || !SAFE_RECORD_ID_PATTERN.test(id)) {
    return null;
  }

  const rawHandle = sanitizeUntrustedText(hit.handle, 120);
  const handle = rawHandle && SAFE_RECORD_ID_PATTERN.test(rawHandle) ? rawHandle : id;

  const rawEndpoint = sanitizeUntrustedText(hit.primaryEndpointUrl, 500);
  const endpointUrl = sanitizePublicHttpUrl(rawEndpoint);
  const endpointDisplay = endpointUrl ?? rawEndpoint;

  const { declared, derived } = normalizeCapabilityArray(hit.capabilities);

  const lastObservedOkAt = sanitizeUntrustedText(hit.lastObservedOkAt, 64);

  return {
    id,
    handle,
    name,
    description: sanitizeUntrustedText(hit.summary, 320),
    resourceType: normalizeResourceKind(hit.kind),
    protocols: normalizeProtocols(hit.protocols),
    endpointUrl,
    endpointDisplay,
    wellknownRecordUrl: `${WELLKNOWN_WEB_BASE_URL}/agents/${encodeURIComponent(handle)}`,
    publisherName: sanitizeUntrustedText(hit.publisherName, 100),
    declaredCapabilities: declared,
    derivedCapabilities: derived,
    declaredTools: [],
    observedStatus: normalizeObservedStatus(hit.status),
    observedStatusReason: sanitizeUntrustedText(hit.statusReason, 160),
    lastCheckedAt: lastObservedOkAt,
    lastObservedOkAt,
    publisherVerified: hit.claimVerified === true,
    publisherVerifiedAt: null,
    provenanceSources: [],
    score:
      typeof hit.score === "number" && Number.isFinite(hit.score)
        ? Math.round(hit.score * 1000) / 1000
        : null,
  };
}

function mergeAgentRecord(
  base: DiscoveredToolResource,
  record: RawAgentRecord,
): DiscoveredToolResource {
  const merged = { ...base };

  if (record.declared) {
    const desc =
      sanitizeUntrustedText(record.declared.summary, 320) ??
      sanitizeUntrustedText(record.declared.description, 320);
    if (desc) merged.description = desc;

    const pub = sanitizeUntrustedText(record.declared.publisher?.name, 100);
    if (pub) merged.publisherName = pub;

    if (Array.isArray(record.declared.tools)) {
      merged.declaredTools = record.declared.tools
        .map((t) => sanitizeUntrustedText(t, 64))
        .filter((t): t is string => Boolean(t))
        .slice(0, 6);
    }

    if (Array.isArray(record.declared.tags) && merged.declaredCapabilities.length === 0) {
      // Keep publisher-declared tags clearly marked as declared
      for (const tag of record.declared.tags.slice(0, 4)) {
        const cleanTag = sanitizeUntrustedText(tag, 50);
        if (
          cleanTag &&
          !merged.declaredCapabilities.some(
            (c) => c.slug.toLowerCase() === cleanTag.toLowerCase(),
          )
        ) {
          merged.declaredCapabilities.push({
            slug: cleanTag,
            name: cleanTag,
            provenance: "declared",
          });
        }
      }
    }
  }

  if (record.derived?.capabilities) {
    const { declared, derived } = normalizeCapabilityArray(
      record.derived.capabilities,
    );
    for (const c of declared) {
      if (!merged.declaredCapabilities.some((x) => x.slug === c.slug)) {
        merged.declaredCapabilities.push(c);
      }
    }
    for (const c of derived) {
      if (!merged.derivedCapabilities.some((x) => x.slug === c.slug)) {
        merged.derivedCapabilities.push(c);
      }
    }
  }

  if (record.observed) {
    if (record.observed.status !== undefined) {
      merged.observedStatus = normalizeObservedStatus(record.observed.status);
    }
    const reason = sanitizeUntrustedText(record.observed.statusReason, 160);
    if (reason) merged.observedStatusReason = reason;
    const lastProbed = sanitizeUntrustedText(record.observed.lastProbedAt, 64);
    const lastOk = sanitizeUntrustedText(record.observed.lastOkAt, 64);
    if (lastOk) merged.lastObservedOkAt = lastOk;
    if (lastProbed || lastOk) {
      merged.lastCheckedAt = lastProbed ?? lastOk;
    }
  }

  if (record.verification) {
    if (typeof record.verification.claimed === "boolean") {
      merged.publisherVerified = record.verification.claimed;
    }
    merged.publisherVerifiedAt = sanitizeUntrustedText(
      record.verification.claimedAt,
      64,
    );
  }

  if (Array.isArray(record.provenance?.sources)) {
    merged.provenanceSources = record.provenance.sources
      .map((s) => {
        const src = sanitizeUntrustedText(s?.source, 64);
        if (!src) return null;
        return {
          source: src,
          fetchedAt: sanitizeUntrustedText(s?.fetchedAt, 64),
        };
      })
      .filter((s): s is { source: string; fetchedAt: string | null } =>
        Boolean(s),
      )
      .slice(0, 3);
  }

  return merged;
}

export class WellknownDiscoveryService {
  private searchCache: TtlCache<DiscoverToolsResponse>;
  private agentCache: TtlCache<RawAgentRecord>;
  private fetchFn: WellknownFetchFn;
  private timeoutMs: number;
  private enrichTopN: number;
  private now: () => number;

  constructor(options?: WellknownServiceOptions) {
    this.fetchFn = options?.fetchFn ?? fetch;
    this.timeoutMs = options?.timeoutMs ?? WELLKNOWN_REQUEST_TIMEOUT_MS;
    this.enrichTopN = options?.enrichTopN ?? 3;
    this.now = options?.now ?? Date.now;
    this.searchCache = new TtlCache<DiscoverToolsResponse>(
      SEARCH_CACHE_TTL_MS,
      MAX_CACHE_ENTRIES,
    );
    this.agentCache = new TtlCache<RawAgentRecord>(
      AGENT_CACHE_TTL_MS,
      MAX_CACHE_ENTRIES,
    );
  }

  clearCache(): void {
    this.searchCache.clear();
    this.agentCache.clear();
  }

  async discoverTools(
    input: ValidatedDiscoveryInput,
    signal?: AbortSignal,
  ): Promise<DiscoverToolsResponse> {
    const cacheKey = JSON.stringify({
      category: input.category,
      query: input.query.toLowerCase(),
      categoryParam: input.categoryParam ?? null,
      capabilityParam: input.capabilityParam ?? null,
      limit: input.limit,
      includeResolve: input.includeResolve,
    });

    const cached = this.searchCache.get(cacheKey, this.now());
    if (cached) {
      return {
        ...cached,
        cached: true,
      };
    }

    const searchParams = new URLSearchParams({
      q: input.query,
      limit: String(input.limit),
      sort: "relevance",
    });
    if (input.capabilityParam) {
      searchParams.set("capability", input.capabilityParam);
    } else if (input.categoryParam) {
      searchParams.set("category", input.categoryParam);
    }

    const operationsUsed = ["GET /api/v1/search"];
    const searchUrl = `${WELLKNOWN_API_BASE_URL}/search?${searchParams.toString()}`;
    const rawSearch = await fetchWellknownJson<RawSearchResponse>(
      searchUrl,
      { method: "GET" },
      this.fetchFn,
      this.timeoutMs,
      signal,
    );

    if (!Array.isArray(rawSearch.results)) {
      throw new WellknownServiceError(
        "WELLKNOWN_MALFORMED_RESPONSE",
        502,
        "Wellknown search response did not include a results array.",
      );
    }

    // Deduplicate by record ID and normalized endpoint URL
    const seenIds = new Set<string>();
    const seenEndpoints = new Set<string>();
    const normalizedResults: DiscoveredToolResource[] = [];

    for (const rawHit of rawSearch.results) {
      const normalized = normalizeSearchHit(rawHit);
      if (!normalized) continue;
      if (seenIds.has(normalized.id)) continue;
      if (normalized.endpointUrl && seenEndpoints.has(normalized.endpointUrl)) {
        continue;
      }
      seenIds.add(normalized.id);
      if (normalized.endpointUrl) {
        seenEndpoints.add(normalized.endpointUrl);
      }
      normalizedResults.push(normalized);
      if (normalizedResults.length >= input.limit) break;
    }

    // Selectively enrich top N results with GET /api/v1/agents/{id} (and status if timestamp missing)
    const enrichCount = Math.min(this.enrichTopN, normalizedResults.length);
    if (enrichCount > 0) {
      let usedAgentEndpoint = false;
      let usedStatusEndpoint = false;

      await Promise.all(
        normalizedResults.slice(0, enrichCount).map(async (item, index) => {
          if (!SAFE_RECORD_ID_PATTERN.test(item.id)) return;
          try {
            let record = this.agentCache.get(item.id, this.now());
            if (!record) {
              usedAgentEndpoint = true;
              const agentUrl = `${WELLKNOWN_API_BASE_URL}/agents/${encodeURIComponent(item.id)}`;
              record = await fetchWellknownJson<RawAgentRecord>(
                agentUrl,
                { method: "GET" },
                this.fetchFn,
                this.timeoutMs,
                signal,
              );
              this.agentCache.set(item.id, record, this.now());
            }

            let merged = mergeAgentRecord(item, record);

            if (!merged.lastCheckedAt && merged.observedStatus !== "unknown") {
              usedStatusEndpoint = true;
              const statusUrl = `${WELLKNOWN_API_BASE_URL}/agents/${encodeURIComponent(item.id)}/status?limit=1`;
              const statusResp = await fetchWellknownJson<RawStatusResponse>(
                statusUrl,
                { method: "GET" },
                this.fetchFn,
                this.timeoutMs,
                signal,
              );
              const lastProbed = sanitizeUntrustedText(
                statusResp.lastProbedAt,
                64,
              );
              const lastOk = sanitizeUntrustedText(statusResp.lastOkAt, 64);
              const reason = sanitizeUntrustedText(statusResp.statusReason, 160);
              if (statusResp.status !== undefined) {
                merged.observedStatus = normalizeObservedStatus(
                  statusResp.status,
                );
              }
              if (reason) merged.observedStatusReason = reason;
              if (lastOk) merged.lastObservedOkAt = lastOk;
              if (lastProbed || lastOk) {
                merged.lastCheckedAt = lastProbed ?? lastOk;
              }
            }

            normalizedResults[index] = merged;
          } catch {
            // Best-effort enrichment: keep normalized search hit if detail fetch fails
          }
        }),
      );

      if (usedAgentEndpoint) {
        operationsUsed.push("GET /api/v1/agents/{id}");
      }
      if (usedStatusEndpoint) {
        operationsUsed.push("GET /api/v1/agents/{id}/status");
      }
    }

    // Optional enhancement: POST /api/v1/resolve for ranked recommendation
    let recommendation: WellknownResolveRecommendation | null = null;
    if (input.includeResolve && normalizedResults.length > 0) {
      try {
        const resolveUrl = `${WELLKNOWN_API_BASE_URL}/resolve`;
        const resolved = await fetchWellknownJson<RawResolveResponse>(
          resolveUrl,
          {
            method: "POST",
            headers: { "content-type": "application/json" },
            body: JSON.stringify({
              need: input.resolveNeed,
              remoteOnly: true,
              limit: input.limit,
            }),
          },
          this.fetchFn,
          this.timeoutMs,
          signal,
        );
        operationsUsed.push("POST /api/v1/resolve");

        if (resolved.recommendation) {
          const recId = sanitizeUntrustedText(resolved.recommendation.id, 80);
          const recAgent = sanitizeUntrustedText(
            resolved.recommendation.agent,
            140,
          );
          const recBasis = sanitizeUntrustedText(
            resolved.recommendation.basis,
            240,
          );
          if (recId && recAgent && recBasis) {
            recommendation = {
              id: recId,
              agentName: recAgent,
              endpointUrl: sanitizePublicHttpUrl(
                resolved.recommendation.endpoint,
              ),
              confidence:
                resolved.recommendation.confidence === "observed"
                  ? "observed"
                  : "unverified",
              basis: recBasis,
            };
          }
        }

        if (Array.isArray(resolved.candidates)) {
          const callableIds = new Set(
            resolved.candidates
              .filter((c) => c && c.callable === true && typeof c.id === "string")
              .map((c) => c.id as string),
          );
          for (const item of normalizedResults) {
            if (callableIds.has(item.id)) {
              item.isCallableRecommendation = true;
            }
          }
        }
      } catch {
        // Optional resolve enhancement degrades gracefully
      }
    }

    const totalMatching =
      typeof rawSearch.total === "number" && Number.isFinite(rawSearch.total)
        ? Math.max(normalizedResults.length, Math.round(rawSearch.total))
        : normalizedResults.length;

    const payload: DiscoverToolsResponse = {
      queryUsed: input.query,
      category: input.category,
      totalMatching,
      returnedCount: normalizedResults.length,
      cached: false,
      fetchedAt: new Date(this.now()).toISOString(),
      operationsUsed,
      results: normalizedResults,
      recommendation,
      note: "Observed 'live' status indicates Wellknown reachability checks only, not task-level speech accuracy. Publisher verification indicates ownership claim status, not technical reliability.",
    };

    this.searchCache.set(cacheKey, payload, this.now());
    return payload;
  }
}

const sharedDiscoveryService = new WellknownDiscoveryService();

export function getSharedWellknownDiscoveryService(): WellknownDiscoveryService {
  return sharedDiscoveryService;
}
