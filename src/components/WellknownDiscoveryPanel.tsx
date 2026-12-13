import { useState } from "react";
import {
  AlertCircle,
  Compass,
  ExternalLink,
  Loader2,
  RefreshCw,
  Search,
  ShieldAlert,
  ShieldCheck,
} from "lucide-react";
import type {
  DiscoveredToolResource,
  DiscoverToolsRequestPayload,
  DiscoverToolsResponse,
  WellknownCapabilityCategoryId,
  WellknownObservedStatus,
  WellknownProtocol,
  WellknownResourceKind,
} from "../types/wellknown";

const CATEGORY_OPTIONS: Array<{
  id: WellknownCapabilityCategoryId;
  label: string;
}> = [
  { id: "all_speech", label: "All Speech & Language" },
  { id: "speech_recognition", label: "Speech Recognition (STT / ASR)" },
  { id: "audio_transcription", label: "Audio Processing & Transcription" },
  { id: "phoneme_analysis", label: "Phoneme & Pronunciation Analysis" },
  { id: "speech_synthesis", label: "Speech Synthesis (TTS)" },
  { id: "semantic_language", label: "Semantic & Language Processing" },
];

function formatResourceTypeLabel(kind: WellknownResourceKind): string {
  switch (kind) {
    case "agent":
      return "AI agent";
    case "mcp_server":
      return "MCP server";
    case "tool":
      return "Tool";
    case "api":
      return "API";
    default:
      return "Unknown";
  }
}

function formatProtocolLabel(protocol: WellknownProtocol): string {
  switch (protocol) {
    case "mcp":
      return "MCP";
    case "a2a":
      return "A2A";
    case "openapi":
      return "OpenAPI";
    case "http":
      return "HTTP";
  }
}

function formatObservedStatusMeta(status: WellknownObservedStatus): {
  label: string;
  badgeClass: string;
} {
  switch (status) {
    case "live":
      return {
        label: "Live (reachability verified)",
        badgeClass:
          "bg-emerald-50 text-emerald-900 border-emerald-200 dark:bg-emerald-950/50 dark:text-emerald-200 dark:border-emerald-800/70",
      };
    case "recently_observed":
      return {
        label: "Recently observed",
        badgeClass:
          "bg-amber-50 text-amber-900 border-amber-200 dark:bg-amber-950/50 dark:text-amber-200 dark:border-amber-800/70",
      };
    case "unavailable":
      return {
        label: "Unavailable",
        badgeClass:
          "bg-red-50 text-red-900 border-red-200 dark:bg-red-950/50 dark:text-red-200 dark:border-red-800/70",
      };
    default:
      return {
        label: "Unknown",
        badgeClass:
          "bg-slate-100 text-slate-700 border-slate-300 dark:bg-[#11213D] dark:text-slate-300 dark:border-[#243B63]",
      };
  }
}

function formatTimestamp(iso: string | null): string {
  if (!iso) return "Not yet recorded";
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) return iso;
  return date.toLocaleString(undefined, {
    dateStyle: "medium",
    timeStyle: "short",
  });
}

function safeExternalUrl(raw: string | null): string | null {
  if (!raw) return null;
  try {
    const parsed = new URL(raw);
    if (parsed.protocol === "https:" || parsed.protocol === "http:") {
      return parsed.toString();
    }
    return null;
  } catch {
    return null;
  }
}

export interface WellknownDiscoveryPanelProps {
  initialResponse?: DiscoverToolsResponse | null;
  initialError?: string | null;
  discoverFetcher?: (
    payload: DiscoverToolsRequestPayload,
  ) => Promise<DiscoverToolsResponse>;
}

async function defaultDiscoverFetcher(
  payload: DiscoverToolsRequestPayload,
): Promise<DiscoverToolsResponse> {
  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), 12000);
  try {
    const response = await fetch("/api/discover-tools", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
      signal: controller.signal,
    });
    const body = (await response.json().catch(() => null)) as
      | (DiscoverToolsResponse & { error?: string })
      | null;
    if (!response.ok || !body) {
      throw new Error(
        body?.error || `Discovery request failed (HTTP ${response.status}).`,
      );
    }
    return body;
  } catch (err) {
    if (err instanceof Error && err.name === "AbortError") {
      throw new Error("Wellknown discovery timed out. Please try again.");
    }
    throw err instanceof Error
      ? err
      : new Error("Unable to discover tools right now.");
  } finally {
    clearTimeout(timeout);
  }
}

function ToolResultCard({ item }: { item: DiscoveredToolResource }) {
  const statusMeta = formatObservedStatusMeta(item.observedStatus);
  const safeEndpoint = safeExternalUrl(item.endpointUrl);
  const safeRecordUrl = safeExternalUrl(item.wellknownRecordUrl);

  return (
    <article className="bg-[#F8FAFE] dark:bg-[#091223] border border-[#DCE4EF] dark:border-[#1E3254] rounded-xl p-4 sm:p-5 flex flex-col justify-between gap-4 transition-colors">
      <div className="space-y-3">
        <div className="flex flex-wrap items-start justify-between gap-2">
          <div className="min-w-0">
            <h3 className="text-base font-semibold text-[#0B1B36] dark:text-slate-100 break-words">
              {item.name}
            </h3>
            {item.publisherName && (
              <p className="text-xs text-slate-600 dark:text-slate-400 mt-0.5">
                Publisher: {item.publisherName}
              </p>
            )}
          </div>

          <div className="flex flex-wrap items-center gap-1.5 shrink-0">
            <span className="inline-flex items-center px-2.5 py-1 rounded-md text-xs font-semibold bg-white dark:bg-[#11213D] text-[#0B1B36] dark:text-slate-200 border border-[#CBD5E1] dark:border-[#243B63]">
              Type: {formatResourceTypeLabel(item.resourceType)}
            </span>
            <span className="inline-flex items-center px-2.5 py-1 rounded-md text-xs font-semibold bg-[#F0F6FF] dark:bg-[#112446] text-[#1D4ED8] dark:text-cyan-300 border border-[#C7DAFA] dark:border-[#2C5292]">
              Protocol:{" "}
              {item.protocols.length > 0
                ? item.protocols.map(formatProtocolLabel).join(", ")
                : "Unspecified"}
            </span>
          </div>
        </div>

        {item.description && (
          <p className="text-sm text-slate-700 dark:text-slate-300 leading-relaxed break-words">
            {item.description}
          </p>
        )}

        <div className="grid grid-cols-1 sm:grid-cols-2 gap-3 pt-1">
          <div className="rounded-lg bg-white dark:bg-[#0C172B] border border-[#E2EAF4] dark:border-[#1B2F52] p-3 space-y-1.5">
            <p className="text-xs font-semibold uppercase tracking-wide text-slate-500 dark:text-slate-400">
              Wellknown observed availability
            </p>
            <div className="flex flex-wrap items-center gap-2">
              <span
                className={`inline-flex items-center px-2 py-0.5 rounded-md text-xs font-semibold border ${statusMeta.badgeClass}`}
              >
                {statusMeta.label}
              </span>
            </div>
            <p className="text-xs text-slate-600 dark:text-slate-400">
              Last check: {formatTimestamp(item.lastCheckedAt)}
            </p>
            {item.observedStatusReason && (
              <p className="text-xs text-slate-600 dark:text-slate-400">
                Wellknown observed: {item.observedStatusReason}
              </p>
            )}
          </div>

          <div className="rounded-lg bg-white dark:bg-[#0C172B] border border-[#E2EAF4] dark:border-[#1B2F52] p-3 space-y-1.5">
            <p className="text-xs font-semibold uppercase tracking-wide text-slate-500 dark:text-slate-400">
              Publisher verification
            </p>
            <div className="flex items-center gap-1.5">
              {item.publisherVerified ? (
                <span className="inline-flex items-center gap-1.5 px-2 py-0.5 rounded-md text-xs font-semibold bg-blue-50 text-blue-900 border border-blue-200 dark:bg-blue-950/50 dark:text-cyan-200 dark:border-blue-800/70">
                  <ShieldCheck className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
                  Publisher verified
                </span>
              ) : (
                <span className="inline-flex items-center gap-1.5 px-2 py-0.5 rounded-md text-xs font-semibold bg-slate-100 text-slate-700 border border-slate-300 dark:bg-[#11213D] dark:text-slate-300 dark:border-[#243B63]">
                  <ShieldAlert className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
                  Publisher unverified
                </span>
              )}
            </div>
            <p className="text-xs text-slate-600 dark:text-slate-400">
              {item.publisherVerified
                ? "Ownership claim verified (does not certify clinical or technical accuracy)."
                : "No verified ownership claim (separate from endpoint availability)."}
            </p>
          </div>
        </div>

        <div className="space-y-2 pt-1">
          <div className="text-xs">
            <span className="font-semibold text-[#0B1B36] dark:text-slate-200">
              Publisher declared:{" "}
            </span>
            {item.declaredCapabilities.length > 0 ? (
              <span className="text-slate-700 dark:text-slate-300">
                {item.declaredCapabilities.map((c) => c.name).join(", ")}
              </span>
            ) : (
              <span className="text-slate-500 dark:text-slate-400">
                No capability slugs declared by publisher
              </span>
            )}
          </div>

          <div className="text-xs">
            <span className="font-semibold text-[#0B1B36] dark:text-slate-200">
              Wellknown derived:{" "}
            </span>
            {item.derivedCapabilities.length > 0 ? (
              <span className="text-slate-700 dark:text-slate-300">
                {item.derivedCapabilities
                  .map((c) =>
                    typeof c.confidence === "number"
                      ? `${c.name} (${Math.round(c.confidence * 100)}%)`
                      : c.name,
                  )
                  .join(", ")}
              </span>
            ) : (
              <span className="text-slate-500 dark:text-slate-400">
                None mapped
              </span>
            )}
          </div>

          {item.declaredTools.length > 0 && (
            <div className="text-xs">
              <span className="font-semibold text-[#0B1B36] dark:text-slate-200">
                Publisher declared tools:{" "}
              </span>
              <span className="font-mono text-slate-700 dark:text-slate-300">
                {item.declaredTools.join(", ")}
              </span>
            </div>
          )}
        </div>
      </div>

      <div className="pt-3 border-t border-[#E2EAF4] dark:border-[#1B2F52] flex flex-wrap items-center justify-between gap-3 text-xs">
        <div className="min-w-0 truncate">
          <span className="font-semibold text-slate-600 dark:text-slate-400">
            Endpoint:{" "}
          </span>
          {safeEndpoint ? (
            <a
              href={safeEndpoint}
              target="_blank"
              rel="noopener noreferrer"
              className="inline-flex items-center gap-1 font-medium text-[#1D4ED8] dark:text-cyan-300 hover:underline break-all"
            >
              <span>{safeEndpoint}</span>
              <ExternalLink className="w-3 h-3 shrink-0" aria-hidden="true" />
            </a>
          ) : item.endpointDisplay ? (
            <span className="font-mono text-slate-700 dark:text-slate-300">
              {item.endpointDisplay}
            </span>
          ) : (
            <span className="text-slate-500 dark:text-slate-400">
              Not listed
            </span>
          )}
        </div>

        {safeRecordUrl && (
          <a
            href={safeRecordUrl}
            target="_blank"
            rel="noopener noreferrer"
            className="inline-flex items-center gap-1 font-semibold text-slate-700 dark:text-slate-300 hover:text-[#1D4ED8] dark:hover:text-cyan-300 shrink-0"
          >
            <span>Wellknown record</span>
            <ExternalLink className="w-3 h-3 shrink-0" aria-hidden="true" />
          </a>
        )}
      </div>
    </article>
  );
}

export function WellknownDiscoveryPanel({
  initialResponse = null,
  initialError = null,
  discoverFetcher = defaultDiscoverFetcher,
}: WellknownDiscoveryPanelProps) {
  const [selectedCategory, setSelectedCategory] =
    useState<WellknownCapabilityCategoryId>("all_speech");
  const [customQuery, setCustomQuery] = useState("");
  const [isLoading, setIsLoading] = useState(false);
  const [response, setResponse] = useState<DiscoverToolsResponse | null>(
    initialResponse,
  );
  const [error, setError] = useState<string | null>(initialError);

  async function runDiscovery(overrides?: {
    category?: WellknownCapabilityCategoryId;
    query?: string;
  }) {
    const category = overrides?.category ?? selectedCategory;
    const trimmedQuery = (overrides?.query ?? customQuery).trim();

    setIsLoading(true);
    setError(null);

    try {
      const result = await discoverFetcher({
        category,
        ...(trimmedQuery ? { query: trimmedQuery } : {}),
        limit: 5,
        includeResolve: true,
      });
      setResponse(result);
    } catch (err) {
      setError(
        err instanceof Error
          ? err.message
          : "Unable to complete tool discovery.",
      );
    } finally {
      setIsLoading(false);
    }
  }

  return (
    <section
      aria-labelledby="wellknown-discovery-heading"
      className="bg-white dark:bg-[#0C172B] border border-[#DCE4EF] dark:border-[#1E3254] rounded-2xl p-5 sm:p-6 space-y-5 transition-colors duration-200"
    >
      <div className="flex flex-col md:flex-row md:items-start md:justify-between gap-4">
        <div className="flex items-start gap-3">
          <span
            className="inline-flex items-center justify-center w-10 h-10 rounded-xl bg-[#F0F6FF] dark:bg-[#112446] border border-[#C7DAFA] dark:border-[#2C5292] text-[#1D4ED8] dark:text-cyan-300 shrink-0"
            aria-hidden="true"
          >
            <Compass className="w-5 h-5" />
          </span>
          <div>
            <h2
              id="wellknown-discovery-heading"
              className="text-lg font-semibold text-[#0B1B36] dark:text-slate-100 tracking-tight"
            >
              Discover AI Tools — Powered by Wellknown
            </h2>
            <p className="text-sm text-slate-600 dark:text-slate-300 mt-1 max-w-3xl leading-relaxed">
              Read-only directory lookup via Wellknown to inspect external AI
              agents, MCP servers, and speech or language APIs alongside their
              provenance and observed reachability. Discovered tools are not
              executed inside NeuroTalk&apos;s speech pipeline.
            </p>
          </div>
        </div>
      </div>

      <form
        onSubmit={(e) => {
          e.preventDefault();
          void runDiscovery();
        }}
        className="grid grid-cols-1 md:grid-cols-12 gap-3 items-end"
      >
        <label className="md:col-span-4 block space-y-1.5">
          <span className="block text-xs font-semibold uppercase tracking-wide text-slate-600 dark:text-slate-400">
            Capability area
          </span>
          <select
            aria-label="Speech and language capability category"
            value={selectedCategory}
            onChange={(e) =>
              setSelectedCategory(
                e.target.value as WellknownCapabilityCategoryId,
              )
            }
            className="w-full min-h-12 px-3.5 py-2.5 rounded-xl border border-slate-300 dark:border-[#243B63] bg-white dark:bg-[#11213D] text-sm font-medium text-[#0B1B36] dark:text-slate-100 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#1D4ED8] cursor-pointer"
          >
            {CATEGORY_OPTIONS.map((opt) => (
              <option key={opt.id} value={opt.id}>
                {opt.label}
              </option>
            ))}
          </select>
        </label>

        <label className="md:col-span-5 block space-y-1.5">
          <span className="block text-xs font-semibold uppercase tracking-wide text-slate-600 dark:text-slate-400">
            Optional keyword filter
          </span>
          <div className="relative">
            <Search
              className="w-4 h-4 text-slate-400 absolute left-3.5 top-1/2 -translate-y-1/2 pointer-events-none"
              aria-hidden="true"
            />
            <input
              type="text"
              maxLength={120}
              value={customQuery}
              onChange={(e) => setCustomQuery(e.target.value)}
              placeholder="e.g., speech recognition, pronunciation, TTS"
              className="w-full min-h-12 pl-10 pr-3.5 py-2.5 rounded-xl border border-slate-300 dark:border-[#243B63] bg-white dark:bg-[#11213D] text-sm text-[#0B1B36] dark:text-slate-100 placeholder:text-slate-400 dark:placeholder:text-slate-500 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#1D4ED8]"
            />
          </div>
        </label>

        <div className="md:col-span-3">
          <button
            type="submit"
            disabled={isLoading}
            className="w-full inline-flex items-center justify-center gap-2 min-h-12 px-4 py-2.5 rounded-xl text-sm font-semibold bg-[#0B1B36] hover:bg-[#142B52] dark:bg-[#2563EB] dark:hover:bg-[#1D4ED8] text-white transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#1D4ED8] disabled:opacity-60 cursor-pointer"
          >
            {isLoading ? (
              <>
                <Loader2
                  className="w-4 h-4 animate-spin motion-reduce:animate-none shrink-0"
                  aria-hidden="true"
                />
                <span>Searching Wellknown…</span>
              </>
            ) : (
              <>
                <Compass className="w-4 h-4 shrink-0" aria-hidden="true" />
                <span>Discover Relevant Tools</span>
              </>
            )}
          </button>
        </div>
      </form>

      {isLoading && (
        <div
          role="status"
          aria-live="polite"
          className="rounded-xl bg-[#F8FAFE] dark:bg-[#091223] border border-[#E2EAF4] dark:border-[#1E3254] p-4 flex items-center gap-3 text-sm text-slate-700 dark:text-slate-300"
        >
          <Loader2
            className="w-4 h-4 text-[#1D4ED8] dark:text-cyan-300 animate-spin motion-reduce:animate-none shrink-0"
            aria-hidden="true"
          />
          <span>
            Querying Wellknown public registry for matching AI agents, MCP
            servers, and speech APIs…
          </span>
        </div>
      )}

      {!isLoading && error && (
        <div
          role="alert"
          className="rounded-xl bg-red-50 dark:bg-red-950/40 border border-red-200 dark:border-red-800/70 p-4 flex flex-col sm:flex-row sm:items-center sm:justify-between gap-3"
        >
          <div className="flex items-start gap-2.5 text-sm text-red-900 dark:text-red-200">
            <AlertCircle className="w-4 h-4 shrink-0 mt-0.5" aria-hidden="true" />
            <span>{error}</span>
          </div>
          <button
            type="button"
            onClick={() => void runDiscovery()}
            className="inline-flex items-center justify-center gap-1.5 min-h-12 px-4 py-2 rounded-xl text-sm font-semibold bg-white dark:bg-red-900/40 text-red-900 dark:text-red-100 border border-red-300 dark:border-red-700 hover:bg-red-100 dark:hover:bg-red-900/70 shrink-0 cursor-pointer"
          >
            <RefreshCw className="w-4 h-4 shrink-0" aria-hidden="true" />
            <span>Retry</span>
          </button>
        </div>
      )}

      {!isLoading && !error && response && response.results.length === 0 && (
        <div className="rounded-xl bg-[#F8FAFE] dark:bg-[#091223] border border-[#E2EAF4] dark:border-[#1E3254] p-5 text-sm text-slate-700 dark:text-slate-300 space-y-1">
          <p className="font-semibold text-[#0B1B36] dark:text-slate-100">
            No matching tools found in Wellknown
          </p>
          <p>
            Wellknown returned 0 verified or indexed records for &ldquo;
            {response.queryUsed}&rdquo;. Try another capability category or
            broader keyword.
          </p>
        </div>
      )}

      {!isLoading && !error && response && response.results.length > 0 && (
        <div className="space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-2 text-xs text-slate-600 dark:text-slate-400">
            <span>
              Showing {response.returnedCount} of{" "}
              {response.totalMatching.toLocaleString()} indexed records for
              &ldquo;{response.queryUsed}&rdquo;
              {response.cached ? " (cached)" : ""}
            </span>
            <span>
              Wellknown observed reachability does not imply task-level accuracy
              or suitability.
            </span>
          </div>

          {response.recommendation && (
            <div className="rounded-xl bg-[#F0F6FF] dark:bg-[#102140] border border-[#C7DAFA] dark:border-[#244276] px-4 py-3 text-xs text-[#0B1B36] dark:text-slate-200 flex flex-wrap items-center justify-between gap-2">
              <div>
                <span className="font-semibold">
                  Wellknown resolve recommendation:{" "}
                </span>
                <span>{response.recommendation.agentName}</span>
                <span className="text-slate-600 dark:text-slate-300">
                  {" "}
                  — {response.recommendation.basis} (confidence:{" "}
                  {response.recommendation.confidence})
                </span>
              </div>
            </div>
          )}

          <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
            {response.results.map((item) => (
              <ToolResultCard key={item.id} item={item} />
            ))}
          </div>
        </div>
      )}
    </section>
  );
}
