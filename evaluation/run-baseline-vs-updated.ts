import { createHash } from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import { pathToFileURL } from "node:url";
import {
  FALLBACK_GEMINI_MODEL as BASELINE_FALLBACK_MODEL,
  GEMINI_MODEL as BASELINE_PRIMARY_MODEL,
  generateContextSuggestions as generateBaselineSuggestions,
  SuggestionServiceError as BaselineServiceError,
  type GenerateSuggestionsOptions,
} from "./baselineSuggestionService.ts";
import {
  FALLBACK_GEMINI_MODEL as UPDATED_FALLBACK_MODEL,
  GEMINI_MODEL as UPDATED_PRIMARY_MODEL,
  generateContextSuggestions as generateUpdatedSuggestions,
  SuggestionServiceError as UpdatedServiceError,
} from "../server/suggestionService.ts";
import type {
  SuggestionApiResponse,
  SuggestionRequestPayload,
} from "../src/types/suggestions.ts";
import type { UtteranceAcousticMetadata } from "../src/types/transcription.ts";

const ROOT = process.cwd();
export const DEFAULT_PILOT_SUMMARY_PATH = path.join(
  ROOT,
  "evaluation",
  "results",
  "pilot-summary-2026-12-12T18-22-50-445Z.json",
);
export const DEFAULT_OUTPUT_DIR = path.join(
  ROOT,
  "evaluation",
  "results",
  "baseline-vs-updated",
);
export const DEFAULT_REPETITIONS = 3;
export const DEFAULT_DELAY_MS = 500;
export const DEFAULT_REQUEST_TIMEOUT_MS = 25000;

export type ComparisonCondition = "A" | "B";
export type ImplementationKind = "baseline" | "updated";
export type SelectionScope = "multiword" | "all";

export interface PilotSampleRecord {
  pilotIndex: number;
  sampleId: string;
  wavPath: string | null;
  speaker: string | null;
  isDysarthria: string | null;
  gender: string | null;
  durationMs: number | null;
  groundTruth: string;
  asrTranscript: string;
  acousticMetadata?: UtteranceAcousticMetadata;
  acousticMetadataStatus:
    | "full_word_confidence"
    | "duration_only_no_word_confidence"
    | "none";
  fixedTurnKey: string;
  fixedTimestamp: string;
}

export interface ComparisonTrialRecord {
  sampleId: string;
  speaker: string | null;
  isDysarthria: string | null;
  gender: string | null;
  durationMs: number | null;
  groundTruth: string;
  asrTranscript: string;
  acousticMetadataStatus: PilotSampleRecord["acousticMetadataStatus"];
  condition: ComparisonCondition;
  implementation: ImplementationKind;
  repetition: number;
  executionOrder: number;
  pairOrder: string;
  model: string;
  latencyMs: number;
  status: "ok" | "error";
  suggestions: SuggestionApiResponse["suggestions"] | null;
  uncertaintyLevel: string | null;
  uncertaintyReason: string | null;
  requiresClarification: boolean | null;
  clarificationPrompt: string | null;
  output: SuggestionApiResponse | null;
  error: {
    httpStatus: number | null;
    code: string;
    message: string;
  } | null;
  requestPayload: SuggestionRequestPayload;
  requestPayloadSha256: string;
  payloadParityVerified: boolean;
  completedAt: string;
}

export interface RunComparisonCliOptions {
  sampleId: string | null;
  scope: SelectionScope;
  repetitions: number;
  delayMs: number;
  timeoutMs: number;
  retryFailed: boolean;
  dryRun: boolean;
  inputPath: string;
  outputDir: string;
  seed: number | null;
  help: boolean;
}

export interface RunComparisonDependencies {
  apiKey?: string;
  runBaseline?: typeof generateBaselineSuggestions;
  runUpdated?: typeof generateUpdatedSuggestions;
  baselineInvokeAttempt?: GenerateSuggestionsOptions["invokeAttempt"];
  updatedInvokeAttempt?: GenerateSuggestionsOptions["invokeAttempt"];
  sleepFn?: (ms: number) => Promise<void>;
  quiet?: boolean;
}

function loadOptionalEnvFile(): boolean {
  const envPath = path.join(ROOT, ".env");
  if (!fs.existsSync(envPath)) return false;

  const content = fs.readFileSync(envPath, "utf8").replace(/^\uFEFF/, "");
  for (const line of content.split(/\r?\n/)) {
    const match = line.match(/^\s*([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*?)\s*$/);
    if (!match || process.env[match[1]]) continue;

    let value = match[2];
    if (
      (value.startsWith('"') && value.endsWith('"')) ||
      (value.startsWith("'") && value.endsWith("'"))
    ) {
      value = value.slice(1, -1);
    }

    process.env[match[1]] = value;
  }
  return true;
}

function parsePositiveInt(raw: string | undefined, flagName: string, minValue = 1): number {
  const num = Number(raw);
  if (!Number.isInteger(num) || num < minValue) {
    throw new Error(`${flagName} must be an integer >= ${minValue}. Received: ${raw}`);
  }
  return num;
}

export function getConfiguredModelSummary(): string {
  if (
    BASELINE_PRIMARY_MODEL !== UPDATED_PRIMARY_MODEL ||
    BASELINE_FALLBACK_MODEL !== UPDATED_FALLBACK_MODEL
  ) {
    throw new Error(
      `Model mismatch between baseline (${BASELINE_PRIMARY_MODEL}/${BASELINE_FALLBACK_MODEL}) and updated (${UPDATED_PRIMARY_MODEL}/${UPDATED_FALLBACK_MODEL}).`,
    );
  }
  return `${UPDATED_PRIMARY_MODEL} (primary) / ${UPDATED_FALLBACK_MODEL} (fallback, LOW thinking)`;
}

export function printUsage(): void {
  console.log(`Usage:
  npx tsx evaluation/run-baseline-vs-updated.ts [options]

Target selection:
  --scope multiword    Evaluate the 9 completed multiword TORGO pilot recordings (default)
  --scope all          Evaluate all 24 completed TORGO pilot recordings
  --sample-id <id>     Evaluate only one completed pilot sampleId (e.g. 0032)

Options:
  --repetitions <n>    Repetitions per recording per condition (default: ${DEFAULT_REPETITIONS})
  --delay-ms <n>       Delay in ms between sequential requests (default: ${DEFAULT_DELAY_MS})
  --timeout-ms <n>     Timeout per request in ms (default: ${DEFAULT_REQUEST_TIMEOUT_MS})
  --retry-failed       Retry previously failed trials on resume (default: skip failed)
  --dry-run            Print execution plan without calling Gemini or writing files
  --input <path>       Pilot summary JSON path
  --output-dir <path>  Output directory (default: evaluation/results/baseline-vs-updated)
  --seed <n>           Integer seed for deterministic condition ordering
  --help               Show this help message
`);
}

export function parseCliArgs(argv: string[]): RunComparisonCliOptions {
  const opts: RunComparisonCliOptions = {
    sampleId: null,
    scope: "multiword",
    repetitions: DEFAULT_REPETITIONS,
    delayMs: DEFAULT_DELAY_MS,
    timeoutMs: DEFAULT_REQUEST_TIMEOUT_MS,
    retryFailed: false,
    dryRun: false,
    inputPath: DEFAULT_PILOT_SUMMARY_PATH,
    outputDir: DEFAULT_OUTPUT_DIR,
    seed: null,
    help: false,
  };

  for (let i = 0; i < argv.length; i += 1) {
    const arg = argv[i];
    if (arg === "--help" || arg === "-h") {
      opts.help = true;
    } else if (arg === "--dry-run") {
      opts.dryRun = true;
    } else if (arg === "--retry-failed") {
      opts.retryFailed = true;
    } else if (arg === "--scope") {
      const val = argv[++i];
      if (val !== "multiword" && val !== "all") {
        throw new Error(`--scope must be 'multiword' or 'all'. Received: ${val}`);
      }
      opts.scope = val;
    } else if (arg.startsWith("--scope=")) {
      const val = arg.slice("--scope=".length);
      if (val !== "multiword" && val !== "all") {
        throw new Error(`--scope must be 'multiword' or 'all'. Received: ${val}`);
      }
      opts.scope = val;
    } else if (arg === "--sample-id") {
      const val = argv[++i];
      if (!val || val.startsWith("-")) throw new Error("--sample-id requires a value.");
      opts.sampleId = val.trim();
    } else if (arg.startsWith("--sample-id=")) {
      opts.sampleId = arg.slice("--sample-id=".length).trim();
      if (!opts.sampleId) throw new Error("--sample-id requires a non-empty value.");
    } else if (arg === "--repetitions") {
      opts.repetitions = parsePositiveInt(argv[++i], "--repetitions", 1);
    } else if (arg.startsWith("--repetitions=")) {
      opts.repetitions = parsePositiveInt(arg.slice("--repetitions=".length), "--repetitions", 1);
    } else if (arg === "--delay-ms") {
      opts.delayMs = parsePositiveInt(argv[++i], "--delay-ms", 0);
    } else if (arg.startsWith("--delay-ms=")) {
      opts.delayMs = parsePositiveInt(arg.slice("--delay-ms=".length), "--delay-ms", 0);
    } else if (arg === "--timeout-ms") {
      opts.timeoutMs = parsePositiveInt(argv[++i], "--timeout-ms", 1000);
    } else if (arg.startsWith("--timeout-ms=")) {
      opts.timeoutMs = parsePositiveInt(arg.slice("--timeout-ms=".length), "--timeout-ms", 1000);
    } else if (arg === "--input") {
      const val = argv[++i];
      if (!val) throw new Error("--input requires a path.");
      opts.inputPath = path.resolve(val);
    } else if (arg.startsWith("--input=")) {
      opts.inputPath = path.resolve(arg.slice("--input=".length));
    } else if (arg === "--output-dir") {
      const val = argv[++i];
      if (!val) throw new Error("--output-dir requires a path.");
      opts.outputDir = path.resolve(val);
    } else if (arg.startsWith("--output-dir=")) {
      opts.outputDir = path.resolve(arg.slice("--output-dir=".length));
    } else if (arg === "--seed") {
      opts.seed = parsePositiveInt(argv[++i], "--seed", 0);
    } else if (arg.startsWith("--seed=")) {
      opts.seed = parsePositiveInt(arg.slice("--seed=".length), "--seed", 0);
    } else {
      throw new Error(`Unknown CLI argument: ${arg}`);
    }
  }

  return opts;
}

function createRng(seed: number | null): () => number {
  if (seed === null) return () => Math.random();
  let state = (seed >>> 0) || 1;
  return () => {
    state = (1664525 * state + 1013904223) >>> 0;
    return state / 4294967296;
  };
}

function defaultSleep(ms: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

function countTranscriptWords(text: string): number {
  return text.trim().split(/\s+/).filter(Boolean).length;
}

function deriveFixedTurnKey(record: Record<string, unknown>, pilotIndex: number): string {
  const condA = record.conditionA as { output?: { suggestions?: Array<{ id?: string }> } } | undefined;
  const condB = record.conditionB as { output?: { suggestions?: Array<{ id?: string }> } } | undefined;
  const existingCandId =
    condA?.output?.suggestions?.[0]?.id ?? condB?.output?.suggestions?.[0]?.id;
  if (typeof existingCandId === "string" && existingCandId.includes(":cand:")) {
    return existingCandId.split(":cand:")[0];
  }
  return `torgo-${String(record.sampleId)}-${pilotIndex + 1}`;
}

export function loadBaselineVsUpdatedSamples(
  inputPath: string,
  options?: { scope?: SelectionScope; sampleId?: string | null },
): {
  totalRows: number;
  completedAll: PilotSampleRecord[];
  selectedSamples: PilotSampleRecord[];
  excludedFailed: Array<{ pilotIndex: number; sampleId: string | null; wavPath: string | null; error: string }>;
} {
  if (!fs.existsSync(inputPath)) {
    throw new Error(`Pilot summary file not found: ${inputPath}`);
  }

  const raw = JSON.parse(
    fs.readFileSync(inputPath, "utf8").replace(/^\uFEFF/, ""),
  ) as Array<Record<string, unknown>>;
  if (!Array.isArray(raw)) {
    throw new Error(`Expected array in pilot summary: ${inputPath}`);
  }

  const completedAll: PilotSampleRecord[] = [];
  const excludedFailed: Array<{
    pilotIndex: number;
    sampleId: string | null;
    wavPath: string | null;
    error: string;
  }> = [];

  for (let i = 0; i < raw.length; i += 1) {
    const item = raw[i];
    const hasError = Boolean(item?.error);
    const sampleId = typeof item?.sampleId === "string" ? item.sampleId.trim() : "";
    const asrTranscript =
      typeof item?.asrTranscript === "string" ? item.asrTranscript.trim() : "";
    const groundTruth =
      typeof item?.groundTruth === "string" ? item.groundTruth.trim() : "";

    if (hasError || !sampleId || !asrTranscript || !groundTruth) {
      excludedFailed.push({
        pilotIndex: i,
        sampleId: sampleId || null,
        wavPath: typeof item?.wavPath === "string" ? item.wavPath : null,
        error:
          typeof item?.error === "string"
            ? item.error
            : "Missing sampleId, groundTruth, or saved asrTranscript",
      });
      continue;
    }

    const rawDuration =
      typeof item.durationMs === "number" && Number.isFinite(item.durationMs)
        ? Math.round(item.durationMs)
        : typeof (item.phoneticEvidence as { sampleDurationMs?: unknown } | undefined)
              ?.sampleDurationMs === "number"
          ? Math.round(
              Number(
                (item.phoneticEvidence as { sampleDurationMs: number }).sampleDurationMs,
              ),
            )
          : null;

    const existingAcoustic = item.acousticMetadata as UtteranceAcousticMetadata | undefined;
    let acousticMetadata: UtteranceAcousticMetadata | undefined;
    let acousticMetadataStatus: PilotSampleRecord["acousticMetadataStatus"] = "none";

    if (existingAcoustic && typeof existingAcoustic.wordCount === "number") {
      acousticMetadata = structuredClone(existingAcoustic);
      acousticMetadataStatus =
        Array.isArray(existingAcoustic.words) && existingAcoustic.words.length > 0
          ? "full_word_confidence"
          : typeof existingAcoustic.durationMs === "number"
            ? "duration_only_no_word_confidence"
            : "none";
    } else if (rawDuration !== null && rawDuration > 0) {
      acousticMetadata = {
        durationMs: rawDuration,
        wordCount: countTranscriptWords(asrTranscript),
      };
      acousticMetadataStatus = "duration_only_no_word_confidence";
    }

    completedAll.push({
      pilotIndex: i,
      sampleId,
      wavPath: typeof item.wavPath === "string" ? item.wavPath : null,
      speaker: typeof item.speaker === "string" ? item.speaker : null,
      isDysarthria: typeof item.isDysarthria === "string" ? item.isDysarthria : null,
      gender: typeof item.gender === "string" ? item.gender : null,
      durationMs: rawDuration,
      groundTruth,
      asrTranscript,
      ...(acousticMetadata ? { acousticMetadata } : {}),
      acousticMetadataStatus,
      fixedTurnKey: deriveFixedTurnKey(item, i),
      fixedTimestamp:
        typeof item.completedAt === "string" && item.completedAt.trim()
          ? item.completedAt.trim()
          : "2026-12-12T18:00:00.000Z",
    });
  }

  const scope = options?.scope ?? "multiword";
  let selectedSamples: PilotSampleRecord[];
  if (options?.sampleId) {
    const match = completedAll.find((item) => item.sampleId === options.sampleId);
    if (!match) {
      const wasFailedPilot = excludedFailed.some(
        (item) =>
          typeof item.wavPath === "string" &&
          path.basename(item.wavPath, path.extname(item.wavPath)) === options.sampleId,
      );
      if (wasFailedPilot) {
        throw new Error(
          `Sample ${options.sampleId} failed in the pilot run and is excluded.`,
        );
      }
      throw new Error(
        `Sample ${options.sampleId} not found among the ${completedAll.length} completed pilot recordings.`,
      );
    }
    selectedSamples = [match];
  } else if (scope === "multiword") {
    selectedSamples = completedAll.filter(
      (item) => countTranscriptWords(item.groundTruth) > 1,
    );
  } else {
    selectedSamples = completedAll;
  }

  return {
    totalRows: raw.length,
    completedAll,
    selectedSamples,
    excludedFailed,
  };
}

export function buildComparisonPayloads(sample: PilotSampleRecord): {
  payloadA: SuggestionRequestPayload;
  payloadB: SuggestionRequestPayload;
  payloadSha256: string;
} {
  const basePayload: SuggestionRequestPayload = {
    mode: "reconstruct",
    history: [],
    latestFinalUtterance: {
      turnKey: sample.fixedTurnKey,
      role: "user",
      text: sample.asrTranscript,
      timestamp: sample.fixedTimestamp,
      isFinal: true,
      ...(sample.acousticMetadata
        ? { acousticMetadata: structuredClone(sample.acousticMetadata) }
        : {}),
    },
    previousContextSummary: null,
    forceSuggest: true,
  };

  const payloadA = structuredClone(basePayload);
  const payloadB = structuredClone(basePayload);

  // Enforce strict experimental parity: zero IPA and byte-for-byte identical JSON payloads.
  if ("phoneticEvidence" in payloadA || "phoneticEvidence" in payloadB) {
    throw new Error(
      `IPA phoneticEvidence must be absent in baseline-vs-updated evaluation (sample ${sample.sampleId}).`,
    );
  }
  const serializedA = JSON.stringify(payloadA);
  const serializedB = JSON.stringify(payloadB);
  if (serializedA !== serializedB) {
    throw new Error(
      `Input parity verification failed for sample ${sample.sampleId}.`,
    );
  }

  const payloadSha256 = createHash("sha256").update(serializedA).digest("hex");
  return { payloadA, payloadB, payloadSha256 };
}

function getTrialFilePath(
  outputDir: string,
  sampleId: string,
  repetition: number,
  condition: ComparisonCondition,
): string {
  return path.join(
    outputDir,
    "trials",
    `${sampleId}-rep${repetition}-${condition}.json`,
  );
}

function getSampleManifestPath(outputDir: string, sampleId: string): string {
  return path.join(outputDir, `${sampleId}-comparison.json`);
}

function writeJsonAtomic(filePath: string, data: unknown): void {
  fs.mkdirSync(path.dirname(filePath), { recursive: true });
  const tempPath = `${filePath}.${process.pid}.tmp`;
  fs.writeFileSync(tempPath, JSON.stringify(data, null, 2), "utf8");
  fs.renameSync(tempPath, filePath);
}

function loadExistingSampleTrials(
  outputDir: string,
  sampleId: string,
): Map<string, ComparisonTrialRecord> {
  const trialsMap = new Map<string, ComparisonTrialRecord>();

  const manifestPath = getSampleManifestPath(outputDir, sampleId);
  if (fs.existsSync(manifestPath)) {
    try {
      const manifest = JSON.parse(fs.readFileSync(manifestPath, "utf8")) as {
        trials?: ComparisonTrialRecord[];
      };
      if (Array.isArray(manifest?.trials)) {
        for (const t of manifest.trials) {
          if (
            t &&
            (t.condition === "A" || t.condition === "B") &&
            Number.isInteger(t.repetition)
          ) {
            trialsMap.set(`${t.repetition}:${t.condition}`, t);
          }
        }
      }
    } catch {
      // Ignore corrupt manifest and recover from individual trial files.
    }
  }

  const trialsDir = path.join(outputDir, "trials");
  if (fs.existsSync(trialsDir)) {
    const prefix = `${sampleId}-rep`;
    for (const entry of fs.readdirSync(trialsDir)) {
      if (!entry.startsWith(prefix) || !entry.endsWith(".json")) continue;
      try {
        const trial = JSON.parse(
          fs.readFileSync(path.join(trialsDir, entry), "utf8"),
        ) as ComparisonTrialRecord;
        if (
          trial &&
          (trial.condition === "A" || trial.condition === "B") &&
          Number.isInteger(trial.repetition)
        ) {
          trialsMap.set(`${trial.repetition}:${trial.condition}`, trial);
        }
      } catch {
        // Ignore unreadable partial temp/corrupt file.
      }
    }
  }

  return trialsMap;
}

function buildSampleManifest(
  sample: PilotSampleRecord,
  trialsMap: Map<string, ComparisonTrialRecord>,
  repetitions: number,
  payloadSha256: string,
) {
  const trials = Array.from(trialsMap.values()).sort((a, b) => {
    if (a.repetition !== b.repetition) return a.repetition - b.repetition;
    if (a.condition !== b.condition) return a.condition.localeCompare(b.condition);
    return (a.executionOrder ?? 0) - (b.executionOrder ?? 0);
  });

  const okCount = trials.filter((t) => t.status === "ok").length;
  const errorCount = trials.filter((t) => t.status === "error").length;

  return {
    sampleId: sample.sampleId,
    speaker: sample.speaker,
    isDysarthria: sample.isDysarthria,
    gender: sample.gender,
    durationMs: sample.durationMs,
    groundTruth: sample.groundTruth,
    asrTranscript: sample.asrTranscript,
    acousticMetadata: sample.acousticMetadata ?? null,
    acousticMetadataStatus: sample.acousticMetadataStatus,
    conditionDefinitions: {
      A: "baseline",
      B: "updated",
    },
    repetitionsConfigured: repetitions,
    expectedTrials: repetitions * 2,
    completedOkTrials: okCount,
    failedTrials: errorCount,
    requestPayloadSha256: payloadSha256,
    parityVerified: true,
    updatedAt: new Date().toISOString(),
    trials,
  };
}

async function executeConditionTrial(
  condition: ComparisonCondition,
  payload: SuggestionRequestPayload,
  timeoutMs: number,
  apiKey: string,
  deps?: RunComparisonDependencies,
): Promise<{
  status: "ok" | "error";
  latencyMs: number;
  output: SuggestionApiResponse | null;
  error: { httpStatus: number | null; code: string; message: string } | null;
}> {
  const started = Date.now();
  const controller = new AbortController();
  const timer = setTimeout(
    () => controller.abort(new Error(`Client timeout after ${timeoutMs}ms`)),
    timeoutMs,
  );

  try {
    const fn =
      condition === "A"
        ? (deps?.runBaseline ?? generateBaselineSuggestions)
        : (deps?.runUpdated ?? generateUpdatedSuggestions);
    const invokeAttempt =
      condition === "A" ? deps?.baselineInvokeAttempt : deps?.updatedInvokeAttempt;

    const output = await fn(apiKey, payload, {
      signal: controller.signal,
      totalBudgetMs: timeoutMs,
      perAttemptTimeoutMs: Math.min(timeoutMs, 12000),
      ...(invokeAttempt ? { invokeAttempt } : {}),
    });

    const latencyMs = Date.now() - started;
    if (!output || !Array.isArray(output.suggestions)) {
      return {
        status: "error",
        latencyMs,
        output: output ?? null,
        error: {
          httpStatus: 502,
          code: "INVALID_RESPONSE_BODY",
          message: "Suggestion service returned without a suggestions array.",
        },
      };
    }

    return {
      status: "ok",
      latencyMs,
      output,
      error: null,
    };
  } catch (err) {
    const latencyMs = Date.now() - started;
    if (err instanceof BaselineServiceError || err instanceof UpdatedServiceError) {
      return {
        status: "error",
        latencyMs,
        output: null,
        error: {
          httpStatus: err.status,
          code: err.code,
          message: err.message,
        },
      };
    }
    const isAbort =
      (err as { name?: string })?.name === "AbortError" ||
      String((err as { message?: unknown })?.message ?? "").includes("timeout");
    return {
      status: "error",
      latencyMs,
      output: null,
      error: {
        httpStatus: isAbort ? 504 : 500,
        code: isAbort ? "CLIENT_TIMEOUT" : "EXECUTION_ERROR",
        message: err instanceof Error ? err.message : String(err),
      },
    };
  } finally {
    clearTimeout(timer);
  }
}

export async function runBaselineVsUpdatedComparison(
  opts: RunComparisonCliOptions,
  deps?: RunComparisonDependencies,
): Promise<{
  selectedSamples: PilotSampleRecord[];
  plannedRequests: number;
  skippedOk: number;
  skippedFailed: number;
  executed: number;
  succeeded: number;
  failed: number;
  seedUsed: number;
}> {
  loadOptionalEnvFile();
  const modelSummary = getConfiguredModelSummary();

  const { totalRows, completedAll, selectedSamples, excludedFailed } =
    loadBaselineVsUpdatedSamples(opts.inputPath, {
      scope: opts.scope,
      sampleId: opts.sampleId,
    });

  const seedUsed =
    opts.seed !== null ? opts.seed : Math.floor(Math.random() * 2147483647);
  const rng = createRng(seedUsed);

  const samplePlans: Array<{
    sample: PilotSampleRecord;
    payloadSha256: string;
    existingTrials: Map<string, ComparisonTrialRecord>;
    repSteps: Array<{
      repetition: number;
      condition: ComparisonCondition;
      implementation: ImplementationKind;
      pairOrder: string;
      payload: SuggestionRequestPayload;
      retryingFailed: boolean;
    }>;
  }> = [];

  let plannedRequests = 0;
  let skippedOk = 0;
  let skippedFailed = 0;

  for (const sample of selectedSamples) {
    const existingTrials = loadExistingSampleTrials(opts.outputDir, sample.sampleId);
    const { payloadA, payloadB, payloadSha256 } = buildComparisonPayloads(sample);
    const repSteps: (typeof samplePlans)[number]["repSteps"] = [];

    for (let rep = 1; rep <= opts.repetitions; rep += 1) {
      const order: ComparisonCondition[] =
        rng() < 0.5 ? ["A", "B"] : ["B", "A"];
      const pairOrder = `${order[0]}->${order[1]}`;

      for (const condition of order) {
        const key = `${rep}:${condition}`;
        const existing = existingTrials.get(key);

        if (existing?.status === "ok") {
          skippedOk += 1;
          continue;
        }
        if (existing?.status === "error" && !opts.retryFailed) {
          skippedFailed += 1;
          continue;
        }

        plannedRequests += 1;
        repSteps.push({
          repetition: rep,
          condition,
          implementation: condition === "A" ? "baseline" : "updated",
          pairOrder,
          payload: condition === "A" ? structuredClone(payloadA) : structuredClone(payloadB),
          retryingFailed: existing?.status === "error",
        });
      }
    }

    samplePlans.push({
      sample,
      payloadSha256,
      existingTrials,
      repSteps,
    });
  }

  const log = (...args: unknown[]) => {
    if (!deps?.quiet) console.log(...args);
  };

  log("\n=== BASELINE (A) VS UPDATED (B) RECONSTRUCTION EVALUATION ===");
  log(`Source pilot summary:   ${opts.inputPath}`);
  log(
    `Pilot rows loaded:      ${totalRows} (${completedAll.length} completed, ${excludedFailed.length} failed excluded)`,
  );
  log(
    `Selected scope/samples: ${opts.sampleId ? `sample ${opts.sampleId}` : opts.scope} -> ${selectedSamples.length} [${selectedSamples.map((s) => s.sampleId).join(", ")}]`,
  );
  log(`Condition A:            baseline (evaluation/baselineSuggestionService.ts)`);
  log(`Condition B:            updated (server/suggestionService.ts)`);
  log(`Model config:           ${modelSummary}`);
  log(`Repetitions/condition:  ${opts.repetitions} (${opts.repetitions * 2} trials/recording)`);
  log(`Ordering seed:          ${seedUsed} (paired A->B / B->A per repetition)`);
  log(`Output directory:       ${opts.outputDir}`);
  log(`Retry failed trials:    ${opts.retryFailed}`);
  log(`Skipped (already ok):   ${skippedOk}`);
  log(`Skipped (prev error):   ${skippedFailed}`);
  log(`Planned API requests:   ${plannedRequests}`);

  if (opts.dryRun) {
    log("\n[DRY RUN] Execution plan (no API calls made, no files written):");
    for (const plan of samplePlans) {
      log(
        `- ${plan.sample.sampleId} (${plan.sample.speaker ?? "unknown"}, acoustic=${plan.sample.acousticMetadataStatus}): ${plan.repSteps.length} request(s)`,
      );
      for (const step of plan.repSteps) {
        log(
          `    rep=${step.repetition} cond=${step.condition} (${step.implementation}) pairOrder=${step.pairOrder}${step.retryingFailed ? " [RETRY]" : ""}`,
        );
      }
    }
    return {
      selectedSamples,
      plannedRequests,
      skippedOk,
      skippedFailed,
      executed: 0,
      succeeded: 0,
      failed: 0,
      seedUsed,
    };
  }

  if (plannedRequests === 0) {
    log(
      "\nAll requested trials are already recorded (or skipped due to prior failure without --retry-failed). Nothing to execute.",
    );
    return {
      selectedSamples,
      plannedRequests,
      skippedOk,
      skippedFailed,
      executed: 0,
      succeeded: 0,
      failed: 0,
      seedUsed,
    };
  }

  const apiKey = (deps?.apiKey ?? process.env.GEMINI_API_KEY ?? "").trim();
  const usesCustomRunner = Boolean(
    deps?.runBaseline ||
      deps?.runUpdated ||
      deps?.baselineInvokeAttempt ||
      deps?.updatedInvokeAttempt,
  );
  if (!apiKey && !usesCustomRunner) {
    throw new Error(
      "GEMINI_API_KEY is not configured in environment or .env. Cannot execute live Gemini trials.",
    );
  }

  fs.mkdirSync(path.join(opts.outputDir, "trials"), { recursive: true });
  writeJsonAtomic(path.join(opts.outputDir, "experiment-metadata.json"), {
    createdAt: new Date().toISOString(),
    sourcePilotSummary: opts.inputPath,
    scope: opts.sampleId ? `sample:${opts.sampleId}` : opts.scope,
    sampleIds: selectedSamples.map((s) => s.sampleId),
    repetitionsConfigured: opts.repetitions,
    seedUsed,
    modelConfig: modelSummary,
    conditions: {
      A: {
        implementation: "baseline",
        source: "evaluation/baselineSuggestionService.ts",
      },
      B: {
        implementation: "updated",
        source: "server/suggestionService.ts",
      },
    },
    acousticMetadataLimitation:
      "Saved pilot JSON contains durationMs and transcript wordCount, but does NOT contain per-word AssemblyAI confidence scores (words[]).",
    ipaIncluded: false,
  });

  const sleepFn = deps?.sleepFn ?? defaultSleep;
  let executed = 0;
  let succeeded = 0;
  let failed = 0;

  for (const plan of samplePlans) {
    const { sample, payloadSha256, existingTrials, repSteps } = plan;
    if (repSteps.length === 0) continue;

    log(
      `\n--- Sample ${sample.sampleId} (${sample.speaker ?? "unknown"}) | ${repSteps.length} pending trial(s) ---`,
    );

    for (const step of repSteps) {
      if (executed > 0 && opts.delayMs > 0) {
        await sleepFn(opts.delayMs);
      }

      executed += 1;
      const outcome = await executeConditionTrial(
        step.condition,
        step.payload,
        opts.timeoutMs,
        apiKey || "test-key",
        deps,
      );

      const trialRecord: ComparisonTrialRecord = {
        sampleId: sample.sampleId,
        speaker: sample.speaker,
        isDysarthria: sample.isDysarthria,
        gender: sample.gender,
        durationMs: sample.durationMs,
        groundTruth: sample.groundTruth,
        asrTranscript: sample.asrTranscript,
        acousticMetadataStatus: sample.acousticMetadataStatus,
        condition: step.condition,
        implementation: step.implementation,
        repetition: step.repetition,
        executionOrder: executed,
        pairOrder: step.pairOrder,
        model: modelSummary,
        latencyMs: outcome.latencyMs,
        status: outcome.status,
        suggestions: outcome.output?.suggestions ?? null,
        uncertaintyLevel: outcome.output?.uncertaintyLevel ?? null,
        uncertaintyReason: outcome.output?.uncertaintyReason ?? null,
        requiresClarification:
          typeof outcome.output?.requiresClarification === "boolean"
            ? outcome.output.requiresClarification
            : null,
        clarificationPrompt: outcome.output?.clarificationPrompt ?? null,
        output: outcome.output,
        error: outcome.error,
        requestPayload: step.payload,
        requestPayloadSha256: payloadSha256,
        payloadParityVerified: true,
        completedAt: new Date().toISOString(),
      };

      const trialPath = getTrialFilePath(
        opts.outputDir,
        sample.sampleId,
        step.repetition,
        step.condition,
      );
      writeJsonAtomic(trialPath, trialRecord);

      existingTrials.set(`${step.repetition}:${step.condition}`, trialRecord);
      const manifest = buildSampleManifest(
        sample,
        existingTrials,
        opts.repetitions,
        payloadSha256,
      );
      writeJsonAtomic(
        getSampleManifestPath(opts.outputDir, sample.sampleId),
        manifest,
      );

      if (outcome.status === "ok") {
        succeeded += 1;
        const top1 = outcome.output?.suggestions?.[0]?.text ?? "<empty>";
        log(
          `[${executed}/${plannedRequests}] ${sample.sampleId} rep=${step.repetition} cond=${step.condition} (${step.implementation}, ${step.pairOrder}) OK ${outcome.latencyMs}ms -> Top1: ${top1}`,
        );
      } else {
        failed += 1;
        if (!deps?.quiet) {
          console.error(
            `[${executed}/${plannedRequests}] ${sample.sampleId} rep=${step.repetition} cond=${step.condition} (${step.implementation}, ${step.pairOrder}) ERROR (${outcome.error?.code}) ${outcome.latencyMs}ms: ${outcome.error?.message}`,
          );
        }
      }
    }
  }

  log("\n=== COMPARISON RUN COMPLETE ===");
  log(`Executed requests: ${executed}`);
  log(`Succeeded:         ${succeeded}`);
  log(`Failed:            ${failed}`);
  log(`Results saved in:  ${opts.outputDir}`);

  return {
    selectedSamples,
    plannedRequests,
    skippedOk,
    skippedFailed,
    executed,
    succeeded,
    failed,
    seedUsed,
  };
}

const isDirectEntry =
  typeof process.argv[1] === "string" &&
  pathToFileURL(path.resolve(process.argv[1])).href === import.meta.url;

if (isDirectEntry) {
  const opts = parseCliArgs(process.argv.slice(2));
  if (opts.help) {
    printUsage();
  } else {
    runBaselineVsUpdatedComparison(opts).catch((err) => {
      console.error("\nFATAL:", err instanceof Error ? err.message : err);
      process.exitCode = 1;
    });
  }
}
