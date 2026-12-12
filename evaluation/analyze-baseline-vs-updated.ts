import fs from "node:fs";
import path from "node:path";
import { pathToFileURL } from "node:url";
import type { ComparisonTrialRecord } from "./run-baseline-vs-updated.ts";

const ROOT = process.cwd();
export const DEFAULT_INPUT_DIR = path.join(
  ROOT,
  "evaluation",
  "results",
  "baseline-vs-updated",
);
const WER_EPSILON = 1e-9;

// Light grammatical glue excluded when flagging unsupported content substitutions.
const FUNCTION_GLUE_WORDS = new Set([
  "i",
  "me",
  "my",
  "you",
  "your",
  "he",
  "his",
  "she",
  "her",
  "we",
  "our",
  "they",
  "their",
  "it",
  "its",
  "a",
  "an",
  "the",
  "is",
  "are",
  "am",
  "was",
  "were",
  "be",
  "been",
  "being",
  "to",
  "of",
  "in",
  "on",
  "at",
  "for",
  "with",
  "and",
  "or",
  "but",
  "that",
  "this",
  "do",
  "did",
  "does",
  "have",
  "has",
  "had",
  "will",
  "would",
  "can",
  "could",
  "please",
]);

const CONTRACTION_EXPANSIONS: Record<string, string[]> = {
  "i'm": ["i", "am"],
  "you're": ["you", "are"],
  "we're": ["we", "are"],
  "they're": ["they", "are"],
  "he's": ["he", "is"],
  "she's": ["she", "is"],
  "it's": ["it", "is"],
  "that's": ["that", "is"],
  "don't": ["do", "not"],
  "doesn't": ["does", "not"],
  "didn't": ["did", "not"],
  "can't": ["can", "not"],
  cannot: ["can", "not"],
  "won't": ["will", "not"],
  "wouldn't": ["would", "not"],
  "couldn't": ["could", "not"],
  "shouldn't": ["should", "not"],
  "isn't": ["is", "not"],
  "aren't": ["are", "not"],
};

export function normalizeText(text: unknown): string {
  return String(text ?? "")
    .replace(/’/g, "'")
    .toLowerCase()
    .replace(/[^\p{L}\p{N}' ]/gu, " ")
    .replace(/\s+/g, " ")
    .trim();
}

export function words(text: unknown): string[] {
  const normalized = normalizeText(text);
  return normalized ? normalized.split(" ") : [];
}

function expandForSupportCheck(rawWords: string[]): string[] {
  const expanded: string[] = [];
  for (const w of rawWords) {
    const cleaned = w.replace(/^'+|'+$/g, "");
    if (!cleaned) continue;
    const mapped = CONTRACTION_EXPANSIONS[cleaned];
    if (mapped) expanded.push(...mapped);
    else expanded.push(cleaned);
  }
  return expanded;
}

function tokenMatchesSupport(candidateTok: string, supportTok: string): boolean {
  if (candidateTok === supportTok) return true;
  if (candidateTok.length < 3 || supportTok.length < 3) return false;
  const suffixes = ["s", "es", "ed", "d", "ing"];
  return (
    suffixes.some((s) => candidateTok === supportTok + s) ||
    suffixes.some((s) => supportTok === candidateTok + s)
  );
}

/**
 * Counts non-function content tokens in Top-1 that appear in neither the saved ASR
 * transcript nor the ground-truth reference (allowing simple contractions & regular
 * inflections). Serves as a conservative lexical proxy for unsupported substitutions.
 */
export function detectUnsupportedSubstitutions(
  candidateText: string | null,
  asrTranscript: string,
  groundTruth: string,
): { count: number; tokens: string[] } {
  if (!candidateText) return { count: 0, tokens: [] };

  const candTokens = expandForSupportCheck(words(candidateText));
  const supportTokens = expandForSupportCheck([
    ...words(asrTranscript),
    ...words(groundTruth),
  ]);

  const unsupported: string[] = [];
  for (const tok of candTokens) {
    if (FUNCTION_GLUE_WORDS.has(tok)) continue;
    const isSupported = supportTokens.some((sup) =>
      tokenMatchesSupport(tok, sup),
    );
    if (!isSupported) {
      unsupported.push(tok);
    }
  }

  return { count: unsupported.length, tokens: unsupported };
}

export function editDistance(reference: string[], hypothesis: string[]): number {
  const previous = Array.from(
    { length: hypothesis.length + 1 },
    (_, i) => i,
  );

  for (let i = 1; i <= reference.length; i += 1) {
    const current = [i];
    for (let j = 1; j <= hypothesis.length; j += 1) {
      const cost = reference[i - 1] === hypothesis[j - 1] ? 0 : 1;
      current[j] = Math.min(
        previous[j] + 1,
        current[j - 1] + 1,
        previous[j - 1] + cost,
      );
    }
    for (let j = 0; j <= hypothesis.length; j += 1) {
      previous[j] = current[j];
    }
  }

  return previous[hypothesis.length];
}

function percentage(count: number, total: number): number | null {
  return total ? Number(((count / total) * 100).toFixed(2)) : null;
}

function mean(values: number[], decimals = 2): number | null {
  if (!values.length) return null;
  return Number(
    (values.reduce((sum, v) => sum + v, 0) / values.length).toFixed(decimals),
  );
}

function median(values: number[], decimals = 2): number | null {
  if (!values.length) return null;
  const sorted = [...values].sort((a, b) => a - b);
  const mid = Math.floor(sorted.length / 2);
  if (sorted.length % 2 === 1) return sorted[mid];
  return Number(((sorted[mid - 1] + sorted[mid]) / 2).toFixed(decimals));
}

function formatWerPct(wer: number | null | undefined): string {
  return wer === null || wer === undefined ? "N/A" : `${(wer * 100).toFixed(2)}%`;
}

function parsePositiveInt(raw: string | undefined, flagName: string, minValue = 1): number {
  const num = Number(raw);
  if (!Number.isInteger(num) || num < minValue) {
    throw new Error(`${flagName} must be an integer >= ${minValue}. Received: ${raw}`);
  }
  return num;
}

export interface AnalyzeCliOptions {
  inputDir: string;
  outputDir: string;
  sampleId: string | null;
  expectedReps: number;
  writeFiles: boolean;
  help: boolean;
}

export function parseCliArgs(argv: string[]): AnalyzeCliOptions {
  const opts: AnalyzeCliOptions = {
    inputDir: DEFAULT_INPUT_DIR,
    outputDir: DEFAULT_INPUT_DIR,
    sampleId: null,
    expectedReps: 3,
    writeFiles: true,
    help: false,
  };
  let outputSpecified = false;

  for (let i = 0; i < argv.length; i += 1) {
    const arg = argv[i];
    if (arg === "--help" || arg === "-h") {
      opts.help = true;
    } else if (arg === "--no-write") {
      opts.writeFiles = false;
    } else if (arg === "--input-dir") {
      opts.inputDir = path.resolve(argv[++i]);
    } else if (arg.startsWith("--input-dir=")) {
      opts.inputDir = path.resolve(arg.slice("--input-dir=".length));
    } else if (arg === "--output-dir") {
      opts.outputDir = path.resolve(argv[++i]);
      outputSpecified = true;
    } else if (arg.startsWith("--output-dir=")) {
      opts.outputDir = path.resolve(arg.slice("--output-dir=".length));
      outputSpecified = true;
    } else if (arg === "--sample-id") {
      opts.sampleId = argv[++i]?.trim() || null;
    } else if (arg.startsWith("--sample-id=")) {
      opts.sampleId = arg.slice("--sample-id=".length).trim() || null;
    } else if (arg === "--expected-reps") {
      opts.expectedReps = parsePositiveInt(argv[++i], "--expected-reps", 1);
    } else if (arg.startsWith("--expected-reps=")) {
      opts.expectedReps = parsePositiveInt(arg.slice("--expected-reps=".length), "--expected-reps", 1);
    } else {
      throw new Error(`Unknown CLI argument: ${arg}`);
    }
  }

  if (!outputSpecified) opts.outputDir = opts.inputDir;
  return opts;
}

function loadComparisonTrials(inputDir: string, sampleFilter: string | null) {
  if (!fs.existsSync(inputDir)) {
    throw new Error(`Comparison directory not found: ${inputDir}`);
  }

  const trialMap = new Map<string, ComparisonTrialRecord>();
  const sampleMetaMap = new Map<
    string,
    {
      sampleId: string;
      speaker: string | null;
      isDysarthria: string | null;
      gender: string | null;
      durationMs: number | null;
      groundTruth: string;
      asrTranscript: string;
      repetitionsConfigured: number | null;
    }
  >();

  for (const entry of fs.readdirSync(inputDir)) {
    if (!entry.endsWith("-comparison.json")) continue;
    try {
      const manifest = JSON.parse(
        fs.readFileSync(path.join(inputDir, entry), "utf8"),
      );
      if (!manifest?.sampleId) continue;
      if (sampleFilter && manifest.sampleId !== sampleFilter) continue;

      sampleMetaMap.set(manifest.sampleId, {
        sampleId: manifest.sampleId,
        speaker: manifest.speaker ?? null,
        isDysarthria: manifest.isDysarthria ?? null,
        gender: manifest.gender ?? null,
        durationMs: manifest.durationMs ?? null,
        groundTruth: manifest.groundTruth ?? "",
        asrTranscript: manifest.asrTranscript ?? "",
        repetitionsConfigured:
          Number.isInteger(manifest.repetitionsConfigured) &&
          manifest.repetitionsConfigured >= 1
            ? manifest.repetitionsConfigured
            : null,
      });

      if (Array.isArray(manifest.trials)) {
        for (const t of manifest.trials) {
          if (
            t &&
            t.sampleId &&
            (t.condition === "A" || t.condition === "B") &&
            Number.isInteger(t.repetition)
          ) {
            trialMap.set(`${t.sampleId}:${t.repetition}:${t.condition}`, t);
          }
        }
      }
    } catch {
      // Skip unreadable manifest.
    }
  }

  const trialsDir = path.join(inputDir, "trials");
  if (fs.existsSync(trialsDir)) {
    for (const entry of fs.readdirSync(trialsDir)) {
      if (!entry.endsWith(".json")) continue;
      try {
        const trial = JSON.parse(
          fs.readFileSync(path.join(trialsDir, entry), "utf8"),
        ) as ComparisonTrialRecord;
        if (
          !trial?.sampleId ||
          (trial.condition !== "A" && trial.condition !== "B") ||
          !Number.isInteger(trial.repetition)
        ) {
          continue;
        }
        if (sampleFilter && trial.sampleId !== sampleFilter) continue;

        trialMap.set(
          `${trial.sampleId}:${trial.repetition}:${trial.condition}`,
          trial,
        );
        if (!sampleMetaMap.has(trial.sampleId)) {
          sampleMetaMap.set(trial.sampleId, {
            sampleId: trial.sampleId,
            speaker: trial.speaker ?? null,
            isDysarthria: trial.isDysarthria ?? null,
            gender: trial.gender ?? null,
            durationMs: trial.durationMs ?? null,
            groundTruth: trial.groundTruth ?? "",
            asrTranscript: trial.asrTranscript ?? "",
            repetitionsConfigured: null,
          });
        }
      } catch {
        // Skip unreadable trial file.
      }
    }
  }

  const trials = Array.from(trialMap.values()).sort((a, b) => {
    if (a.sampleId !== b.sampleId) return a.sampleId.localeCompare(b.sampleId);
    if (a.repetition !== b.repetition) return a.repetition - b.repetition;
    return a.condition.localeCompare(b.condition);
  });

  return { trials, sampleMetaMap };
}

function getNormalizedCandidates(trial: ComparisonTrialRecord): string[] {
  if (trial?.status !== "ok") return [];
  const raw = Array.isArray(trial.suggestions)
    ? trial.suggestions
    : Array.isArray(trial.output?.suggestions)
      ? trial.output.suggestions
      : [];
  return raw.slice(0, 3).map((item) => normalizeText(item?.text)).filter(Boolean);
}

function getRawTop1Text(trial: ComparisonTrialRecord): string | null {
  if (trial?.status !== "ok") return null;
  const raw = Array.isArray(trial.suggestions)
    ? trial.suggestions
    : Array.isArray(trial.output?.suggestions)
      ? trial.output.suggestions
      : [];
  return typeof raw[0]?.text === "string" && raw[0].text.trim()
    ? raw[0].text.trim()
    : null;
}

function getRequiresClarification(trial: ComparisonTrialRecord): boolean | null {
  if (trial?.status !== "ok") return null;
  if (typeof trial.requiresClarification === "boolean") {
    return trial.requiresClarification;
  }
  if (typeof trial.output?.requiresClarification === "boolean") {
    return trial.output.requiresClarification;
  }
  return null;
}

function computeCandidateWer(gtWords: string[], candidateText: string): number | null {
  if (!gtWords.length) return null;
  const hypWords = words(candidateText);
  const errors = editDistance(gtWords, hypWords);
  return Number((errors / gtWords.length).toFixed(4));
}

function computeConditionSampleStats(okTrials: EvaluatedTrial[]) {
  if (okTrials.length === 0) {
    return {
      successfulReps: 0,
      uniqueTop1Count: 0,
      allRepsIdenticalTop1: null,
      pairwiseTop1Agreement: null,
      top1ExactCorrectCount: 0,
      top3ExactCorrectCount: 0,
      top1AccuracyPct: null,
      top3CoveragePct: null,
      clarificationCount: 0,
      clarificationRatePct: null,
      emptyCandidateLists: 0,
      emptyCandidateListRatePct: null,
      werEvaluatedReps: 0,
      meanTop1WER: null,
      meanBestOfTop3WER: null,
      trialsWithUnsupportedSubstitutions: 0,
      meanUnsupportedSubstitutionsPerTop1: null,
      consistencyClassTop1: "noSuccessfulTrials",
      consistencyClassTop3: "noSuccessfulTrials",
      meanLatencyMs: null,
    };
  }

  const top1Texts = okTrials.map((t) =>
    t.top1Normalized !== null ? t.top1Normalized : "__EMPTY__",
  );
  const uniqueTop1 = new Set(top1Texts);

  let pairwiseAgreement: number | null = null;
  let allIdentical: boolean | null = null;
  if (okTrials.length >= 2) {
    let pairs = 0;
    let matches = 0;
    for (let i = 0; i < top1Texts.length; i += 1) {
      for (let j = i + 1; j < top1Texts.length; j += 1) {
        pairs += 1;
        if (top1Texts[i] === top1Texts[j]) matches += 1;
      }
    }
    pairwiseAgreement = Number((matches / pairs).toFixed(4));
    allIdentical = uniqueTop1.size === 1;
  }

  const top1CorrectCount = okTrials.filter((t) => t.top1ExactMatch === true).length;
  const top3CorrectCount = okTrials.filter((t) => t.top3ExactMatch === true).length;
  const clarificationCount = okTrials.filter(
    (t) => t.requiresClarification === true,
  ).length;
  const emptyCandidateLists = okTrials.filter((t) => t.candidateCount === 0).length;

  const top1WithCandidates = okTrials.filter((t) => t.top1Normalized !== null);
  const unsupportedCounts = top1WithCandidates.map(
    (t) => t.unsupportedSubstitutionCount ?? 0,
  );
  const trialsWithUnsupported = unsupportedCounts.filter((c) => c > 0).length;

  const top1Wers = okTrials
    .map((t) => t.top1WER)
    .filter((v): v is number => typeof v === "number" && Number.isFinite(v));
  const best3Wers = okTrials
    .map((t) => t.bestOfTop3WER)
    .filter((v): v is number => typeof v === "number" && Number.isFinite(v));

  const classify = (correctCount: number, total: number, clarifCount: number) => {
    if (total === 0) return "noSuccessfulTrials";
    if (correctCount === total) return "alwaysCorrect";
    if (correctCount === 0 && clarifCount === total) return "clarificationOnly";
    if (correctCount === 0) return "alwaysIncorrect";
    return "mixed";
  };

  return {
    successfulReps: okTrials.length,
    uniqueTop1Count: uniqueTop1.size,
    allRepsIdenticalTop1: allIdentical,
    pairwiseTop1Agreement: pairwiseAgreement,
    top1ExactCorrectCount: top1CorrectCount,
    top3ExactCorrectCount: top3CorrectCount,
    top1AccuracyPct: percentage(top1CorrectCount, okTrials.length),
    top3CoveragePct: percentage(top3CorrectCount, okTrials.length),
    clarificationCount,
    clarificationRatePct: percentage(clarificationCount, okTrials.length),
    emptyCandidateLists,
    emptyCandidateListRatePct: percentage(emptyCandidateLists, okTrials.length),
    werEvaluatedReps: top1Wers.length,
    meanTop1WER: mean(top1Wers, 4),
    meanBestOfTop3WER: mean(best3Wers, 4),
    trialsWithUnsupportedSubstitutions: trialsWithUnsupported,
    meanUnsupportedSubstitutionsPerTop1: mean(unsupportedCounts, 3),
    consistencyClassTop1: classify(
      top1CorrectCount,
      okTrials.length,
      clarificationCount,
    ),
    consistencyClassTop3: classify(
      top3CorrectCount,
      okTrials.length,
      clarificationCount,
    ),
    meanLatencyMs: mean(
      okTrials
        .map((t) => t.latencyMs)
        .filter((v): v is number => typeof v === "number"),
      2,
    ),
  };
}

interface EvaluatedTrial {
  sampleId: string;
  speaker: string | null;
  repetition: number;
  condition: "A" | "B";
  implementation: string;
  pairOrder: string | null;
  executionOrder: number | null;
  status: "ok" | "error";
  outcome: string;
  latencyMs: number | null;
  groundTruthNormalized: string;
  asrTranscriptNormalized: string;
  candidateCount: number | null;
  top1Normalized: string | null;
  candidatesNormalized: string[] | null;
  top1ExactMatch: boolean | null;
  top3ExactMatch: boolean | null;
  top1WER: number | null;
  bestOfTop3WER: number | null;
  unsupportedSubstitutionCount: number | null;
  unsupportedSubstitutionTokens: string[] | null;
  requiresClarification: boolean | null;
  uncertaintyLevel: string | null;
  error: { httpStatus?: number | null; code?: string; message?: string } | null;
  completedAt: string | null;
}

function summarizeConditionGlobal(
  evaluatedTrials: EvaluatedTrial[],
  sampleRows: Array<{
    conditionA: ReturnType<typeof computeConditionSampleStats>;
    conditionB: ReturnType<typeof computeConditionSampleStats>;
  }>,
  conditionKey: "A" | "B",
) {
  const condTrials = evaluatedTrials.filter((t) => t.condition === conditionKey);
  const okTrials = condTrials.filter((t) => t.status === "ok");
  const failedTrials = condTrials.filter((t) => t.status !== "ok");

  const top1Correct = okTrials.filter((t) => t.top1ExactMatch === true).length;
  const top3Correct = okTrials.filter((t) => t.top3ExactMatch === true).length;
  const clarificationCount = okTrials.filter(
    (t) => t.requiresClarification === true,
  ).length;
  const emptyLists = okTrials.filter((t) => t.candidateCount === 0).length;

  const top1Wers = okTrials
    .map((t) => t.top1WER)
    .filter((v): v is number => typeof v === "number" && Number.isFinite(v));
  const best3Wers = okTrials
    .map((t) => t.bestOfTop3WER)
    .filter((v): v is number => typeof v === "number" && Number.isFinite(v));

  const top1WithCandidates = okTrials.filter((t) => t.top1Normalized !== null);
  const unsupportedCounts = top1WithCandidates.map(
    (t) => t.unsupportedSubstitutionCount ?? 0,
  );
  const trialsWithUnsupported = unsupportedCounts.filter((c) => c > 0).length;

  const perSampleStats = sampleRows.map((row) =>
    conditionKey === "A" ? row.conditionA : row.conditionB,
  );
  const samplesWithOk = perSampleStats.filter((s) => s.successfulReps > 0);
  const samplesWithWer = perSampleStats.filter((s) => s.werEvaluatedReps > 0);
  const multiRepSamples = perSampleStats.filter((s) => s.successfulReps >= 2);
  const latencies = okTrials
    .map((t) => t.latencyMs)
    .filter((v): v is number => typeof v === "number" && Number.isFinite(v));

  const countClass = (
    field: "consistencyClassTop1" | "consistencyClassTop3",
    cls: string,
  ) => samplesWithOk.filter((s) => s[field] === cls).length;

  return {
    implementation: conditionKey === "A" ? "baseline" : "updated",
    totalTrialsRecorded: condTrials.length,
    successfulTrials: okTrials.length,
    failedTrialsExcludedFromRates: failedTrials.length,
    trialLevel: {
      top1ExactCorrect: top1Correct,
      top1ExactAccuracyPct: percentage(top1Correct, okTrials.length),
      top3ExactCovered: top3Correct,
      top3ExactCoveragePct: percentage(top3Correct, okTrials.length),
      clarificationCount,
      clarificationRatePct: percentage(clarificationCount, okTrials.length),
      emptyCandidateListsCount: emptyLists,
      emptyCandidateListRatePct: percentage(emptyLists, okTrials.length),
      unsupportedSubstitutions: {
        trialsWithTop1Candidates: top1WithCandidates.length,
        trialsWithUnsupportedSubstitutions: trialsWithUnsupported,
        trialsWithUnsupportedSubstitutionsPct: percentage(
          trialsWithUnsupported,
          top1WithCandidates.length,
        ),
        totalUnsupportedSubstitutionTokens: unsupportedCounts.reduce(
          (a, b) => a + b,
          0,
        ),
        meanUnsupportedSubstitutionsPerTop1: mean(unsupportedCounts, 3),
      },
      outcomeBreakdown: {
        exactMatch: okTrials.filter((t) => t.outcome === "exact_match").length,
        inexactReconstruction: okTrials.filter(
          (t) => t.outcome === "inexact_reconstruction",
        ).length,
        clarificationRequested: okTrials.filter(
          (t) => t.outcome === "clarification_requested",
        ).length,
        emptyWithoutClarification: okTrials.filter(
          (t) => t.outcome === "empty_without_clarification",
        ).length,
      },
    },
    wer: {
      trialsWithCandidates: top1Wers.length,
      meanTop1WER: mean(top1Wers, 4),
      meanBestOfTop3WER_oracleUpperBound: mean(best3Wers, 4),
      macroAveragedPerSample: {
        samplesCounted: samplesWithWer.length,
        meanTop1WER: mean(
          samplesWithWer
            .map((s) => s.meanTop1WER)
            .filter((v): v is number => v !== null),
          4,
        ),
        meanBestOfTop3WER_oracleUpperBound: mean(
          samplesWithWer
            .map((s) => s.meanBestOfTop3WER)
            .filter((v): v is number => v !== null),
          4,
        ),
      },
    },
    macroAveragedPerSample: {
      samplesCounted: samplesWithOk.length,
      meanTop1ExactAccuracyPct: mean(
        samplesWithOk
          .map((s) => s.top1AccuracyPct)
          .filter((v): v is number => v !== null),
        2,
      ),
      meanTop3ExactCoveragePct: mean(
        samplesWithOk
          .map((s) => s.top3CoveragePct)
          .filter((v): v is number => v !== null),
        2,
      ),
      meanClarificationRatePct: mean(
        samplesWithOk
          .map((s) => s.clarificationRatePct)
          .filter((v): v is number => v !== null),
        2,
      ),
    },
    consistencyAcrossRepetitions: {
      multiRepSamplesEvaluated: multiRepSamples.length,
      allRepsIdenticalTop1Count: multiRepSamples.filter(
        (s) => s.allRepsIdenticalTop1 === true,
      ).length,
      allRepsIdenticalTop1Pct: percentage(
        multiRepSamples.filter((s) => s.allRepsIdenticalTop1 === true).length,
        multiRepSamples.length,
      ),
      meanPairwiseTop1AgreementPct: mean(
        multiRepSamples
          .map((s) =>
            s.pairwiseTop1Agreement !== null
              ? s.pairwiseTop1Agreement * 100
              : null,
          )
          .filter((v): v is number => v !== null),
        2,
      ),
      meanUniqueTop1PerSample: mean(
        multiRepSamples.map((s) => s.uniqueTop1Count),
        2,
      ),
      top1OutcomeBreakdown: {
        alwaysCorrect: countClass("consistencyClassTop1", "alwaysCorrect"),
        mixed: countClass("consistencyClassTop1", "mixed"),
        clarificationOnly: countClass(
          "consistencyClassTop1",
          "clarificationOnly",
        ),
        alwaysIncorrect: countClass("consistencyClassTop1", "alwaysIncorrect"),
      },
      top3OutcomeBreakdown: {
        alwaysCorrect: countClass("consistencyClassTop3", "alwaysCorrect"),
        mixed: countClass("consistencyClassTop3", "mixed"),
        clarificationOnly: countClass(
          "consistencyClassTop3",
          "clarificationOnly",
        ),
        alwaysIncorrect: countClass("consistencyClassTop3", "alwaysIncorrect"),
      },
    },
    latencyMs: {
      mean: mean(latencies, 2),
      median: median(latencies, 2),
    },
  };
}

function escapeCsv(value: unknown): string {
  const text = String(value ?? "");
  return `"${text.replace(/"/g, '""')}"`;
}

function writeCsv(filePath: string, rows: Array<Record<string, unknown>>): void {
  if (!rows.length) {
    fs.writeFileSync(filePath, "", "utf8");
    return;
  }
  const columns = Object.keys(rows[0]);
  const lines = [
    columns.join(","),
    ...rows.map((row) => columns.map((col) => escapeCsv(row[col])).join(",")),
  ];
  fs.writeFileSync(filePath, lines.join("\n"), "utf8");
}

export function analyzeBaselineVsUpdatedDirectory(opts: AnalyzeCliOptions) {
  const { trials, sampleMetaMap } = loadComparisonTrials(
    opts.inputDir,
    opts.sampleId,
  );

  if (trials.length === 0) {
    throw new Error(
      `No comparison trial files found in ${opts.inputDir}${opts.sampleId ? ` for sampleId ${opts.sampleId}` : ""}.`,
    );
  }

  const evaluatedTrials: EvaluatedTrial[] = trials.map((t) => {
    const isOk =
      t.status === "ok" &&
      Array.isArray(t.suggestions ?? t.output?.suggestions);
    const candidates = isOk ? getNormalizedCandidates(t) : [];
    const normalizedGt = normalizeText(t.groundTruth);
    const gtWords = words(t.groundTruth);
    const top1Text = candidates.length > 0 ? candidates[0] : null;
    const rawTop1 = isOk ? getRawTop1Text(t) : null;
    const requiresClarification = isOk ? getRequiresClarification(t) : null;
    const isClarification = isOk && requiresClarification === true;

    const top1Exact = !isOk
      ? null
      : isClarification
        ? null
        : top1Text !== null && top1Text === normalizedGt;
    const top3Exact = !isOk
      ? null
      : isClarification
        ? null
        : candidates.some((cand) => cand === normalizedGt);

    const top1WER =
      isOk && top1Text !== null ? computeCandidateWer(gtWords, top1Text) : null;
    const candidateWers =
      isOk && candidates.length > 0 && gtWords.length > 0
        ? candidates
            .map((cand) => computeCandidateWer(gtWords, cand))
            .filter((v): v is number => v !== null)
        : [];
    const bestOfTop3WER =
      candidateWers.length > 0 ? Math.min(...candidateWers) : null;

    const unsupported =
      isOk && rawTop1 !== null
        ? detectUnsupportedSubstitutions(rawTop1, t.asrTranscript, t.groundTruth)
        : null;

    let outcome = "failed";
    if (isOk) {
      if (isClarification) outcome = "clarification_requested";
      else if (candidates.length === 0) outcome = "empty_without_clarification";
      else if (top1Exact === true) outcome = "exact_match";
      else outcome = "inexact_reconstruction";
    }

    return {
      sampleId: t.sampleId,
      speaker: t.speaker ?? null,
      repetition: t.repetition,
      condition: t.condition,
      implementation:
        t.implementation ?? (t.condition === "A" ? "baseline" : "updated"),
      pairOrder: t.pairOrder ?? null,
      executionOrder: t.executionOrder ?? null,
      status: isOk ? "ok" : "error",
      outcome,
      latencyMs: typeof t.latencyMs === "number" ? t.latencyMs : null,
      groundTruthNormalized: normalizedGt,
      asrTranscriptNormalized: normalizeText(t.asrTranscript),
      candidateCount: isOk ? candidates.length : null,
      top1Normalized: top1Text,
      candidatesNormalized: isOk ? candidates : null,
      top1ExactMatch: top1Exact,
      top3ExactMatch: top3Exact,
      top1WER,
      bestOfTop3WER,
      unsupportedSubstitutionCount: unsupported ? unsupported.count : null,
      unsupportedSubstitutionTokens: unsupported ? unsupported.tokens : null,
      requiresClarification,
      uncertaintyLevel: isOk
        ? (t.uncertaintyLevel ?? t.output?.uncertaintyLevel ?? null)
        : null,
      error: isOk
        ? null
        : (t.error ?? { code: "UNKNOWN_ERROR", message: "Trial failed" }),
      completedAt: t.completedAt ?? null,
    };
  });

  const sampleIds = Array.from(
    new Set(evaluatedTrials.map((t) => t.sampleId)),
  ).sort();

  const missingTrials: Array<{
    sampleId: string;
    repetition: number;
    condition: "A" | "B";
  }> = [];
  const sampleRows: Array<Record<string, any>> = [];
  const pairedComparisons: Array<{
    sampleId: string;
    repetition: number;
    aTop1: boolean | null;
    bTop1: boolean | null;
    aTop3: boolean | null;
    bTop3: boolean | null;
    aTop1WER: number | null;
    bTop1WER: number | null;
    aBest3WER: number | null;
    bBest3WER: number | null;
    aUnsupported: number | null;
    bUnsupported: number | null;
    improvedTop1: boolean;
    regressedTop1: boolean;
    improvedTop3: boolean;
    regressedTop3: boolean;
  }> = [];

  const incompleteBreakdown = {
    failedOnly: 0,
    missingOnly: 0,
    failedAndMissing: 0,
  };
  let totalExpectedPairs = 0;

  for (const sampleId of sampleIds) {
    const meta = sampleMetaMap.get(sampleId);
    const sampleTrials = evaluatedTrials.filter((t) => t.sampleId === sampleId);
    const expectedReps = meta?.repetitionsConfigured ?? opts.expectedReps;
    totalExpectedPairs += expectedReps;

    const gtWords = words(
      meta?.groundTruth || sampleTrials[0]?.groundTruthNormalized,
    );
    const asrWords = words(
      meta?.asrTranscript || sampleTrials[0]?.asrTranscriptNormalized,
    );
    const asrErrors = editDistance(gtWords, asrWords);
    const asrWER = gtWords.length
      ? Number((asrErrors / gtWords.length).toFixed(4))
      : null;

    const okA = sampleTrials.filter(
      (t) => t.condition === "A" && t.status === "ok",
    );
    const okB = sampleTrials.filter(
      (t) => t.condition === "B" && t.status === "ok",
    );
    const errA = sampleTrials.filter(
      (t) => t.condition === "A" && t.status !== "ok",
    );
    const errB = sampleTrials.filter(
      (t) => t.condition === "B" && t.status !== "ok",
    );

    let missingACount = 0;
    let missingBCount = 0;

    const maxRepSeen = Math.max(
      expectedReps,
      ...sampleTrials.map((t) => t.repetition),
    );

    for (let rep = 1; rep <= maxRepSeen; rep += 1) {
      const trialA = sampleTrials.find(
        (t) => t.repetition === rep && t.condition === "A",
      );
      const trialB = sampleTrials.find(
        (t) => t.repetition === rep && t.condition === "B",
      );

      const isExpectedSlot = rep <= expectedReps;
      if (isExpectedSlot) {
        if (!trialA) {
          missingACount += 1;
          missingTrials.push({ sampleId, repetition: rep, condition: "A" });
        }
        if (!trialB) {
          missingBCount += 1;
          missingTrials.push({ sampleId, repetition: rep, condition: "B" });
        }
      }

      if (trialA?.status === "ok" && trialB?.status === "ok") {
        pairedComparisons.push({
          sampleId,
          repetition: rep,
          aTop1: trialA.top1ExactMatch,
          bTop1: trialB.top1ExactMatch,
          aTop3: trialA.top3ExactMatch,
          bTop3: trialB.top3ExactMatch,
          aTop1WER: trialA.top1WER,
          bTop1WER: trialB.top1WER,
          aBest3WER: trialA.bestOfTop3WER,
          bBest3WER: trialB.bestOfTop3WER,
          aUnsupported: trialA.unsupportedSubstitutionCount,
          bUnsupported: trialB.unsupportedSubstitutionCount,
          improvedTop1:
            trialA.top1ExactMatch === false && trialB.top1ExactMatch === true,
          regressedTop1:
            trialA.top1ExactMatch === true && trialB.top1ExactMatch === false,
          improvedTop3:
            trialA.top3ExactMatch === false && trialB.top3ExactMatch === true,
          regressedTop3:
            trialA.top3ExactMatch === true && trialB.top3ExactMatch === false,
        });
      } else if (isExpectedSlot) {
        const hasMissing = !trialA || !trialB;
        const hasFailed =
          (Boolean(trialA) && trialA?.status !== "ok") ||
          (Boolean(trialB) && trialB?.status !== "ok");
        if (hasFailed && hasMissing) incompleteBreakdown.failedAndMissing += 1;
        else if (hasFailed) incompleteBreakdown.failedOnly += 1;
        else incompleteBreakdown.missingOnly += 1;
      }
    }

    const statsA = computeConditionSampleStats(okA);
    const statsB = computeConditionSampleStats(okB);

    sampleRows.push({
      sampleId,
      speaker: meta?.speaker ?? sampleTrials[0]?.speaker ?? null,
      category: gtWords.length === 1 ? "SingleWord" : "Multiword",
      groundTruthNormalized:
        normalizeText(meta?.groundTruth) || sampleTrials[0]?.groundTruthNormalized || "",
      asrTranscriptNormalized:
        normalizeText(meta?.asrTranscript) || sampleTrials[0]?.asrTranscriptNormalized || "",
      asrWER,
      expectedRepsPerCondition: expectedReps,
      missingA: missingACount,
      missingB: missingBCount,
      failedA: errA.length,
      failedB: errB.length,
      conditionA: statsA,
      conditionB: statsB,
      deltaTop1AccuracyPct:
        statsA.top1AccuracyPct !== null && statsB.top1AccuracyPct !== null
          ? Number((statsB.top1AccuracyPct - statsA.top1AccuracyPct).toFixed(2))
          : null,
      deltaTop3CoveragePct:
        statsA.top3CoveragePct !== null && statsB.top3CoveragePct !== null
          ? Number((statsB.top3CoveragePct - statsA.top3CoveragePct).toFixed(2))
          : null,
      deltaMeanTop1WER:
        statsA.meanTop1WER !== null && statsB.meanTop1WER !== null
          ? Number((statsB.meanTop1WER - statsA.meanTop1WER).toFixed(4))
          : null,
      deltaMeanBestOfTop3WER:
        statsA.meanBestOfTop3WER !== null && statsB.meanBestOfTop3WER !== null
          ? Number(
              (statsB.meanBestOfTop3WER - statsA.meanBestOfTop3WER).toFixed(4),
            )
          : null,
    });
  }

  const failedTrialsList = evaluatedTrials
    .filter((t) => t.status !== "ok")
    .map((t) => ({
      sampleId: t.sampleId,
      repetition: t.repetition,
      condition: t.condition,
      implementation: t.implementation,
      httpStatus: t.error?.httpStatus ?? null,
      code: t.error?.code ?? "UNKNOWN_ERROR",
      message: t.error?.message ?? "Unknown failure",
    }));

  const pairedTop1NonClarif = pairedComparisons.filter(
    (p) => p.aTop1 !== null && p.bTop1 !== null,
  );
  const pairedTop3NonClarif = pairedComparisons.filter(
    (p) => p.aTop3 !== null && p.bTop3 !== null,
  );

  const summarizePairedLowerIsBetter = (
    pairs: typeof pairedComparisons,
    keyA: "aTop1WER" | "aBest3WER" | "aUnsupported",
    keyB: "bTop1WER" | "bBest3WER" | "bUnsupported",
  ) => {
    const valid = pairs.filter((p) => p[keyA] !== null && p[keyB] !== null);
    const improved = valid.filter(
      (p) => (p[keyB] as number) < (p[keyA] as number) - WER_EPSILON,
    ).length;
    const regressed = valid.filter(
      (p) => (p[keyB] as number) > (p[keyA] as number) + WER_EPSILON,
    ).length;
    const ties = valid.length - improved - regressed;
    const deltas = valid.map((p) => (p[keyB] as number) - (p[keyA] as number));
    return {
      pairsEvaluated: valid.length,
      improved,
      regressed,
      ties,
      netGain: improved - regressed,
      meanDelta: mean(deltas, 4),
    };
  };

  const incompletePairsExcluded =
    incompleteBreakdown.failedOnly +
    incompleteBreakdown.missingOnly +
    incompleteBreakdown.failedAndMissing;

  const condASummary = summarizeConditionGlobal(
    evaluatedTrials,
    sampleRows as any,
    "A",
  );
  const condBSummary = summarizeConditionGlobal(
    evaluatedTrials,
    sampleRows as any,
    "B",
  );

  const report = {
    generatedAt: new Date().toISOString(),
    inputDir: opts.inputDir,
    normalizationNote:
      "Exact match and WER computed after lowercasing, stripping punctuation (preserving apostrophes), and collapsing whitespace; contractions are NOT expanded for exact-match/WER scoring.",
    unsupportedSubstitutionNote:
      "Unsupported substitutions count non-function Top-1 content tokens absent from both the saved ASR transcript and ground truth (after contraction & regular inflection normalization). This lexical proxy may undercount paraphrased function-word swaps or overcount valid synonyms.",
    bestOfTop3Caveat:
      "Best-of-Top-3 WER measures whether an accurate candidate appears anywhere in Top 3 (oracle/user-selection upper bound); it must NOT be treated as Top-1 ranking performance.",
    denominatorPolicy:
      "Failed requests are reported separately and excluded from accuracy, coverage, WER, clarification, empty-candidate, and unsupported-substitution denominators.",
    inventory: {
      samplesAnalyzed: sampleIds.length,
      expectedTrialsTotal: totalExpectedPairs * 2,
      totalTrialsRecorded: evaluatedTrials.length,
      successfulTrials: evaluatedTrials.filter((t) => t.status === "ok").length,
      failedTrials: failedTrialsList.length,
      missingExpectedTrials: missingTrials.length,
    },
    conditionA_baseline: condASummary,
    conditionB_updated: condBSummary,
    pairedRepetitionComparisons: {
      expectedPairsTotal: totalExpectedPairs,
      completePairsEvaluated: pairedComparisons.length,
      incompletePairsExcluded,
      incompleteBreakdown,
      top1: {
        improved: pairedTop1NonClarif.filter((p) => p.improvedTop1).length,
        regressed: pairedTop1NonClarif.filter((p) => p.regressedTop1).length,
        bothCorrect: pairedTop1NonClarif.filter(
          (p) => p.aTop1 === true && p.bTop1 === true,
        ).length,
        bothIncorrect: pairedTop1NonClarif.filter(
          (p) => p.aTop1 === false && p.bTop1 === false,
        ).length,
        ties: pairedTop1NonClarif.filter((p) => p.aTop1 === p.bTop1).length,
        netGain:
          pairedTop1NonClarif.filter((p) => p.improvedTop1).length -
          pairedTop1NonClarif.filter((p) => p.regressedTop1).length,
        clarificationInvolved:
          pairedComparisons.length - pairedTop1NonClarif.length,
      },
      top3: {
        improved: pairedTop3NonClarif.filter((p) => p.improvedTop3).length,
        regressed: pairedTop3NonClarif.filter((p) => p.regressedTop3).length,
        bothCorrect: pairedTop3NonClarif.filter(
          (p) => p.aTop3 === true && p.bTop3 === true,
        ).length,
        bothIncorrect: pairedTop3NonClarif.filter(
          (p) => p.aTop3 === false && p.bTop3 === false,
        ).length,
        ties: pairedTop3NonClarif.filter((p) => p.aTop3 === p.bTop3).length,
        netGain:
          pairedTop3NonClarif.filter((p) => p.improvedTop3).length -
          pairedTop3NonClarif.filter((p) => p.regressedTop3).length,
        clarificationInvolved:
          pairedComparisons.length - pairedTop3NonClarif.length,
      },
      wer: {
        top1: summarizePairedLowerIsBetter(
          pairedComparisons,
          "aTop1WER",
          "bTop1WER",
        ),
        bestOfTop3_oracleUpperBound: summarizePairedLowerIsBetter(
          pairedComparisons,
          "aBest3WER",
          "bBest3WER",
        ),
      },
      unsupportedSubstitutions: summarizePairedLowerIsBetter(
        pairedComparisons,
        "aUnsupported",
        "bUnsupported",
      ),
    },
    failedRequests: failedTrialsList,
    missingTrials,
    sampleResults: sampleRows,
    trialResults: evaluatedTrials,
  };

  let savedPaths: { jsonPath: string; sampleCsvPath: string; trialCsvPath: string } | null =
    null;

  if (opts.writeFiles) {
    fs.mkdirSync(opts.outputDir, { recursive: true });
    const timestamp = new Date().toISOString().replace(/[:.]/g, "-");
    const jsonPath = path.join(
      opts.outputDir,
      `baseline-vs-updated-analysis-${timestamp}.json`,
    );
    const sampleCsvPath = path.join(
      opts.outputDir,
      `baseline-vs-updated-samples-${timestamp}.csv`,
    );
    const trialCsvPath = path.join(
      opts.outputDir,
      `baseline-vs-updated-trials-${timestamp}.csv`,
    );

    fs.writeFileSync(jsonPath, JSON.stringify(report, null, 2), "utf8");

    const flatSampleRows = sampleRows.map((r) => ({
      sampleId: r.sampleId,
      speaker: r.speaker ?? "",
      category: r.category,
      asrWER: r.asrWER ?? "",
      expectedRepsPerCondition: r.expectedRepsPerCondition,
      A_okReps: r.conditionA.successfulReps,
      A_failedReps: r.failedA,
      A_missingReps: r.missingA,
      A_top1AccuracyPct: r.conditionA.top1AccuracyPct ?? "",
      A_top3CoveragePct: r.conditionA.top3CoveragePct ?? "",
      A_meanTop1WER: r.conditionA.meanTop1WER ?? "",
      A_meanBestOfTop3WER: r.conditionA.meanBestOfTop3WER ?? "",
      A_clarificationRatePct: r.conditionA.clarificationRatePct ?? "",
      A_emptyCandidateListRatePct: r.conditionA.emptyCandidateListRatePct ?? "",
      A_meanUnsupportedSubstitutions:
        r.conditionA.meanUnsupportedSubstitutionsPerTop1 ?? "",
      A_pairwiseTop1Agreement: r.conditionA.pairwiseTop1Agreement ?? "",
      B_okReps: r.conditionB.successfulReps,
      B_failedReps: r.failedB,
      B_missingReps: r.missingB,
      B_top1AccuracyPct: r.conditionB.top1AccuracyPct ?? "",
      B_top3CoveragePct: r.conditionB.top3CoveragePct ?? "",
      B_meanTop1WER: r.conditionB.meanTop1WER ?? "",
      B_meanBestOfTop3WER: r.conditionB.meanBestOfTop3WER ?? "",
      B_clarificationRatePct: r.conditionB.clarificationRatePct ?? "",
      B_emptyCandidateListRatePct: r.conditionB.emptyCandidateListRatePct ?? "",
      B_meanUnsupportedSubstitutions:
        r.conditionB.meanUnsupportedSubstitutionsPerTop1 ?? "",
      B_pairwiseTop1Agreement: r.conditionB.pairwiseTop1Agreement ?? "",
      deltaTop1AccuracyPct: r.deltaTop1AccuracyPct ?? "",
      deltaTop3CoveragePct: r.deltaTop3CoveragePct ?? "",
      deltaMeanTop1WER: r.deltaMeanTop1WER ?? "",
      deltaMeanBestOfTop3WER: r.deltaMeanBestOfTop3WER ?? "",
    }));

    const flatTrialRows = evaluatedTrials.map((t) => ({
      sampleId: t.sampleId,
      speaker: t.speaker ?? "",
      repetition: t.repetition,
      condition: t.condition,
      implementation: t.implementation,
      pairOrder: t.pairOrder ?? "",
      executionOrder: t.executionOrder ?? "",
      status: t.status,
      outcome: t.outcome,
      latencyMs: t.latencyMs ?? "",
      candidateCount: t.candidateCount ?? "",
      requiresClarification: t.requiresClarification ?? "",
      top1ExactMatch: t.top1ExactMatch ?? "",
      top3ExactMatch: t.top3ExactMatch ?? "",
      top1WER: t.top1WER ?? "",
      bestOfTop3WER: t.bestOfTop3WER ?? "",
      unsupportedSubstitutionCount: t.unsupportedSubstitutionCount ?? "",
      unsupportedSubstitutionTokens: (t.unsupportedSubstitutionTokens ?? []).join(";"),
      top1Normalized: t.top1Normalized ?? "",
      groundTruthNormalized: t.groundTruthNormalized,
      errorCode: t.error?.code ?? "",
      errorMessage: t.error?.message ?? "",
    }));

    writeCsv(sampleCsvPath, flatSampleRows);
    writeCsv(trialCsvPath, flatTrialRows);
    savedPaths = { jsonPath, sampleCsvPath, trialCsvPath };
  }

  return { report, savedPaths };
}

function printReportSummary(
  report: ReturnType<typeof analyzeBaselineVsUpdatedDirectory>["report"],
  savedPaths: ReturnType<typeof analyzeBaselineVsUpdatedDirectory>["savedPaths"],
) {
  console.log("\n========== BASELINE (A) VS UPDATED (B) ANALYSIS ==========\n");
  console.log(`Samples analyzed:        ${report.inventory.samplesAnalyzed}`);
  console.log(
    `Trials recorded:         ${report.inventory.totalTrialsRecorded}/${report.inventory.expectedTrialsTotal} (${report.inventory.successfulTrials} ok, ${report.inventory.failedTrials} failed, ${report.inventory.missingExpectedTrials} missing)`,
  );

  for (const [label, cond] of [
    ["CONDITION A — BASELINE", report.conditionA_baseline],
    ["CONDITION B — UPDATED", report.conditionB_updated],
  ] as const) {
    console.log(`\n${label}`);
    console.log(
      `1. Top-1 exact accuracy:    ${cond.trialLevel.top1ExactAccuracyPct ?? "N/A"}% (${cond.trialLevel.top1ExactCorrect}/${cond.successfulTrials} ok; macro: ${cond.macroAveragedPerSample.meanTop1ExactAccuracyPct ?? "N/A"}%)`,
    );
    console.log(
      `2. Top-1 WER:               ${formatWerPct(cond.wer.meanTop1WER)} (${cond.wer.trialsWithCandidates}/${cond.successfulTrials} ok with candidates)`,
    );
    console.log(
      `3. Best-of-Top-3 WER*:      ${formatWerPct(cond.wer.meanBestOfTop3WER_oracleUpperBound)} (*oracle upper bound, not Top-1 ranking)`,
    );
    console.log(
      `4. Top-3 exact coverage:    ${cond.trialLevel.top3ExactCoveragePct ?? "N/A"}% (${cond.trialLevel.top3ExactCovered}/${cond.successfulTrials} ok)`,
    );
    console.log(
      `5. Clarification rate:      ${cond.trialLevel.clarificationRatePct ?? "N/A"}% (${cond.trialLevel.clarificationCount}/${cond.successfulTrials})`,
    );
    console.log(
      `6. Empty candidate rate:    ${cond.trialLevel.emptyCandidateListRatePct ?? "N/A"}% (${cond.trialLevel.emptyCandidateListsCount}/${cond.successfulTrials})`,
    );
    console.log(
      `7. Unsupported subst. (T1): ${cond.trialLevel.unsupportedSubstitutions.trialsWithUnsupportedSubstitutionsPct ?? "N/A"}% trials (${cond.trialLevel.unsupportedSubstitutions.trialsWithUnsupportedSubstitutions}/${cond.trialLevel.unsupportedSubstitutions.trialsWithTop1Candidates}), mean=${cond.trialLevel.unsupportedSubstitutions.meanUnsupportedSubstitutionsPerTop1 ?? "N/A"} tokens/Top1`,
    );
    console.log(
      `10. Repeatability (Top-1):  ${cond.consistencyAcrossRepetitions.allRepsIdenticalTop1Count}/${cond.consistencyAcrossRepetitions.multiRepSamplesEvaluated} identical (${cond.consistencyAcrossRepetitions.allRepsIdenticalTop1Pct ?? "N/A"}%), mean pairwise=${cond.consistencyAcrossRepetitions.meanPairwiseTop1AgreementPct ?? "N/A"}%`,
    );
  }

  const p = report.pairedRepetitionComparisons;
  console.log("\n8. PAIRED A/B DIFFERENCES (complete pairs only)");
  console.log(
    `Pairs evaluated:         ${p.completePairsEvaluated}/${p.expectedPairsTotal} (excluded: ${p.incompletePairsExcluded} -> failedOnly=${p.incompleteBreakdown.failedOnly}, missingOnly=${p.incompleteBreakdown.missingOnly}, failedAndMissing=${p.incompleteBreakdown.failedAndMissing})`,
  );
  console.log(
    `Top-1 exact (B vs A):    improved=${p.top1.improved}, regressed=${p.top1.regressed}, ties=${p.top1.ties}, net=${p.top1.netGain}, clarifInvolved=${p.top1.clarificationInvolved}`,
  );
  console.log(
    `Top-3 exact (B vs A):    improved=${p.top3.improved}, regressed=${p.top3.regressed}, ties=${p.top3.ties}, net=${p.top3.netGain}`,
  );
  console.log(
    `Top-1 WER (B vs A):      improved=${p.wer.top1.improved}, regressed=${p.wer.top1.regressed}, ties=${p.wer.top1.ties}, net=${p.wer.top1.netGain}, meanDelta=${formatWerPct(p.wer.top1.meanDelta)}`,
  );
  console.log(
    `Best-of-3 WER (B vs A):  improved=${p.wer.bestOfTop3_oracleUpperBound.improved}, regressed=${p.wer.bestOfTop3_oracleUpperBound.regressed}, ties=${p.wer.bestOfTop3_oracleUpperBound.ties}, meanDelta=${formatWerPct(p.wer.bestOfTop3_oracleUpperBound.meanDelta)}`,
  );
  console.log(
    `Unsupported subst (B-A): improved=${p.unsupportedSubstitutions.improved}, regressed=${p.unsupportedSubstitutions.regressed}, ties=${p.unsupportedSubstitutions.ties}, meanDelta=${p.unsupportedSubstitutions.meanDelta ?? "N/A"}`,
  );

  console.log("\n9. PER-SAMPLE RESULTS");
  console.table(
    report.sampleResults.map((r) => ({
      Sample: r.sampleId,
      Speaker: r.speaker ?? "-",
      A_Top1:
        r.conditionA.successfulReps > 0
          ? `${r.conditionA.top1ExactCorrectCount}/${r.conditionA.successfulReps}`
          : `0 (${r.failedA} err)`,
      B_Top1:
        r.conditionB.successfulReps > 0
          ? `${r.conditionB.top1ExactCorrectCount}/${r.conditionB.successfulReps}`
          : `0 (${r.failedB} err)`,
      A_WER1: formatWerPct(r.conditionA.meanTop1WER),
      B_WER1: formatWerPct(r.conditionB.meanTop1WER),
      A_WER3: formatWerPct(r.conditionA.meanBestOfTop3WER),
      B_WER3: formatWerPct(r.conditionB.meanBestOfTop3WER),
      A_Unsup: r.conditionA.meanUnsupportedSubstitutionsPerTop1 ?? "N/A",
      B_Unsup: r.conditionB.meanUnsupportedSubstitutionsPerTop1 ?? "N/A",
    })),
  );

  if (report.failedRequests.length > 0) {
    console.log("\nFAILED REQUESTS (reported separately, excluded from rate denominators)");
    console.table(report.failedRequests);
  }

  if (savedPaths) {
    console.log("\nSaved reports:");
    console.log(savedPaths.jsonPath);
    console.log(savedPaths.sampleCsvPath);
    console.log(savedPaths.trialCsvPath);
  }
}

const isDirectEntry =
  typeof process.argv[1] === "string" &&
  pathToFileURL(path.resolve(process.argv[1])).href === import.meta.url;

if (isDirectEntry) {
  const opts = parseCliArgs(process.argv.slice(2));
  if (opts.help) {
    console.log(`Usage: npx tsx evaluation/analyze-baseline-vs-updated.ts [--input-dir <path>] [--output-dir <path>] [--sample-id <id>] [--expected-reps <n>] [--no-write]`);
  } else {
    const { report, savedPaths } = analyzeBaselineVsUpdatedDirectory(opts);
    printReportSummary(report, savedPaths);
  }
}
