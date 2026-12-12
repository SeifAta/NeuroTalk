import fs from "node:fs";
import path from "node:path";

const ROOT = process.cwd();
const DEFAULT_INPUT_DIR = path.join(
  ROOT,
  "evaluation",
  "results",
  "repeatability",
);
const WER_EPSILON = 1e-9;

function normalize(text) {
  return String(text ?? "")
    .toLowerCase()
    .replace(/[^\p{L}\p{N}' ]/gu, " ")
    .replace(/\s+/g, " ")
    .trim();
}

function words(text) {
  const normalized = normalize(text);
  return normalized ? normalized.split(" ") : [];
}

function editDistance(reference, hypothesis) {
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

function percentage(count, total) {
  return total ? Number(((count / total) * 100).toFixed(2)) : null;
}

function mean(values, decimals = 2) {
  if (!values.length) return null;
  return Number(
    (values.reduce((sum, v) => sum + v, 0) / values.length).toFixed(decimals),
  );
}

function median(values, decimals = 2) {
  if (!values.length) return null;
  const sorted = [...values].sort((a, b) => a - b);
  const mid = Math.floor(sorted.length / 2);
  if (sorted.length % 2 === 1) return sorted[mid];
  return Number(((sorted[mid - 1] + sorted[mid]) / 2).toFixed(decimals));
}

function formatWerPct(wer) {
  return wer === null || wer === undefined ? "N/A" : `${(wer * 100).toFixed(2)}%`;
}

function parsePositiveInt(raw, flagName, minValue = 1) {
  const num = Number(raw);
  if (!Number.isInteger(num) || num < minValue) {
    throw new Error(`${flagName} must be an integer >= ${minValue}. Received: ${raw}`);
  }
  return num;
}

function parseCliArgs(argv) {
  const opts = {
    inputDir: DEFAULT_INPUT_DIR,
    outputDir: null,
    sampleId: null,
    expectedReps: 3,
    help: false,
  };

  for (let i = 0; i < argv.length; i += 1) {
    const arg = argv[i];
    if (arg === "--help" || arg === "-h") {
      opts.help = true;
    } else if (arg === "--input-dir") {
      opts.inputDir = path.resolve(argv[++i]);
    } else if (arg.startsWith("--input-dir=")) {
      opts.inputDir = path.resolve(arg.slice("--input-dir=".length));
    } else if (arg === "--output-dir") {
      opts.outputDir = path.resolve(argv[++i]);
    } else if (arg.startsWith("--output-dir=")) {
      opts.outputDir = path.resolve(arg.slice("--output-dir=".length));
    } else if (arg === "--sample-id") {
      opts.sampleId = argv[++i]?.trim() || null;
    } else if (arg.startsWith("--sample-id=")) {
      opts.sampleId = arg.slice("--sample-id=".length).trim() || null;
    } else if (arg === "--expected-reps") {
      opts.expectedReps = parsePositiveInt(argv[++i], "--expected-reps", 1);
    } else if (arg.startsWith("--expected-reps=")) {
      opts.expectedReps = parsePositiveInt(
        arg.slice("--expected-reps=".length),
        "--expected-reps",
        1,
      );
    } else {
      throw new Error(`Unknown CLI argument: ${arg}`);
    }
  }

  if (!opts.outputDir) opts.outputDir = opts.inputDir;
  return opts;
}

function printUsage() {
  console.log(`Usage:
  node evaluation/analyze-torgo-repeatability.mjs [options]

Options:
  --input-dir <path>      Directory containing repeatability outputs (default: evaluation/results/repeatability)
  --output-dir <path>     Directory to write JSON/CSV reports (default: same as --input-dir)
  --sample-id <id>        Optional filter for a single sampleId (e.g. 0032)
  --expected-reps <n>     Fallback expected repetitions per condition when manifest lacks repetitionsConfigured (default: 3)
  --help                  Show this help message
`);
}

function loadRepeatabilityTrials(inputDir, sampleFilter) {
  if (!fs.existsSync(inputDir)) {
    throw new Error(`Repeatability directory not found: ${inputDir}`);
  }

  const trialMap = new Map();
  const sampleMetaMap = new Map();

  for (const entry of fs.readdirSync(inputDir)) {
    if (!entry.endsWith("-repeatability.json")) continue;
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
        );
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

function getNormalizedCandidates(trial) {
  if (trial?.status !== "ok") return [];
  const raw = Array.isArray(trial.suggestions)
    ? trial.suggestions
    : Array.isArray(trial.output?.suggestions)
      ? trial.output.suggestions
      : [];
  return raw.slice(0, 3).map((item) => normalize(item?.text)).filter(Boolean);
}

function getRequiresClarification(trial) {
  if (trial?.status !== "ok") return null;
  if (typeof trial.requiresClarification === "boolean") {
    return trial.requiresClarification;
  }
  if (typeof trial.output?.requiresClarification === "boolean") {
    return trial.output.requiresClarification;
  }
  return null;
}

function computeCandidateWer(gtWords, candidateText) {
  if (!gtWords.length) return null;
  const hypWords = words(candidateText);
  const errors = editDistance(gtWords, hypWords);
  return Number((errors / gtWords.length).toFixed(4));
}

function computeConditionSampleStats(okTrials) {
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
      consistencyClassTop1: "noSuccessfulTrials",
      consistencyClassTop3: "noSuccessfulTrials",
      meanLatencyMs: null,
    };
  }

  const top1Texts = okTrials.map((t) =>
    t.top1Normalized !== null ? t.top1Normalized : "__EMPTY__",
  );
  const uniqueTop1 = new Set(top1Texts);

  let pairwiseAgreement = null;
  let allIdentical = null;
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

  const top1Wers = okTrials
    .map((t) => t.top1WER)
    .filter((v) => typeof v === "number" && Number.isFinite(v));
  const best3Wers = okTrials
    .map((t) => t.bestOfTop3WER)
    .filter((v) => typeof v === "number" && Number.isFinite(v));

  const classify = (correctCount, total, clarifCount) => {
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
      okTrials.map((t) => t.latencyMs).filter((v) => typeof v === "number"),
      2,
    ),
  };
}

function summarizeConditionGlobal(evaluatedTrials, sampleRows, conditionKey) {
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
    .filter((v) => typeof v === "number" && Number.isFinite(v));
  const best3Wers = okTrials
    .map((t) => t.bestOfTop3WER)
    .filter((v) => typeof v === "number" && Number.isFinite(v));

  const perSampleStats = sampleRows.map((row) =>
    conditionKey === "A" ? row.conditionA : row.conditionB,
  );
  const samplesWithOk = perSampleStats.filter((s) => s.successfulReps > 0);
  const samplesWithWer = perSampleStats.filter((s) => s.werEvaluatedReps > 0);
  const multiRepSamples = perSampleStats.filter((s) => s.successfulReps >= 2);
  const latencies = okTrials
    .map((t) => t.latencyMs)
    .filter((v) => typeof v === "number" && Number.isFinite(v));

  const countClass = (field, cls) =>
    samplesWithOk.filter((s) => s[field] === cls).length;

  return {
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
      meanBestOfTop3WER: mean(best3Wers, 4),
      macroAveragedPerSample: {
        samplesCounted: samplesWithWer.length,
        meanTop1WER: mean(
          samplesWithWer
            .map((s) => s.meanTop1WER)
            .filter((v) => v !== null),
          4,
        ),
        meanBestOfTop3WER: mean(
          samplesWithWer
            .map((s) => s.meanBestOfTop3WER)
            .filter((v) => v !== null),
          4,
        ),
      },
    },
    macroAveragedPerSample: {
      samplesCounted: samplesWithOk.length,
      meanTop1ExactAccuracyPct: mean(
        samplesWithOk
          .map((s) => s.top1AccuracyPct)
          .filter((v) => v !== null),
        2,
      ),
      meanTop3ExactCoveragePct: mean(
        samplesWithOk
          .map((s) => s.top3CoveragePct)
          .filter((v) => v !== null),
        2,
      ),
      meanClarificationRatePct: mean(
        samplesWithOk
          .map((s) => s.clarificationRatePct)
          .filter((v) => v !== null),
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
          .filter((v) => v !== null),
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

function escapeCsv(value) {
  const text = String(value ?? "");
  return `"${text.replace(/"/g, '""')}"`;
}

function writeCsv(filePath, rows) {
  if (!rows.length) {
    fs.writeFileSync(filePath, "", "utf8");
    return;
  }
  const columns = Object.keys(rows[0]);
  const lines = [
    columns.join(","),
    ...rows.map((row) =>
      columns.map((col) => escapeCsv(row[col])).join(","),
    ),
  ];
  fs.writeFileSync(filePath, lines.join("\n"), "utf8");
}

function main() {
  const opts = parseCliArgs(process.argv.slice(2));
  if (opts.help) {
    printUsage();
    return;
  }

  const { trials, sampleMetaMap } = loadRepeatabilityTrials(
    opts.inputDir,
    opts.sampleId,
  );

  if (trials.length === 0) {
    throw new Error(
      `No repeatability trial files found in ${opts.inputDir}${opts.sampleId ? ` for sampleId ${opts.sampleId}` : ""}.`,
    );
  }

  const evaluatedTrials = trials.map((t) => {
    const isOk =
      t.status === "ok" &&
      Array.isArray(t.suggestions ?? t.output?.suggestions);
    const candidates = isOk ? getNormalizedCandidates(t) : [];
    const normalizedGt = normalize(t.groundTruth);
    const gtWords = words(t.groundTruth);
    const top1Text = candidates.length > 0 ? candidates[0] : null;
    const requiresClarification = isOk ? getRequiresClarification(t) : null;
    const isClarification = isOk && requiresClarification === true;

    // Do not automatically classify clarification trials as either successful or incorrect reconstructions.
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
            .filter((v) => v !== null)
        : [];
    const bestOfTop3WER =
      candidateWers.length > 0 ? Math.min(...candidateWers) : null;

    let outcome = "failed";
    if (isOk) {
      if (isClarification) {
        outcome = "clarification_requested";
      } else if (candidates.length === 0) {
        outcome = "empty_without_clarification";
      } else if (top1Exact === true) {
        outcome = "exact_match";
      } else {
        outcome = "inexact_reconstruction";
      }
    }

    return {
      sampleId: t.sampleId,
      speaker: t.speaker ?? null,
      repetition: t.repetition,
      condition: t.condition,
      pairOrder: t.pairOrder ?? null,
      executionOrder: t.executionOrder ?? null,
      status: isOk ? "ok" : "error",
      outcome,
      latencyMs: typeof t.latencyMs === "number" ? t.latencyMs : null,
      groundTruthNormalized: normalizedGt,
      asrTranscriptNormalized: normalize(t.asrTranscript),
      candidateCount: isOk ? candidates.length : null,
      top1Normalized: top1Text,
      candidatesNormalized: isOk ? candidates : null,
      top1ExactMatch: top1Exact,
      top3ExactMatch: top3Exact,
      top1WER,
      bestOfTop3WER,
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

  const missingTrials = [];
  const sampleRows = [];
  const pairedComparisons = [];
  const incompleteBreakdown = {
    failedOnly: 0,
    missingOnly: 0,
    failedAndMissing: 0,
  };
  let totalExpectedPairs = 0;

  for (const sampleId of sampleIds) {
    const meta = sampleMetaMap.get(sampleId) ?? {};
    const sampleTrials = evaluatedTrials.filter((t) => t.sampleId === sampleId);
    const expectedReps = meta.repetitionsConfigured ?? opts.expectedReps;
    totalExpectedPairs += expectedReps;

    const gtWords = words(
      meta.groundTruth || sampleTrials[0]?.groundTruthNormalized,
    );
    const asrWords = words(
      meta.asrTranscript || sampleTrials[0]?.asrTranscriptNormalized,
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
          aClarification: trialA.requiresClarification === true,
          bClarification: trialB.requiresClarification === true,
          aTop1: trialA.top1ExactMatch,
          bTop1: trialB.top1ExactMatch,
          aTop3: trialA.top3ExactMatch,
          bTop3: trialB.top3ExactMatch,
          aTop1WER: trialA.top1WER,
          bTop1WER: trialB.top1WER,
          aBest3WER: trialA.bestOfTop3WER,
          bBest3WER: trialB.bestOfTop3WER,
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
          (Boolean(trialA) && trialA.status !== "ok") ||
          (Boolean(trialB) && trialB.status !== "ok");
        if (hasFailed && hasMissing) {
          incompleteBreakdown.failedAndMissing += 1;
        } else if (hasFailed) {
          incompleteBreakdown.failedOnly += 1;
        } else {
          incompleteBreakdown.missingOnly += 1;
        }
      }
    }

    const statsA = computeConditionSampleStats(okA);
    const statsB = computeConditionSampleStats(okB);

    sampleRows.push({
      sampleId,
      speaker: meta.speaker ?? sampleTrials[0]?.speaker ?? null,
      category: gtWords.length === 1 ? "SingleWord" : "Multiword",
      groundTruthNormalized: normalize(meta.groundTruth),
      asrTranscriptNormalized: normalize(meta.asrTranscript),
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
      httpStatus: t.error?.httpStatus ?? null,
      code: t.error?.code ?? "UNKNOWN_ERROR",
      message: t.error?.message ?? "Unknown failure",
    }));

  const pairedTop1NonClarif = pairedComparisons.filter(
    (p) => p.aTop1 !== null && p.bTop1 !== null,
  );
  const pairedTop1ClarifInvolved =
    pairedComparisons.length - pairedTop1NonClarif.length;

  const pairedTop1Improved = pairedTop1NonClarif.filter(
    (p) => p.improvedTop1,
  ).length;
  const pairedTop1Regressed = pairedTop1NonClarif.filter(
    (p) => p.regressedTop1,
  ).length;
  const pairedTop1BothCorrect = pairedTop1NonClarif.filter(
    (p) => p.aTop1 === true && p.bTop1 === true,
  ).length;
  const pairedTop1BothIncorrect = pairedTop1NonClarif.filter(
    (p) => p.aTop1 === false && p.bTop1 === false,
  ).length;

  const pairedTop3NonClarif = pairedComparisons.filter(
    (p) => p.aTop3 !== null && p.bTop3 !== null,
  );
  const pairedTop3ClarifInvolved =
    pairedComparisons.length - pairedTop3NonClarif.length;

  const pairedTop3Improved = pairedTop3NonClarif.filter(
    (p) => p.improvedTop3,
  ).length;
  const pairedTop3Regressed = pairedTop3NonClarif.filter(
    (p) => p.regressedTop3,
  ).length;
  const pairedTop3BothCorrect = pairedTop3NonClarif.filter(
    (p) => p.aTop3 === true && p.bTop3 === true,
  ).length;
  const pairedTop3BothIncorrect = pairedTop3NonClarif.filter(
    (p) => p.aTop3 === false && p.bTop3 === false,
  ).length;

  // Paired WER comparisons (lower WER is improvement)
  const pairedTop1WerPairs = pairedComparisons.filter(
    (p) => p.aTop1WER !== null && p.bTop1WER !== null,
  );
  const pairedBest3WerPairs = pairedComparisons.filter(
    (p) => p.aBest3WER !== null && p.bBest3WER !== null,
  );

  const summarizePairedWer = (pairs, keyA, keyB) => {
    const improved = pairs.filter((p) => p[keyB] < p[keyA] - WER_EPSILON).length;
    const regressed = pairs.filter((p) => p[keyB] > p[keyA] + WER_EPSILON).length;
    const ties = pairs.length - improved - regressed;
    const deltas = pairs.map((p) => p[keyB] - p[keyA]);
    return {
      pairsEvaluated: pairs.length,
      improved,
      regressed,
      ties,
      netGain: improved - regressed,
      meanDeltaWER: mean(deltas, 4),
    };
  };

  const incompletePairsExcluded =
    incompleteBreakdown.failedOnly +
    incompleteBreakdown.missingOnly +
    incompleteBreakdown.failedAndMissing;

  const condASummary = summarizeConditionGlobal(evaluatedTrials, sampleRows, "A");
  const condBSummary = summarizeConditionGlobal(evaluatedTrials, sampleRows, "B");

  const report = {
    generatedAt: new Date().toISOString(),
    inputDir: opts.inputDir,
    normalizationNote:
      "Exact match and WER after lowercasing, stripping punctuation (preserving apostrophes), and collapsing whitespace; contractions are NOT expanded.",
    denominatorPolicy:
      "Failed requests are excluded from accuracy, coverage, WER, clarification, and empty-candidate-list denominators. Trials with requiresClarification === true are counted under clarification metrics and not automatically classified as successful or incorrect reconstructions.",
    inventory: {
      samplesAnalyzed: sampleIds.length,
      expectedTrialsTotal: totalExpectedPairs * 2,
      totalTrialsRecorded: evaluatedTrials.length,
      successfulTrials: evaluatedTrials.filter((t) => t.status === "ok").length,
      failedTrials: failedTrialsList.length,
      missingExpectedTrials: missingTrials.length,
      missingExpectedRepetitions: missingTrials.length,
    },
    conditionA: condASummary,
    conditionB: condBSummary,
    pairedRepetitionComparisons: {
      expectedPairsTotal: totalExpectedPairs,
      completePairsEvaluated: pairedComparisons.length,
      incompletePairsExcluded,
      incompleteBreakdown,
      top1: {
        improved: pairedTop1Improved,
        regressed: pairedTop1Regressed,
        bothCorrect: pairedTop1BothCorrect,
        bothIncorrect: pairedTop1BothIncorrect,
        ties: pairedTop1BothCorrect + pairedTop1BothIncorrect,
        netGain: pairedTop1Improved - pairedTop1Regressed,
        clarificationInvolved: pairedTop1ClarifInvolved,
      },
      top3: {
        improved: pairedTop3Improved,
        regressed: pairedTop3Regressed,
        bothCorrect: pairedTop3BothCorrect,
        bothIncorrect: pairedTop3BothIncorrect,
        ties: pairedTop3BothCorrect + pairedTop3BothIncorrect,
        netGain: pairedTop3Improved - pairedTop3Regressed,
        clarificationInvolved: pairedTop3ClarifInvolved,
      },
      wer: {
        pairsWithCandidatesEvaluated: pairedTop1WerPairs.length,
        pairsMissingCandidatesExcluded:
          pairedComparisons.length - pairedTop1WerPairs.length,
        top1: summarizePairedWer(pairedTop1WerPairs, "aTop1WER", "bTop1WER"),
        bestOfTop3: summarizePairedWer(
          pairedBest3WerPairs,
          "aBest3WER",
          "bBest3WER",
        ),
      },
    },
    failedRequests: failedTrialsList,
    missingTrials,
    missingRepetitions: missingTrials,
    sampleResults: sampleRows,
    trialResults: evaluatedTrials,
  };

  fs.mkdirSync(opts.outputDir, { recursive: true });
  const timestamp = new Date().toISOString().replace(/[:.]/g, "-");
  const jsonPath = path.join(
    opts.outputDir,
    `repeatability-analysis-${timestamp}.json`,
  );
  const sampleCsvPath = path.join(
    opts.outputDir,
    `repeatability-samples-${timestamp}.csv`,
  );
  const trialCsvPath = path.join(
    opts.outputDir,
    `repeatability-trials-${timestamp}.csv`,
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
    A_top1Correct: r.conditionA.top1ExactCorrectCount,
    A_top1AccuracyPct: r.conditionA.top1AccuracyPct ?? "",
    A_top3Correct: r.conditionA.top3ExactCorrectCount,
    A_top3CoveragePct: r.conditionA.top3CoveragePct ?? "",
    A_meanTop1WER: r.conditionA.meanTop1WER ?? "",
    A_meanBestOfTop3WER: r.conditionA.meanBestOfTop3WER ?? "",
    A_clarificationCount: r.conditionA.clarificationCount,
    A_clarificationRatePct: r.conditionA.clarificationRatePct ?? "",
    A_emptyCandidateLists: r.conditionA.emptyCandidateLists,
    A_uniqueTop1Count: r.conditionA.uniqueTop1Count,
    A_pairwiseTop1Agreement: r.conditionA.pairwiseTop1Agreement ?? "",
    A_allRepsIdenticalTop1: r.conditionA.allRepsIdenticalTop1 ?? "",
    B_okReps: r.conditionB.successfulReps,
    B_failedReps: r.failedB,
    B_missingReps: r.missingB,
    B_top1Correct: r.conditionB.top1ExactCorrectCount,
    B_top1AccuracyPct: r.conditionB.top1AccuracyPct ?? "",
    B_top3Correct: r.conditionB.top3ExactCorrectCount,
    B_top3CoveragePct: r.conditionB.top3CoveragePct ?? "",
    B_meanTop1WER: r.conditionB.meanTop1WER ?? "",
    B_meanBestOfTop3WER: r.conditionB.meanBestOfTop3WER ?? "",
    B_clarificationCount: r.conditionB.clarificationCount,
    B_clarificationRatePct: r.conditionB.clarificationRatePct ?? "",
    B_emptyCandidateLists: r.conditionB.emptyCandidateLists,
    B_uniqueTop1Count: r.conditionB.uniqueTop1Count,
    B_pairwiseTop1Agreement: r.conditionB.pairwiseTop1Agreement ?? "",
    B_allRepsIdenticalTop1: r.conditionB.allRepsIdenticalTop1 ?? "",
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
    top1Normalized: t.top1Normalized ?? "",
    groundTruthNormalized: t.groundTruthNormalized,
    errorCode: t.error?.code ?? "",
    errorMessage: t.error?.message ?? "",
  }));

  writeCsv(sampleCsvPath, flatSampleRows);
  writeCsv(trialCsvPath, flatTrialRows);

  console.log("\n========== TORGO A/B REPEATABILITY ANALYSIS ==========\n");
  console.log(`Samples analyzed:        ${report.inventory.samplesAnalyzed}`);
  console.log(
    `Trials recorded:         ${report.inventory.totalTrialsRecorded}/${report.inventory.expectedTrialsTotal} (${report.inventory.successfulTrials} ok, ${report.inventory.failedTrials} failed, ${report.inventory.missingExpectedTrials} missing)`,
  );

  for (const [label, cond] of [
    ["CONDITION A — WITHOUT IPA", condASummary],
    ["CONDITION B — WITH IPA", condBSummary],
  ]) {
    console.log(`\n${label}`);
    console.log(
      `Top-1 exact accuracy:    ${cond.trialLevel.top1ExactAccuracyPct ?? "N/A"}% (${cond.trialLevel.top1ExactCorrect}/${cond.successfulTrials} ok trials; macro avg: ${cond.macroAveragedPerSample.meanTop1ExactAccuracyPct ?? "N/A"}%)`,
    );
    console.log(
      `Top-3 exact coverage:    ${cond.trialLevel.top3ExactCoveragePct ?? "N/A"}% (${cond.trialLevel.top3ExactCovered}/${cond.successfulTrials} ok trials; macro avg: ${cond.macroAveragedPerSample.meanTop3ExactCoveragePct ?? "N/A"}%)`,
    );
    console.log(
      `Candidate Top-1 WER:     ${formatWerPct(cond.wer.meanTop1WER)} (${cond.wer.trialsWithCandidates}/${cond.successfulTrials} ok trials with candidates; macro avg: ${formatWerPct(cond.wer.macroAveragedPerSample.meanTop1WER)})`,
    );
    console.log(
      `Best-of-Top-3 WER:       ${formatWerPct(cond.wer.meanBestOfTop3WER)} (macro avg: ${formatWerPct(cond.wer.macroAveragedPerSample.meanBestOfTop3WER)})`,
    );
    console.log(
      `Clarifications:          ${cond.trialLevel.clarificationCount}/${cond.successfulTrials} (${cond.trialLevel.clarificationRatePct ?? "N/A"}%)`,
    );
    console.log(
      `Empty candidate lists:   ${cond.trialLevel.emptyCandidateListsCount}/${cond.successfulTrials} (${cond.trialLevel.emptyCandidateListRatePct ?? "N/A"}%)`,
    );
    console.log(
      `Top-1 consistency:       ${cond.consistencyAcrossRepetitions.allRepsIdenticalTop1Count}/${cond.consistencyAcrossRepetitions.multiRepSamplesEvaluated} samples identical (${cond.consistencyAcrossRepetitions.allRepsIdenticalTop1Pct ?? "N/A"}%), mean pairwise agreement=${cond.consistencyAcrossRepetitions.meanPairwiseTop1AgreementPct ?? "N/A"}%`,
    );
    console.log(
      `Top-1 outcome stability: always=${cond.consistencyAcrossRepetitions.top1OutcomeBreakdown.alwaysCorrect}, mixed=${cond.consistencyAcrossRepetitions.top1OutcomeBreakdown.mixed}, clarifOnly=${cond.consistencyAcrossRepetitions.top1OutcomeBreakdown.clarificationOnly}, never=${cond.consistencyAcrossRepetitions.top1OutcomeBreakdown.alwaysIncorrect}`,
    );
  }

  console.log("\nPAIRED A/B DIFFERENCES (complete pairs only)");
  console.log(
    `Pairs evaluated:         ${report.pairedRepetitionComparisons.completePairsEvaluated}/${report.pairedRepetitionComparisons.expectedPairsTotal} (incomplete excluded: ${report.pairedRepetitionComparisons.incompletePairsExcluded} -> failedOnly=${incompleteBreakdown.failedOnly}, missingOnly=${incompleteBreakdown.missingOnly}, failedAndMissing=${incompleteBreakdown.failedAndMissing})`,
  );
  console.log(
    `Top-1 exact (B vs A):    improved=${pairedTop1Improved}, regressed=${pairedTop1Regressed}, ties=${pairedTop1BothCorrect + pairedTop1BothIncorrect} (bothOk=${pairedTop1BothCorrect}, bothFail=${pairedTop1BothIncorrect}), net=${pairedTop1Improved - pairedTop1Regressed}, clarifInvolved=${pairedTop1ClarifInvolved}`,
  );
  console.log(
    `Top-3 exact (B vs A):    improved=${pairedTop3Improved}, regressed=${pairedTop3Regressed}, ties=${pairedTop3BothCorrect + pairedTop3BothIncorrect} (bothOk=${pairedTop3BothCorrect}, bothFail=${pairedTop3BothIncorrect}), net=${pairedTop3Improved - pairedTop3Regressed}, clarifInvolved=${pairedTop3ClarifInvolved}`,
  );
  console.log(
    `Top-1 WER (B vs A):      evaluated=${report.pairedRepetitionComparisons.wer.top1.pairsEvaluated}, improved=${report.pairedRepetitionComparisons.wer.top1.improved}, regressed=${report.pairedRepetitionComparisons.wer.top1.regressed}, ties=${report.pairedRepetitionComparisons.wer.top1.ties}, net=${report.pairedRepetitionComparisons.wer.top1.netGain}, meanDelta=${formatWerPct(report.pairedRepetitionComparisons.wer.top1.meanDeltaWER)}`,
  );
  console.log(
    `Best-of-3 WER (B vs A):  evaluated=${report.pairedRepetitionComparisons.wer.bestOfTop3.pairsEvaluated}, improved=${report.pairedRepetitionComparisons.wer.bestOfTop3.improved}, regressed=${report.pairedRepetitionComparisons.wer.bestOfTop3.regressed}, ties=${report.pairedRepetitionComparisons.wer.bestOfTop3.ties}, net=${report.pairedRepetitionComparisons.wer.bestOfTop3.netGain}, meanDelta=${formatWerPct(report.pairedRepetitionComparisons.wer.bestOfTop3.meanDeltaWER)}`,
  );

  console.log("\nPER-SAMPLE SUMMARY");
  console.table(
    sampleRows.map((r) => ({
      Sample: r.sampleId,
      Speaker: r.speaker ?? "-",
      A_Top1:
        r.conditionA.successfulReps > 0
          ? `${r.conditionA.top1ExactCorrectCount}/${r.conditionA.successfulReps} (${r.conditionA.top1AccuracyPct}%)`
          : `0 ok (${r.failedA} err, ${r.missingA} miss)`,
      B_Top1:
        r.conditionB.successfulReps > 0
          ? `${r.conditionB.top1ExactCorrectCount}/${r.conditionB.successfulReps} (${r.conditionB.top1AccuracyPct}%)`
          : `0 ok (${r.failedB} err, ${r.missingB} miss)`,
      A_WER1: formatWerPct(r.conditionA.meanTop1WER),
      B_WER1: formatWerPct(r.conditionB.meanTop1WER),
      A_WER3: formatWerPct(r.conditionA.meanBestOfTop3WER),
      B_WER3: formatWerPct(r.conditionB.meanBestOfTop3WER),
      A_Clarif: r.conditionA.clarificationCount,
      B_Clarif: r.conditionB.clarificationCount,
    })),
  );

  if (failedTrialsList.length > 0) {
    console.log("\nFAILED REQUESTS (excluded from accuracy/coverage/WER/clarification/empty denominators)");
    console.table(failedTrialsList);
  }

  if (missingTrials.length > 0) {
    console.log("\nMISSING EXPECTED TRIALS (distinct from recorded failures)");
    console.table(missingTrials);
  }

  console.log("\nSaved reports:");
  console.log(jsonPath);
  console.log(sampleCsvPath);
  console.log(trialCsvPath);
}

main();
