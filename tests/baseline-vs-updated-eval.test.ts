import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import * as baselineSvc from "../evaluation/baselineSuggestionService.ts";
import * as updatedSvc from "../server/suggestionService.ts";
import {
  buildComparisonPayloads,
  DEFAULT_PILOT_SUMMARY_PATH,
  loadBaselineVsUpdatedSamples,
  runBaselineVsUpdatedComparison,
} from "../evaluation/run-baseline-vs-updated.ts";
import {
  analyzeBaselineVsUpdatedDirectory,
  detectUnsupportedSubstitutions,
} from "../evaluation/analyze-baseline-vs-updated.ts";
import type { ConversationTurn } from "../src/types/suggestions.ts";

const ROOT = process.cwd();

test("1. Baseline and updated implementations are properly isolated and differ in intended reconstruction behavior", () => {
  assert.equal(baselineSvc.GEMINI_MODEL, updatedSvc.GEMINI_MODEL);
  assert.equal(
    baselineSvc.FALLBACK_GEMINI_MODEL,
    updatedSvc.FALLBACK_GEMINI_MODEL,
  );

  const turn: ConversationTurn = {
    turnKey: "1:1",
    role: "user",
    text: "I need my lettuce now.",
    timestamp: "12:00:00",
    isFinal: true,
    acousticMetadata: {
      durationMs: 1300,
      wordCount: 5,
      avgWordConfidence: 0.82,
      minWordConfidence: 0.38,
      lowConfidenceWords: ["lettuce"],
      words: [
        { text: "I", startMs: 100, endMs: 200, confidence: 0.95 },
        { text: "need", startMs: 220, endMs: 420, confidence: 0.93 },
        { text: "my", startMs: 440, endMs: 580, confidence: 0.94 },
        { text: "lettuce", startMs: 600, endMs: 920, confidence: 0.38 },
        { text: "now.", startMs: 940, endMs: 1200, confidence: 0.92 },
      ],
    },
  };

  const baselineFit = baselineSvc.evaluateCandidateAcousticFit(
    "Could someone please bring a salad right away?",
    turn,
  );
  const updatedFit = updatedSvc.evaluateCandidateAcousticFit(
    "Could someone please bring a salad right away?",
    turn,
  );

  assert.equal("reliableAnchorCount" in baselineFit, false);
  assert.equal(updatedFit.reliableAnchorCount, 4);
  assert.equal(updatedFit.retainedReliableAnchorCount, 0);
  assert.ok(
    baselineFit.acousticCompatibilityScore >
      updatedFit.acousticCompatibilityScore,
  );

  // Ranking behavior differs cleanly: updated weights acoustic/anchor fidelity equally (0.5/0.5)
  const rawMixed = JSON.stringify({
    opportunity: { shouldSuggest: true, reason: "test" },
    context: { currentTopic: "test", summaryLine: "test", discussionPoints: [] },
    uncertaintyLevel: "uncertain",
    requiresClarification: false,
    candidates: [
      {
        text: "Could someone bring a salad right away?",
        candidateKind: "reconstruction",
        intentLabel: "Suggested reconstruction",
        relevanceScore: 0.95,
      },
      {
        text: "I need my medicine now.",
        candidateKind: "alternative",
        intentLabel: "Alternative interpretation",
        relevanceScore: 0.82,
      },
    ],
  });

  const baseParsed = baselineSvc.parseAndNormalizeGeminiSuggestionText(
    rawMixed,
    "1:1",
    { mode: "reconstruct", latestFinalUtterance: turn },
  );
  const updParsed = updatedSvc.parseAndNormalizeGeminiSuggestionText(
    rawMixed,
    "1:1",
    { mode: "reconstruct", latestFinalUtterance: turn },
  );

  assert.equal(
    baseParsed.suggestions[0].text,
    "Could someone bring a salad right away?",
  );
  assert.equal(updParsed.suggestions[0].text, "I need my medicine now.");
});

test("2. Pilot loader selects the 9 multiword TORGO recordings with identical A/B payloads and zero IPA", () => {
  const loaded = loadBaselineVsUpdatedSamples(DEFAULT_PILOT_SUMMARY_PATH, {
    scope: "multiword",
  });
  assert.equal(loaded.totalRows, 32);
  assert.equal(loaded.completedAll.length, 24);
  assert.equal(loaded.excludedFailed.length, 8);
  assert.equal(loaded.selectedSamples.length, 9);
  assert.deepEqual(
    loaded.selectedSamples.map((s) => s.sampleId),
    ["0032", "0104", "0014", "0031", "0159", "0421", "0276", "0369", "0101"],
  );

  for (const sample of loaded.selectedSamples) {
    assert.equal(
      sample.acousticMetadataStatus,
      "duration_only_no_word_confidence",
    );
    const { payloadA, payloadB, payloadSha256 } = buildComparisonPayloads(sample);
    assert.equal(payloadSha256.length, 64);
    assert.deepEqual(payloadA, payloadB);
    assert.equal("phoneticEvidence" in payloadA, false);
    assert.equal("phoneticEvidence" in payloadB, false);
    assert.equal(payloadA.mode, "reconstruct");
    assert.deepEqual(payloadA.history, []);
    assert.equal(payloadA.latestFinalUtterance.text, sample.asrTranscript);
  }
});

test("3. Runner assigns conditions properly, enforces identical inputs, handles failures, and resumes without rerunning ok trials", async () => {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "torgo-bu-runner-"));
  const recordedPayloadsA: string[] = [];
  const recordedPayloadsB: string[] = [];
  const executionLog: Array<{ cond: string; text: string }> = [];
  let failBaselineOnce = true;

  const makeMockInvoke =
    (cond: "A" | "B") =>
    async (
      payload: Parameters<typeof updatedSvc.generateContextSuggestions>[1],
    ) => {
      const serialized = JSON.stringify(payload);
      if (cond === "A") recordedPayloadsA.push(serialized);
      else recordedPayloadsB.push(serialized);
      executionLog.push({ cond, text: payload.latestFinalUtterance.text });

      if (cond === "A" && failBaselineOnce) {
        failBaselineOnce = false;
        throw new baselineSvc.SuggestionServiceError(
          "GEMINI_TIMEOUT",
          504,
          "Simulated baseline timeout",
        );
      }

      const text =
        cond === "B"
          ? "I'm willing to experiment for the first time."
          : "I'm ready to experiment for the first time.";

      return {
        mode: "reconstruct" as const,
        opportunity: { shouldSuggest: true, reason: "Mock" },
        context: {
          currentTopic: "Experiment",
          summaryLine: "Mock summary",
          discussionPoints: [],
        },
        suggestions: [
          {
            id: `${payload.latestFinalUtterance.turnKey}:cand:1`,
            rank: 1,
            text,
            intentLabel: "Suggested reconstruction",
            candidateKind: "reconstruction" as const,
            relevanceScore: 0.9,
          },
        ],
        uncertaintyLevel: "uncertain" as const,
        requiresClarification: false,
      };
    };

  try {
    const run1 = await runBaselineVsUpdatedComparison(
      {
        sampleId: "0369",
        scope: "multiword",
        repetitions: 3,
        delayMs: 0,
        timeoutMs: 10000,
        retryFailed: false,
        dryRun: false,
        inputPath: DEFAULT_PILOT_SUMMARY_PATH,
        outputDir: tmpDir,
        seed: 42,
        help: false,
      },
      {
        apiKey: "dummy-key",
        runBaseline: async (_key, payload) => makeMockInvoke("A")(payload),
        runUpdated: async (_key, payload) => makeMockInvoke("B")(payload),
        quiet: true,
      },
    );

    assert.equal(run1.plannedRequests, 6);
    assert.equal(run1.executed, 6);
    assert.equal(run1.succeeded, 5);
    assert.equal(run1.failed, 1);

    // Every A and B request received identical payloads
    assert.equal(recordedPayloadsA.length, 3);
    assert.equal(recordedPayloadsB.length, 3);
    assert.equal(new Set([...recordedPayloadsA, ...recordedPayloadsB]).size, 1);

    // Check trial file condition & implementation tagging
    const rep1A = JSON.parse(
      fs.readFileSync(path.join(tmpDir, "trials", "0369-rep1-A.json"), "utf8"),
    );
    const rep1B = JSON.parse(
      fs.readFileSync(path.join(tmpDir, "trials", "0369-rep1-B.json"), "utf8"),
    );
    assert.equal(rep1A.condition, "A");
    assert.equal(rep1A.implementation, "baseline");
    assert.equal(rep1B.condition, "B");
    assert.equal(rep1B.implementation, "updated");
    assert.equal(rep1A.payloadParityVerified, true);
    assert.equal(rep1A.requestPayloadSha256, rep1B.requestPayloadSha256);
    // Ordering varied across repetitions (not strictly A->B everywhere with seed 42)
    const manifest = JSON.parse(
      fs.readFileSync(path.join(tmpDir, "0369-comparison.json"), "utf8"),
    );
    assert.equal(manifest.completedOkTrials, 5);
    assert.equal(manifest.failedTrials, 1);

    // Pass 2: resume without --retry-failed -> executes 0 requests
    const run2 = await runBaselineVsUpdatedComparison(
      {
        sampleId: "0369",
        scope: "multiword",
        repetitions: 3,
        delayMs: 0,
        timeoutMs: 10000,
        retryFailed: false,
        dryRun: false,
        inputPath: DEFAULT_PILOT_SUMMARY_PATH,
        outputDir: tmpDir,
        seed: 42,
        help: false,
      },
      {
        apiKey: "dummy-key",
        runBaseline: async (_key, payload) => makeMockInvoke("A")(payload),
        runUpdated: async (_key, payload) => makeMockInvoke("B")(payload),
        quiet: true,
      },
    );
    assert.equal(run2.skippedOk, 5);
    assert.equal(run2.skippedFailed, 1);
    assert.equal(run2.executed, 0);

    // Pass 3: resume WITH --retry-failed -> executes ONLY the 1 failed trial
    const run3 = await runBaselineVsUpdatedComparison(
      {
        sampleId: "0369",
        scope: "multiword",
        repetitions: 3,
        delayMs: 0,
        timeoutMs: 10000,
        retryFailed: true,
        dryRun: false,
        inputPath: DEFAULT_PILOT_SUMMARY_PATH,
        outputDir: tmpDir,
        seed: 42,
        help: false,
      },
      {
        apiKey: "dummy-key",
        runBaseline: async (_key, payload) => makeMockInvoke("A")(payload),
        runUpdated: async (_key, payload) => makeMockInvoke("B")(payload),
        quiet: true,
      },
    );
    assert.equal(run3.skippedOk, 5);
    assert.equal(run3.skippedFailed, 0);
    assert.equal(run3.executed, 1);
    assert.equal(run3.succeeded, 1);
    assert.equal(executionLog.length, 7);
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});

test("4. Analyzer computes exact match, Top-1 vs Best-of-Top-3 WER, unsupported substitutions, clarifications, and excludes failed trials from rate denominators", () => {
  // Unit check for unsupported substitutions detector
  const unsup1 = detectUnsupportedSubstitutions(
    "She had a good crew and we worked all year.",
    "She had a good crew and we walked all year.",
    "She had your dark suit in greasy wash water all year.",
  );
  assert.deepEqual(unsup1.tokens, ["worked"]);

  const unsup2 = detectUnsupportedSubstitutions(
    "I'm willing to experiment for the first time.",
    "I'm ready to experiment for the first time.",
    "I'm willing to experiment for the first time.",
  );
  assert.equal(unsup2.count, 0);

  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "torgo-bu-analyze-"));
  const trialsDir = path.join(tmpDir, "trials");
  fs.mkdirSync(trialsDir, { recursive: true });

  const gt = "I'm willing to experiment for the first time.";
  const asr = "I'm ready to experiment for the first time.";

  fs.writeFileSync(
    path.join(tmpDir, "0369-comparison.json"),
    JSON.stringify(
      {
        sampleId: "0369",
        speaker: "M05",
        groundTruth: gt,
        asrTranscript: asr,
        repetitionsConfigured: 3,
        trials: [],
      },
      null,
      2,
    ),
    "utf8",
  );

  const writeTrial = (
    rep: number,
    cond: "A" | "B",
    opts: {
      status?: "ok" | "error";
      requiresClarification?: boolean;
      suggestions?: Array<{ rank: number; text: string }> | null;
    },
  ) => {
    fs.writeFileSync(
      path.join(trialsDir, `0369-rep${rep}-${cond}.json`),
      JSON.stringify(
        {
          sampleId: "0369",
          speaker: "M05",
          groundTruth: gt,
          asrTranscript: asr,
          condition: cond,
          implementation: cond === "A" ? "baseline" : "updated",
          repetition: rep,
          pairOrder: "A->B",
          executionOrder: rep * 2,
          latencyMs: 400,
          status: opts.status ?? "ok",
          requiresClarification: opts.requiresClarification ?? false,
          suggestions: opts.suggestions === undefined ? [] : opts.suggestions,
          error:
            opts.status === "error"
              ? { httpStatus: 504, code: "GEMINI_TIMEOUT", message: "Timeout" }
              : null,
        },
        null,
        2,
      ),
      "utf8",
    );
  };

  // Rep 1: A has unsupported token ("trying") at Top-1 & GT at rank 2 -> Top1 exact=false, Top3 exact=true, Top1 WER=1/8=0.125, Best3 WER=0;
  //        B has GT at Top-1 -> Top1 exact=true, WER=0, unsupported=0
  writeTrial(1, "A", {
    suggestions: [
      { rank: 1, text: "I'm trying to experiment for the first time." },
      { rank: 2, text: gt },
    ],
  });
  writeTrial(1, "B", {
    suggestions: [{ rank: 1, text: gt }],
  });

  // Rep 2: A requests clarification with empty list; B returns GT at Top-1
  writeTrial(2, "A", { requiresClarification: true, suggestions: [] });
  writeTrial(2, "B", { suggestions: [{ rank: 1, text: gt }] });

  // Rep 3: A FAILS (excluded from rate denominators); B returns GT at Top-1
  writeTrial(3, "A", { status: "error", suggestions: null });
  writeTrial(3, "B", { suggestions: [{ rank: 1, text: gt }] });

  try {
    const { report } = analyzeBaselineVsUpdatedDirectory({
      inputDir: tmpDir,
      outputDir: tmpDir,
      sampleId: null,
      expectedReps: 3,
      writeFiles: false,
      help: false,
    });

    assert.equal(report.inventory.samplesAnalyzed, 1);
    assert.equal(report.inventory.successfulTrials, 5);
    assert.equal(report.inventory.failedTrials, 1);
    assert.equal(report.failedRequests.length, 1);

    // Condition A: 2 ok trials (rep1, rep2), 1 failed
    assert.equal(report.conditionA_baseline.successfulTrials, 2);
    assert.equal(report.conditionA_baseline.failedTrialsExcludedFromRates, 1);
    assert.equal(report.conditionA_baseline.trialLevel.top1ExactAccuracyPct, 0);
    assert.equal(report.conditionA_baseline.trialLevel.top3ExactCoveragePct, 50);
    assert.equal(report.conditionA_baseline.trialLevel.clarificationRatePct, 50);
    assert.equal(report.conditionA_baseline.trialLevel.emptyCandidateListRatePct, 50);
    assert.equal(report.conditionA_baseline.wer.meanTop1WER, 0.125);
    assert.equal(
      report.conditionA_baseline.wer.meanBestOfTop3WER_oracleUpperBound,
      0,
    );
    assert.equal(
      report.conditionA_baseline.trialLevel.unsupportedSubstitutions
        .trialsWithUnsupportedSubstitutions,
      1,
    );

    // Condition B: 3/3 exact at Top-1, 0 unsupported, 100% repeatability
    assert.equal(report.conditionB_updated.successfulTrials, 3);
    assert.equal(report.conditionB_updated.trialLevel.top1ExactAccuracyPct, 100);
    assert.equal(report.conditionB_updated.wer.meanTop1WER, 0);
    assert.equal(
      report.conditionB_updated.consistencyAcrossRepetitions.allRepsIdenticalTop1Pct,
      100,
    );

    // Paired comparison: rep1 is a non-clarification pair where B improved Top-1 and WER
    assert.equal(report.pairedRepetitionComparisons.completePairsEvaluated, 2);
    assert.equal(report.pairedRepetitionComparisons.incompletePairsExcluded, 1);
    assert.equal(report.pairedRepetitionComparisons.top1.improved, 1);
    assert.equal(report.pairedRepetitionComparisons.wer.top1.improved, 1);
    assert.equal(
      report.pairedRepetitionComparisons.unsupportedSubstitutions.improved,
      1,
    );
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});

test("5. Original TORGO pilot files and repeatability scripts remain preserved untouched", () => {
  const pilotSummary = JSON.parse(
    fs.readFileSync(DEFAULT_PILOT_SUMMARY_PATH, "utf8"),
  ) as unknown[];
  assert.equal(pilotSummary.length, 32);
  assert.ok(
    fs.existsSync(path.join(ROOT, "evaluation", "results", "0032-ab-result.json")),
  );
  assert.ok(
    fs.existsSync(
      path.join(ROOT, "evaluation", "run-torgo-repeatability.mjs"),
    ),
  );
  assert.ok(
    fs.existsSync(
      path.join(ROOT, "evaluation", "analyze-torgo-repeatability.mjs"),
    ),
  );
});
