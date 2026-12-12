import test from "node:test";
import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import fs from "node:fs";
import http from "node:http";
import type { AddressInfo } from "node:net";
import os from "node:os";
import path from "node:path";

const ROOT = process.cwd();
const RUNNER_PATH = path.join(ROOT, "evaluation", "run-torgo-repeatability.mjs");
const ANALYZER_PATH = path.join(
  ROOT,
  "evaluation",
  "analyze-torgo-repeatability.mjs",
);

function startMockSuggestionsServer(
  handler: (
    url: string,
    body: Record<string, unknown> | null,
    callIndex: number,
  ) => { status: number; json: unknown },
): Promise<{
  baseUrl: string;
  calls: Array<{ url: string; body: Record<string, unknown> | null }>;
  close: () => Promise<void>;
}> {
  return new Promise((resolve, reject) => {
    const calls: Array<{ url: string; body: Record<string, unknown> | null }> =
      [];

    const server = http.createServer((req, res) => {
      const url = req.url || "/";
      if (req.method === "GET" && url === "/api/health") {
        res.writeHead(200, { "Content-Type": "application/json" });
        res.end(JSON.stringify({ ok: true }));
        return;
      }

      const chunks: Buffer[] = [];
      req.on("data", (chunk) => chunks.push(Buffer.from(chunk)));
      req.on("end", () => {
        const raw = Buffer.concat(chunks).toString("utf8");
        const parsed = raw ? (JSON.parse(raw) as Record<string, unknown>) : null;
        const callIndex = calls.length;
        calls.push({ url, body: parsed });

        const outcome = handler(url, parsed, callIndex);
        res.writeHead(outcome.status, { "Content-Type": "application/json" });
        res.end(JSON.stringify(outcome.json));
      });
    });

    server.on("error", reject);
    server.listen(0, "127.0.0.1", () => {
      const addr = server.address() as AddressInfo;
      resolve({
        baseUrl: `http://127.0.0.1:${addr.port}`,
        calls,
        close: () =>
          new Promise<void>((resClose, rejClose) =>
            server.close((err) => (err ? rejClose(err) : resClose())),
          ),
      });
    });
  });
}

function runNodeScript(
  scriptPath: string,
  args: string[],
): Promise<{ status: number | null; stdout: string; stderr: string }> {
  return new Promise((resolve, reject) => {
    const child = spawn(process.execPath, [scriptPath, ...args], {
      cwd: ROOT,
      stdio: ["ignore", "pipe", "pipe"],
    });
    let stdout = "";
    let stderr = "";
    child.stdout.on("data", (d) => {
      stdout += d.toString("utf8");
    });
    child.stderr.on("data", (d) => {
      stderr += d.toString("utf8");
    });
    child.on("error", reject);
    child.on("close", (status) => {
      resolve({ status, stdout, stderr });
    });
  });
}

test("runner enforces target flag, excludes failed pilot samples, preserves strict A/B parity, and resumes with retry-failed control", async () => {
  const missingTarget = await runNodeScript(RUNNER_PATH, []);
  assert.notEqual(missingTarget.status, 0);

  const failedPilotSample = await runNodeScript(RUNNER_PATH, [
    "--sample-id",
    "0075",
    "--dry-run",
  ]);
  assert.notEqual(failedPilotSample.status, 0);
  assert.match(failedPilotSample.stderr, /failed in the pilot run|not found/i);

  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "torgo-rep-runner-"));
  let failFirstB = true;

  const mock = await startMockSuggestionsServer((url, body) => {
    assert.equal(url, "/api/suggestions");
    const hasPhonetic = Boolean(body?.phoneticEvidence);

    if (hasPhonetic && failFirstB) {
      failFirstB = false;
      return {
        status: 500,
        json: { error: "Temporary timeout", code: "GEMINI_TIMEOUT" },
      };
    }

    return {
      status: 200,
      json: {
        mode: "reconstruct",
        opportunity: { shouldSuggest: true, reason: "test" },
        context: {
          currentTopic: "test",
          summaryLine: "test",
          discussionPoints: [],
        },
        suggestions: hasPhonetic
          ? [
              {
                id: "t:1",
                rank: 1,
                text: "She had your dark suit in greasy wash water all year.",
                intentLabel: "Suggested reconstruction",
                candidateKind: "reconstruction",
                relevanceScore: 0.95,
              },
            ]
          : [
              {
                id: "t:1",
                rank: 1,
                text: "She had a good crew and we worked all year.",
                intentLabel: "Suggested reconstruction",
                candidateKind: "reconstruction",
                relevanceScore: 0.9,
              },
            ],
        uncertaintyLevel: "uncertain",
        requiresClarification: false,
      },
    };
  });

  try {
    // Pass 1: 6 planned requests; 1 condition B fails intentionally
    const run1 = await runNodeScript(RUNNER_PATH, [
      "--sample-id",
      "0032",
      "--repetitions",
      "3",
      "--delay-ms",
      "0",
      "--seed",
      "7",
      "--base-url",
      mock.baseUrl,
      "--output-dir",
      tmpDir,
    ]);
    assert.equal(run1.status, 0, run1.stderr);
    assert.equal(mock.calls.length, 6);

    // Check strict A/B parity across calls
    const callA = mock.calls.find((c) => !c.body?.phoneticEvidence)?.body;
    const callB = mock.calls.find((c) => Boolean(c.body?.phoneticEvidence))?.body;
    assert.ok(callA && callB);
    const { phoneticEvidence, ...callBWithoutIpa } = callB;
    assert.ok(phoneticEvidence);
    assert.deepEqual(callA, callBWithoutIpa);

    // Check immediate persistence
    const manifestPath = path.join(tmpDir, "0032-repeatability.json");
    assert.ok(fs.existsSync(manifestPath));
    const manifest1 = JSON.parse(fs.readFileSync(manifestPath, "utf8"));
    assert.equal(manifest1.completedOkTrials, 5);
    assert.equal(manifest1.failedTrials, 1);

    // Pass 2: Resume WITHOUT --retry-failed -> skips both 5 ok and 1 failed (0 new calls)
    const run2 = await runNodeScript(RUNNER_PATH, [
      "--sample-id",
      "0032",
      "--repetitions",
      "3",
      "--delay-ms",
      "0",
      "--base-url",
      mock.baseUrl,
      "--output-dir",
      tmpDir,
    ]);
    assert.equal(run2.status, 0, run2.stderr);
    assert.equal(mock.calls.length, 6);

    // Pass 3: Resume WITH --retry-failed -> retries only the 1 failed trial
    const run3 = await runNodeScript(RUNNER_PATH, [
      "--sample-id",
      "0032",
      "--repetitions",
      "3",
      "--delay-ms",
      "0",
      "--retry-failed",
      "--base-url",
      mock.baseUrl,
      "--output-dir",
      tmpDir,
    ]);
    assert.equal(run3.status, 0, run3.stderr);
    assert.equal(mock.calls.length, 7);

    const manifest3 = JSON.parse(fs.readFileSync(manifestPath, "utf8"));
    assert.equal(manifest3.completedOkTrials, 6);
    assert.equal(manifest3.failedTrials, 0);
  } finally {
    await mock.close();
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});

test("analyzer excludes failed requests from accuracy/empty denominators, avoids contraction expansion, and computes consistency & paired A/B deltas", async () => {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "torgo-rep-analyze-"));
  const trialsDir = path.join(tmpDir, "trials");
  fs.mkdirSync(trialsDir, { recursive: true });

  const makeTrial = (
    sampleId: string,
    groundTruth: string,
    rep: number,
    cond: "A" | "B",
    opts: {
      status?: "ok" | "error";
      suggestions?: Array<{ rank: number; text: string }> | null;
      error?: { httpStatus: number; code: string; message: string } | null;
    },
  ) => {
    const trial = {
      sampleId,
      speaker: "F01",
      groundTruth,
      asrTranscript: "asr placeholder",
      condition: cond,
      repetition: rep,
      pairOrder: "A->B",
      executionOrder: rep * 2,
      latencyMs: 500,
      status: opts.status ?? "ok",
      suggestions:
        opts.suggestions === undefined ? [] : opts.suggestions,
      error: opts.error ?? null,
    };
    fs.writeFileSync(
      path.join(trialsDir, `${sampleId}-rep${rep}-${cond}.json`),
      JSON.stringify(trial, null, 2),
      "utf8",
    );
  };

  // Sample S1: GT = "I don't know."
  // Rep 1: A returns "I do not know." (must NOT match without contraction expansion!), B returns "I don't know!" (exact match!)
  makeTrial("S1", "I don't know.", 1, "A", {
    suggestions: [{ rank: 1, text: "I do not know." }],
  });
  makeTrial("S1", "I don't know.", 1, "B", {
    suggestions: [{ rank: 1, text: "I don't know!" }],
  });

  // Rep 2: A returns empty candidate list (ok), B returns GT at rank 2 (Top3=true, Top1=false)
  makeTrial("S1", "I don't know.", 2, "A", {
    suggestions: [],
  });
  makeTrial("S1", "I don't know.", 2, "B", {
    suggestions: [
      { rank: 1, text: "Wrong guess" },
      { rank: 2, text: "i don't know" },
    ],
  });

  // Rep 3: A FAILS (must be excluded from accuracy and empty-candidate denominators!), B returns "I don't know."
  makeTrial("S1", "I don't know.", 3, "A", {
    status: "error",
    suggestions: null,
    error: { httpStatus: 500, code: "GEMINI_TIMEOUT", message: "Timed out" },
  });
  makeTrial("S1", "I don't know.", 3, "B", {
    suggestions: [{ rank: 1, text: "I don't know" }],
  });

  try {
    const res = await runNodeScript(ANALYZER_PATH, [
      "--input-dir",
      tmpDir,
      "--expected-reps",
      "3",
    ]);
    assert.equal(res.status, 0, res.stderr);

    const analysisFile = fs
      .readdirSync(tmpDir)
      .find((f) => f.startsWith("repeatability-analysis-") && f.endsWith(".json"));
    assert.ok(analysisFile);

    const report = JSON.parse(
      fs.readFileSync(path.join(tmpDir, analysisFile), "utf8"),
    );

    assert.equal(report.inventory.samplesAnalyzed, 1);
    assert.equal(report.inventory.totalTrialsRecorded, 6);
    assert.equal(report.inventory.successfulTrials, 5);
    assert.equal(report.inventory.failedTrials, 1);
    assert.equal(report.inventory.missingExpectedTrials, 0);

    // Condition A has 2 successful trials (rep1="I do not know." WER=2/3=0.6667, rep2=[] WER=null), 1 failed (rep3)
    assert.equal(report.conditionA.successfulTrials, 2);
    assert.equal(report.conditionA.failedTrialsExcludedFromRates, 1);
    assert.equal(report.conditionA.trialLevel.top1ExactCorrect, 0);
    assert.equal(report.conditionA.trialLevel.top1ExactAccuracyPct, 0);
    assert.equal(report.conditionA.trialLevel.emptyCandidateListsCount, 1);
    // 1 empty / 2 ok trials = 50%, NOT 2/3!
    assert.equal(report.conditionA.trialLevel.emptyCandidateListRatePct, 50);
    assert.equal(report.conditionA.trialLevel.clarificationCount, 0);
    assert.equal(report.conditionA.trialLevel.clarificationRatePct, 0);
    assert.equal(report.conditionA.wer.trialsWithCandidates, 1);
    assert.equal(report.conditionA.wer.meanTop1WER, 0.6667);
    assert.equal(report.conditionA.wer.meanBestOfTop3WER, 0.6667);

    // Condition B has 3 successful trials:
    // rep1: Top1="I don't know!" (WER=0), rep2: Top1="Wrong guess" (WER=1.0), rank2="i don't know" (best3WER=0), rep3: Top1="I don't know" (WER=0)
    assert.equal(report.conditionB.successfulTrials, 3);
    assert.equal(report.conditionB.trialLevel.top1ExactCorrect, 2);
    assert.equal(report.conditionB.trialLevel.top1ExactAccuracyPct, 66.67);
    assert.equal(report.conditionB.trialLevel.top3ExactCovered, 3);
    assert.equal(report.conditionB.trialLevel.top3ExactCoveragePct, 100);
    assert.equal(report.conditionB.trialLevel.emptyCandidateListsCount, 0);
    assert.equal(report.conditionB.wer.trialsWithCandidates, 3);
    assert.equal(report.conditionB.wer.meanTop1WER, 0.3333);
    assert.equal(report.conditionB.wer.meanBestOfTop3WER, 0);

    // Paired A/B comparisons: only rep 1 and rep 2 are complete pairs (rep 3 A failed)
    assert.equal(report.pairedRepetitionComparisons.expectedPairsTotal, 3);
    assert.equal(report.pairedRepetitionComparisons.completePairsEvaluated, 2);
    assert.equal(report.pairedRepetitionComparisons.incompletePairsExcluded, 1);
    assert.equal(report.pairedRepetitionComparisons.incompleteBreakdown.failedOnly, 1);
    assert.equal(report.pairedRepetitionComparisons.incompleteBreakdown.missingOnly, 0);
    assert.equal(report.pairedRepetitionComparisons.top1.improved, 1); // rep 1
    assert.equal(report.pairedRepetitionComparisons.top1.bothIncorrect, 1); // rep 2
    assert.equal(report.pairedRepetitionComparisons.top3.improved, 2); // rep 1 & rep 2
    assert.equal(report.pairedRepetitionComparisons.top3.netGain, 2);
    // Paired WER: rep 2 has empty A candidates so only rep 1 has both A and B candidates
    assert.equal(report.pairedRepetitionComparisons.wer.pairsWithCandidatesEvaluated, 1);
    assert.equal(report.pairedRepetitionComparisons.wer.pairsMissingCandidatesExcluded, 1);
    assert.equal(report.pairedRepetitionComparisons.wer.top1.improved, 1);
    assert.equal(report.pairedRepetitionComparisons.wer.top1.regressed, 0);
    assert.equal(report.pairedRepetitionComparisons.wer.bestOfTop3.improved, 1);
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});

test("analyzer tracks clarification metrics separately from reconstructions/empty arrays and uses per-sample configured repetitions distinguishing missing vs failed trials", async () => {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "torgo-rep-clarif-"));
  const trialsDir = path.join(tmpDir, "trials");
  fs.mkdirSync(trialsDir, { recursive: true });

  const writeManifest = (
    sampleId: string,
    groundTruth: string,
    repetitionsConfigured: number,
  ) => {
    fs.writeFileSync(
      path.join(tmpDir, `${sampleId}-repeatability.json`),
      JSON.stringify(
        {
          sampleId,
          speaker: "M01",
          groundTruth,
          asrTranscript: "asr",
          repetitionsConfigured,
          trials: [],
        },
        null,
        2,
      ),
      "utf8",
    );
  };

  const makeTrial = (
    sampleId: string,
    groundTruth: string,
    rep: number,
    cond: "A" | "B",
    opts: {
      status?: "ok" | "error";
      requiresClarification?: boolean;
      suggestions?: Array<{ rank: number; text: string }> | null;
      error?: { httpStatus: number; code: string; message: string } | null;
    },
  ) => {
    const trial = {
      sampleId,
      speaker: "M01",
      groundTruth,
      asrTranscript: "asr",
      condition: cond,
      repetition: rep,
      pairOrder: "A->B",
      executionOrder: rep * 2,
      latencyMs: 300,
      status: opts.status ?? "ok",
      requiresClarification: opts.requiresClarification ?? false,
      suggestions: opts.suggestions === undefined ? [] : opts.suggestions,
      error: opts.error ?? null,
    };
    fs.writeFileSync(
      path.join(trialsDir, `${sampleId}-rep${rep}-${cond}.json`),
      JSON.stringify(trial, null, 2),
      "utf8",
    );
  };

  // Sample S1 configured with 4 repetitions (NOT default 3!)
  // GT has 4 words: "open the door please"
  const gt1 = "open the door please";
  writeManifest("S1", gt1, 4);

  // Rep 1: A = exact (WER 0), B = 2/4 WER ("open a window please" -> 2 edits / 4 words = 0.5) => WER regression
  makeTrial("S1", gt1, 1, "A", {
    suggestions: [{ rank: 1, text: "open the door please" }],
  });
  makeTrial("S1", gt1, 1, "B", {
    suggestions: [{ rank: 1, text: "open a window please" }],
  });

  // Rep 2: A = requiresClarification:true with [] (must NOT count as incorrect or successful; empty list counted separately),
  //        B = 1/4 WER at rank 1 ("open the door now") & 0/4 WER at rank 2 ("open the door please")
  makeTrial("S1", gt1, 2, "A", {
    requiresClarification: true,
    suggestions: [],
  });
  makeTrial("S1", gt1, 2, "B", {
    suggestions: [
      { rank: 1, text: "open the door now" },
      { rank: 2, text: "open the door please" },
    ],
  });

  // Rep 3: A = empty array WITHOUT requiresClarification (empty without clarification, inexact),
  //        B = requiresClarification:true WITH candidate ("open the door" WER=1/4=0.25) -> clarification requested, NOT incorrect or exact
  makeTrial("S1", gt1, 3, "A", {
    requiresClarification: false,
    suggestions: [],
  });
  makeTrial("S1", gt1, 3, "B", {
    requiresClarification: true,
    suggestions: [{ rank: 1, text: "open the door" }],
  });

  // Rep 4: A succeeds ("open the door today" -> 1/4=0.25 WER), B is MISSING (not written at all)
  makeTrial("S1", gt1, 4, "A", {
    suggestions: [{ rank: 1, text: "open the door today" }],
  });

  // Sample S2 configured with 1 repetition (total expected pairs across S1+S2 = 4 + 1 = 5, NOT 2*3=6)
  // Rep 1: A fails (recorded error), B succeeds
  const gt2 = "help me";
  writeManifest("S2", gt2, 1);
  makeTrial("S2", gt2, 1, "A", {
    status: "error",
    suggestions: null,
    error: { httpStatus: 500, code: "GEMINI_TIMEOUT", message: "Timeout" },
  });
  makeTrial("S2", gt2, 1, "B", {
    suggestions: [{ rank: 1, text: "help me" }],
  });

  try {
    const res = await runNodeScript(ANALYZER_PATH, [
      "--input-dir",
      tmpDir,
      "--expected-reps",
      "3",
    ]);
    assert.equal(res.status, 0, res.stderr);

    const analysisFile = fs
      .readdirSync(tmpDir)
      .find((f) => f.startsWith("repeatability-analysis-") && f.endsWith(".json"));
    assert.ok(analysisFile);

    const report = JSON.parse(
      fs.readFileSync(path.join(tmpDir, analysisFile), "utf8"),
    );

    // Inventory: 5 expected pairs -> 10 expected trials; 9 recorded (7 ok + 2? Wait: 8 ok + 1 failed = 9), 1 missing (S1 rep 4 B)
    assert.equal(report.inventory.samplesAnalyzed, 2);
    assert.equal(report.inventory.expectedTrialsTotal, 10);
    assert.equal(report.inventory.totalTrialsRecorded, 9);
    assert.equal(report.inventory.successfulTrials, 8);
    assert.equal(report.inventory.failedTrials, 1);
    assert.equal(report.inventory.missingExpectedTrials, 1);
    assert.equal(report.missingTrials.length, 1);
    assert.deepEqual(report.missingTrials[0], {
      sampleId: "S1",
      repetition: 4,
      condition: "B",
    });

    // Incomplete pair accounting uses sum(4 + 1) = 5 expected pairs
    assert.equal(report.pairedRepetitionComparisons.expectedPairsTotal, 5);
    assert.equal(report.pairedRepetitionComparisons.completePairsEvaluated, 3); // S1 reps 1,2,3
    assert.equal(report.pairedRepetitionComparisons.incompletePairsExcluded, 2); // S1 rep4 missing + S2 rep1 failed
    assert.deepEqual(report.pairedRepetitionComparisons.incompleteBreakdown, {
      failedOnly: 1,
      missingOnly: 1,
      failedAndMissing: 0,
    });

    // Condition A: 4 ok trials (S1 reps 1,2,3,4), 1 failed (S2 rep 1)
    assert.equal(report.conditionA.successfulTrials, 4);
    assert.equal(report.conditionA.failedTrialsExcludedFromRates, 1);
    assert.equal(report.conditionA.trialLevel.clarificationCount, 1); // S1 rep 2
    assert.equal(report.conditionA.trialLevel.clarificationRatePct, 25); // 1/4
    assert.equal(report.conditionA.trialLevel.emptyCandidateListsCount, 2); // S1 rep 2 + rep 3
    assert.equal(report.conditionA.trialLevel.emptyCandidateListRatePct, 50); // 2/4
    assert.deepEqual(report.conditionA.trialLevel.outcomeBreakdown, {
      exactMatch: 1, // S1 rep 1
      inexactReconstruction: 1, // S1 rep 4
      clarificationRequested: 1, // S1 rep 2
      emptyWithoutClarification: 1, // S1 rep 3
    });
    // Condition A WER over the 2 trials with candidates (rep1=0, rep4=0.25 -> mean=0.125)
    assert.equal(report.conditionA.wer.trialsWithCandidates, 2);
    assert.equal(report.conditionA.wer.meanTop1WER, 0.125);
    assert.equal(report.conditionA.wer.meanBestOfTop3WER, 0.125);

    // Condition B: 4 ok trials (S1 reps 1,2,3 + S2 rep 1)
    assert.equal(report.conditionB.successfulTrials, 4);
    assert.equal(report.conditionB.trialLevel.clarificationCount, 1); // S1 rep 3
    assert.equal(report.conditionB.trialLevel.clarificationRatePct, 25); // 1/4
    assert.equal(report.conditionB.trialLevel.emptyCandidateListsCount, 0);
    assert.equal(report.conditionB.trialLevel.emptyCandidateListRatePct, 0);
    assert.deepEqual(report.conditionB.trialLevel.outcomeBreakdown, {
      exactMatch: 1, // S2 rep 1
      inexactReconstruction: 2, // S1 rep 1, S1 rep 2
      clarificationRequested: 1, // S1 rep 3
      emptyWithoutClarification: 0,
    });
    // Condition B WER over 4 trials with candidates:
    // Top1 WERs: [0.5, 0.25, 0.25, 0] -> mean = 0.25
    // Best3 WERs: [0.5, 0, 0.25, 0] -> mean = 0.1875
    assert.equal(report.conditionB.wer.trialsWithCandidates, 4);
    assert.equal(report.conditionB.wer.meanTop1WER, 0.25);
    assert.equal(report.conditionB.wer.meanBestOfTop3WER, 0.1875);

    // Paired exact-match must NOT classify clarification trials (S1 rep 2 A, S1 rep 3 B) as incorrect/successful
    assert.equal(report.pairedRepetitionComparisons.top1.clarificationInvolved, 2);
    assert.equal(report.pairedRepetitionComparisons.top1.bothIncorrect, 0);
    assert.equal(report.pairedRepetitionComparisons.top1.regressed, 1); // S1 rep 1

    // Paired WER: only S1 rep 1 has candidates in both A and B (A=0, B=0.5 -> regressed)
    assert.equal(report.pairedRepetitionComparisons.wer.pairsWithCandidatesEvaluated, 1);
    assert.equal(report.pairedRepetitionComparisons.wer.pairsMissingCandidatesExcluded, 2);
    assert.equal(report.pairedRepetitionComparisons.wer.top1.improved, 0);
    assert.equal(report.pairedRepetitionComparisons.wer.top1.regressed, 1);
    assert.equal(report.pairedRepetitionComparisons.wer.top1.meanDeltaWER, 0.5);
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});
