import fs from "node:fs";
import path from "node:path";

const ROOT = process.cwd();
const DEFAULT_BASE_URL = "http://localhost:3000";
const DEFAULT_PILOT_SUMMARY = path.join(
  ROOT,
  "evaluation",
  "results",
  "pilot-summary-2026-12-12T18-22-50-445Z.json",
);
const DEFAULT_OUTPUT_DIR = path.join(
  ROOT,
  "evaluation",
  "results",
  "repeatability",
);
const DEFAULT_REPETITIONS = 3;
const DEFAULT_DELAY_MS = 500;
const DEFAULT_REQUEST_TIMEOUT_MS = 25000;
const CONFIGURED_MODEL_INFO =
  "gemini-3.1-flash-lite (primary) / gemini-4-hydrogen (fallback; server-routed)";

function loadOptionalEnvFile() {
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

function parsePositiveInt(raw, flagName, minValue = 1) {
  const num = Number(raw);
  if (!Number.isInteger(num) || num < minValue) {
    throw new Error(`${flagName} must be an integer >= ${minValue}. Received: ${raw}`);
  }
  return num;
}

function printUsage() {
  console.log(`Usage:
  node evaluation/run-torgo-repeatability.mjs --sample-id <id> [options]
  node evaluation/run-torgo-repeatability.mjs --all [options]

Required target (choose exactly one):
  --sample-id <id>     Run repeatability only for the specified completed pilot sampleId (e.g. 0032)
  --all                Run repeatability for all 24 completed pilot recordings

Options:
  --repetitions <n>    Number of repetitions per condition (default: ${DEFAULT_REPETITIONS})
  --delay-ms <n>       Delay in ms between sequential API requests (default: ${DEFAULT_DELAY_MS})
  --timeout-ms <n>     HTTP timeout per request in ms (default: ${DEFAULT_REQUEST_TIMEOUT_MS})
  --retry-failed       Retry previously failed trials when resuming (default: skip failed)
  --dry-run            Print execution plan without calling APIs or writing result files
  --base-url <url>     NeuroTalk server base URL (default: ${DEFAULT_BASE_URL})
  --input <path>       Pilot summary JSON path
  --output-dir <path>  Repeatability results directory
  --seed <n>           Optional integer seed for deterministic A/B ordering
  --help               Show this help message
`);
}

function parseCliArgs(argv) {
  const opts = {
    sampleId: null,
    all: false,
    repetitions: DEFAULT_REPETITIONS,
    delayMs: DEFAULT_DELAY_MS,
    timeoutMs: DEFAULT_REQUEST_TIMEOUT_MS,
    retryFailed: false,
    dryRun: false,
    baseUrl: DEFAULT_BASE_URL,
    inputPath: DEFAULT_PILOT_SUMMARY,
    outputDir: DEFAULT_OUTPUT_DIR,
    seed: null,
    help: false,
  };

  for (let i = 0; i < argv.length; i += 1) {
    const arg = argv[i];
    if (arg === "--help" || arg === "-h") {
      opts.help = true;
    } else if (arg === "--all") {
      opts.all = true;
    } else if (arg === "--dry-run") {
      opts.dryRun = true;
    } else if (arg === "--retry-failed") {
      opts.retryFailed = true;
    } else if (arg === "--sample-id") {
      const val = argv[++i];
      if (!val || val.startsWith("-")) {
        throw new Error("--sample-id requires a value.");
      }
      opts.sampleId = val.trim();
    } else if (arg.startsWith("--sample-id=")) {
      opts.sampleId = arg.slice("--sample-id=".length).trim();
      if (!opts.sampleId) throw new Error("--sample-id requires a non-empty value.");
    } else if (arg === "--repetitions") {
      opts.repetitions = parsePositiveInt(argv[++i], "--repetitions", 1);
    } else if (arg.startsWith("--repetitions=")) {
      opts.repetitions = parsePositiveInt(
        arg.slice("--repetitions=".length),
        "--repetitions",
        1,
      );
    } else if (arg === "--delay-ms") {
      opts.delayMs = parsePositiveInt(argv[++i], "--delay-ms", 0);
    } else if (arg.startsWith("--delay-ms=")) {
      opts.delayMs = parsePositiveInt(
        arg.slice("--delay-ms=".length),
        "--delay-ms",
        0,
      );
    } else if (arg === "--timeout-ms") {
      opts.timeoutMs = parsePositiveInt(argv[++i], "--timeout-ms", 1000);
    } else if (arg.startsWith("--timeout-ms=")) {
      opts.timeoutMs = parsePositiveInt(
        arg.slice("--timeout-ms=".length),
        "--timeout-ms",
        1000,
      );
    } else if (arg === "--base-url") {
      const val = argv[++i];
      if (!val || val.startsWith("-")) throw new Error("--base-url requires a value.");
      opts.baseUrl = val.replace(/\/+$/, "");
    } else if (arg.startsWith("--base-url=")) {
      opts.baseUrl = arg.slice("--base-url=".length).replace(/\/+$/, "");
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

function createRng(seed) {
  if (seed === null) return () => Math.random();
  let state = (seed >>> 0) || 1;
  return () => {
    state = (1664525 * state + 1013904223) >>> 0;
    return state / 4294967296;
  };
}

function sleep(ms) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

function deriveFixedTurnKey(record, pilotIndex) {
  const existingCandId =
    record?.conditionA?.output?.suggestions?.[0]?.id ??
    record?.conditionB?.output?.suggestions?.[0]?.id;
  if (typeof existingCandId === "string" && existingCandId.includes(":cand:")) {
    return existingCandId.split(":cand:")[0];
  }
  return `torgo-${record.sampleId}-${pilotIndex + 1}`;
}

function loadPilotRecords(inputPath) {
  if (!fs.existsSync(inputPath)) {
    throw new Error(`Pilot summary file not found: ${inputPath}`);
  }

  const raw = JSON.parse(
    fs.readFileSync(inputPath, "utf8").replace(/^\uFEFF/, ""),
  );
  if (!Array.isArray(raw)) {
    throw new Error(`Expected array in pilot summary: ${inputPath}`);
  }

  const completed = [];
  const excludedFailed = [];

  for (let i = 0; i < raw.length; i += 1) {
    const item = raw[i];
    const hasError = Boolean(item?.error);
    const hasRequiredFields =
      typeof item?.sampleId === "string" &&
      item.sampleId.trim().length > 0 &&
      typeof item?.asrTranscript === "string" &&
      item.asrTranscript.trim().length > 0 &&
      typeof item?.phoneticEvidence?.ipaSequence === "string" &&
      item.phoneticEvidence.ipaSequence.trim().length > 0;

    if (hasError || !hasRequiredFields) {
      excludedFailed.push({
        pilotIndex: i,
        sampleId: item?.sampleId ?? null,
        wavPath: item?.wavPath ?? null,
        error: item?.error ?? "Missing saved ASR or phoneticEvidence fields",
      });
      continue;
    }

    completed.push({
      pilotIndex: i,
      sampleId: item.sampleId.trim(),
      wavPath: item.wavPath ?? null,
      speaker: item.speaker ?? null,
      isDysarthria: item.isDysarthria ?? null,
      gender: item.gender ?? null,
      durationMs: item.durationMs ?? item.phoneticEvidence.sampleDurationMs ?? null,
      groundTruth: String(item.groundTruth ?? "").trim(),
      asrTranscript: item.asrTranscript.trim(),
      phoneticEvidence: item.phoneticEvidence,
      fixedTurnKey: deriveFixedTurnKey(item, i),
      fixedTimestamp:
        typeof item.completedAt === "string" && item.completedAt.trim()
          ? item.completedAt.trim()
          : "2026-12-12T18:00:00.000Z",
    });
  }

  return {
    totalRows: raw.length,
    completed,
    excludedFailed,
  };
}

function getTrialFilePath(outputDir, sampleId, repetition, condition) {
  return path.join(
    outputDir,
    "trials",
    `${sampleId}-rep${repetition}-${condition}.json`,
  );
}

function getSampleManifestPath(outputDir, sampleId) {
  return path.join(outputDir, `${sampleId}-repeatability.json`);
}

function writeJsonAtomic(filePath, data) {
  fs.mkdirSync(path.dirname(filePath), { recursive: true });
  const tempPath = `${filePath}.${process.pid}.tmp`;
  fs.writeFileSync(tempPath, JSON.stringify(data, null, 2), "utf8");
  fs.renameSync(tempPath, filePath);
}

function loadExistingSampleTrials(outputDir, sampleId) {
  const trialsMap = new Map();

  const manifestPath = getSampleManifestPath(outputDir, sampleId);
  if (fs.existsSync(manifestPath)) {
    try {
      const manifest = JSON.parse(fs.readFileSync(manifestPath, "utf8"));
      if (Array.isArray(manifest?.trials)) {
        for (const t of manifest.trials) {
          if (t && (t.condition === "A" || t.condition === "B") && Number.isInteger(t.repetition)) {
            trialsMap.set(`${t.repetition}:${t.condition}`, t);
          }
        }
      }
    } catch {
      // Ignore corrupt manifest and rely on individual trial files.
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
        );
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

function buildConditionPayloads(sample) {
  const latestFinalUtterance = {
    turnKey: sample.fixedTurnKey,
    role: "user",
    text: sample.asrTranscript,
    timestamp: sample.fixedTimestamp,
    isFinal: true,
  };

  const commonPayload = {
    mode: "reconstruct",
    history: [],
    latestFinalUtterance,
    previousContextSummary: null,
    forceSuggest: true,
  };

  const payloadA = commonPayload;
  const payloadB = {
    ...commonPayload,
    phoneticEvidence: sample.phoneticEvidence,
  };

  // Strict A/B parity invariant check: IPA must be the sole difference.
  const { phoneticEvidence: _ignored, ...bWithoutIpa } = payloadB;
  if (JSON.stringify(payloadA) !== JSON.stringify(bWithoutIpa)) {
    throw new Error(
      `A/B parity check failed for sample ${sample.sampleId}: non-IPA payload mismatch.`,
    );
  }

  return { payloadA, payloadB };
}

function buildSampleManifest(sample, trialsMap, repetitions) {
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
    phoneticEvidence: sample.phoneticEvidence,
    repetitionsConfigured: repetitions,
    expectedTrials: repetitions * 2,
    completedOkTrials: okCount,
    failedTrials: errorCount,
    parityVerified: true,
    updatedAt: new Date().toISOString(),
    trials,
  };
}

async function callSuggestionsEndpoint(baseUrl, payload, timeoutMs) {
  const started = Date.now();
  const controller = new AbortController();
  const timer = setTimeout(
    () => controller.abort(new Error(`Client timeout after ${timeoutMs}ms`)),
    timeoutMs,
  );

  try {
    const response = await fetch(`${baseUrl}/api/suggestions`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
      signal: controller.signal,
    });

    const rawText = await response.text();
    let parsedBody = null;
    try {
      parsedBody = rawText ? JSON.parse(rawText) : null;
    } catch {
      parsedBody = null;
    }

    const latencyMs = Date.now() - started;

    if (!response.ok) {
      return {
        status: "error",
        latencyMs,
        output: null,
        suggestions: null,
        uncertaintyLevel: null,
        uncertaintyReason: null,
        requiresClarification: null,
        clarificationPrompt: null,
        error: {
          httpStatus: response.status,
          code: parsedBody?.code ?? "HTTP_ERROR",
          message:
            parsedBody?.error ??
            `Suggestions endpoint failed with HTTP ${response.status}`,
          rawBody: parsedBody ?? rawText.slice(0, 500),
        },
      };
    }

    if (!parsedBody || !Array.isArray(parsedBody.suggestions)) {
      return {
        status: "error",
        latencyMs,
        output: parsedBody,
        suggestions: null,
        uncertaintyLevel: null,
        uncertaintyReason: null,
        requiresClarification: null,
        clarificationPrompt: null,
        error: {
          httpStatus: response.status,
          code: "INVALID_RESPONSE_BODY",
          message: "Suggestions endpoint returned 200 OK without a suggestions array.",
          rawBody: parsedBody ?? rawText.slice(0, 500),
        },
      };
    }

    return {
      status: "ok",
      latencyMs,
      output: parsedBody,
      suggestions: parsedBody.suggestions,
      uncertaintyLevel: parsedBody.uncertaintyLevel ?? null,
      uncertaintyReason: parsedBody.uncertaintyReason ?? null,
      requiresClarification:
        typeof parsedBody.requiresClarification === "boolean"
          ? parsedBody.requiresClarification
          : null,
      clarificationPrompt: parsedBody.clarificationPrompt ?? null,
      error: null,
    };
  } catch (err) {
    const latencyMs = Date.now() - started;
    const isAbort = err?.name === "AbortError" || String(err?.message).includes("timeout");
    return {
      status: "error",
      latencyMs,
      output: null,
      suggestions: null,
      uncertaintyLevel: null,
      uncertaintyReason: null,
      requiresClarification: null,
      clarificationPrompt: null,
      error: {
        httpStatus: null,
        code: isAbort ? "CLIENT_TIMEOUT" : "NETWORK_ERROR",
        message: err instanceof Error ? err.message : String(err),
        rawBody: null,
      },
    };
  } finally {
    clearTimeout(timer);
  }
}

async function main() {
  const opts = parseCliArgs(process.argv.slice(2));
  if (opts.help) {
    printUsage();
    return;
  }

  if (opts.all && opts.sampleId) {
    throw new Error("Specify either --sample-id <id> OR --all, not both.");
  }
  if (!opts.all && !opts.sampleId) {
    printUsage();
    throw new Error("A target is required: pass --sample-id <id> or --all.");
  }

  loadOptionalEnvFile();

  const { totalRows, completed, excludedFailed } = loadPilotRecords(opts.inputPath);

  let selectedSamples;
  if (opts.sampleId) {
    const match = completed.find((item) => item.sampleId === opts.sampleId);
    if (!match) {
      const wasFailedPilot = excludedFailed.some((item) =>
        typeof item.wavPath === "string" &&
        path.basename(item.wavPath, path.extname(item.wavPath)) === opts.sampleId,
      );
      if (wasFailedPilot) {
        throw new Error(
          `Sample ${opts.sampleId} failed in the pilot run and is excluded from repeatability testing.`,
        );
      }
      throw new Error(
        `Sample ${opts.sampleId} not found among the ${completed.length} completed pilot recordings.`,
      );
    }
    selectedSamples = [match];
  } else {
    selectedSamples = completed;
  }

  const rng = createRng(opts.seed);
  const samplePlans = [];
  let totalPlannedRequests = 0;
  let totalSkippedCompleted = 0;
  let totalSkippedFailed = 0;

  for (const sample of selectedSamples) {
    const existingTrials = loadExistingSampleTrials(opts.outputDir, sample.sampleId);
    const { payloadA, payloadB } = buildConditionPayloads(sample);
    const repSteps = [];

    for (let rep = 1; rep <= opts.repetitions; rep += 1) {
      const order = rng() < 0.5 ? ["A", "B"] : ["B", "A"];
      const pairOrder = `${order[0]}->${order[1]}`;

      for (const condition of order) {
        const key = `${rep}:${condition}`;
        const existing = existingTrials.get(key);

        if (existing?.status === "ok") {
          totalSkippedCompleted += 1;
          continue;
        }
        if (existing?.status === "error" && !opts.retryFailed) {
          totalSkippedFailed += 1;
          continue;
        }

        totalPlannedRequests += 1;
        repSteps.push({
          repetition: rep,
          condition,
          pairOrder,
          payload: condition === "A" ? payloadA : payloadB,
          retryingFailed: existing?.status === "error",
        });
      }
    }

    samplePlans.push({
      sample,
      existingTrials,
      repSteps,
    });
  }

  console.log("\n=== TORGO A/B REPEATABILITY PLAN ===");
  console.log(`Source pilot summary:   ${opts.inputPath}`);
  console.log(`Pilot rows loaded:      ${totalRows} (${completed.length} completed, ${excludedFailed.length} failed excluded)`);
  console.log(`Selected recordings:    ${selectedSamples.length} [${selectedSamples.map((s) => s.sampleId).join(", ")}]`);
  console.log(`Repetitions/condition:  ${opts.repetitions} (${opts.repetitions * 2} trials/recording)`);
  console.log(`Retry failed trials:    ${opts.retryFailed}`);
  console.log(`Sequential delay:       ${opts.delayMs} ms`);
  console.log(`Target server:          ${opts.baseUrl}/api/suggestions`);
  console.log(`Output directory:       ${opts.outputDir}`);
  console.log(`Reuse mode:             Saved ASR + saved IPA + saved context (no AssemblyAI, no Wav2Vec2, no WAV loading)`);
  console.log(`Skipped (already ok):   ${totalSkippedCompleted}`);
  console.log(`Skipped (prev error):   ${totalSkippedFailed}`);
  console.log(`Planned API requests:   ${totalPlannedRequests}`);

  if (opts.dryRun) {
    console.log("\n[DRY RUN] Planned execution order (no HTTP calls made, no files written):");
    for (const plan of samplePlans) {
      console.log(`- Sample ${plan.sample.sampleId} (${plan.sample.speaker ?? "unknown"}): ${plan.repSteps.length} request(s)`);
      for (const step of plan.repSteps) {
        console.log(
          `    rep=${step.repetition} cond=${step.condition} pairOrder=${step.pairOrder}${step.retryingFailed ? " [RETRY]" : ""}`,
        );
      }
    }
    return;
  }

  if (totalPlannedRequests === 0) {
    console.log("\nAll requested trials are already recorded (or skipped due to prior failure without --retry-failed). Nothing to execute.");
    return;
  }

  const health = await fetch(`${opts.baseUrl}/api/health`).catch((err) => {
    throw new Error(`Cannot reach NeuroTalk server at ${opts.baseUrl}: ${err?.message ?? err}`);
  });
  if (!health.ok) {
    throw new Error(`NeuroTalk server health check failed (${health.status}) at ${opts.baseUrl}/api/health`);
  }

  fs.mkdirSync(path.join(opts.outputDir, "trials"), { recursive: true });

  let executed = 0;
  let succeeded = 0;
  let failed = 0;

  for (const plan of samplePlans) {
    const { sample, existingTrials, repSteps } = plan;
    if (repSteps.length === 0) continue;

    console.log(`\n--- Sample ${sample.sampleId} (${sample.speaker ?? "unknown"}) | ${repSteps.length} pending trial(s) ---`);
    console.log(`Ground truth: ${sample.groundTruth}`);
    console.log(`Saved ASR:    ${sample.asrTranscript}`);
    console.log(`Saved IPA:    ${sample.phoneticEvidence.ipaSequence}`);

    for (const step of repSteps) {
      if (executed > 0 && opts.delayMs > 0) {
        await sleep(opts.delayMs);
      }

      executed += 1;
      const outcome = await callSuggestionsEndpoint(
        opts.baseUrl,
        step.payload,
        opts.timeoutMs,
      );

      const trialRecord = {
        sampleId: sample.sampleId,
        speaker: sample.speaker,
        isDysarthria: sample.isDysarthria,
        gender: sample.gender,
        durationMs: sample.durationMs,
        groundTruth: sample.groundTruth,
        asrTranscript: sample.asrTranscript,
        phoneticEvidence: sample.phoneticEvidence,
        condition: step.condition,
        repetition: step.repetition,
        executionOrder: executed,
        pairOrder: step.pairOrder,
        model: CONFIGURED_MODEL_INFO,
        latencyMs: outcome.latencyMs,
        status: outcome.status,
        suggestions: outcome.suggestions,
        uncertaintyLevel: outcome.uncertaintyLevel,
        uncertaintyReason: outcome.uncertaintyReason,
        requiresClarification: outcome.requiresClarification,
        clarificationPrompt: outcome.clarificationPrompt,
        output: outcome.output,
        error: outcome.error,
        requestPayload: step.payload,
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
      );
      writeJsonAtomic(
        getSampleManifestPath(opts.outputDir, sample.sampleId),
        manifest,
      );

      if (outcome.status === "ok") {
        succeeded += 1;
        const top1 = outcome.suggestions?.[0]?.text ?? "<empty>";
        console.log(
          `[${executed}/${totalPlannedRequests}] ${sample.sampleId} rep=${step.repetition} cond=${step.condition} (${step.pairOrder}) OK ${outcome.latencyMs}ms -> Top1: ${top1}`,
        );
      } else {
        failed += 1;
        console.error(
          `[${executed}/${totalPlannedRequests}] ${sample.sampleId} rep=${step.repetition} cond=${step.condition} (${step.pairOrder}) ERROR (${outcome.error?.code}) ${outcome.latencyMs}ms: ${outcome.error?.message}`,
        );
      }
    }
  }

  console.log("\n=== REPEATABILITY RUN COMPLETE ===");
  console.log(`Executed requests: ${executed}`);
  console.log(`Succeeded:         ${succeeded}`);
  console.log(`Failed:            ${failed}`);
  console.log(`Results saved in:  ${opts.outputDir}`);
}

main().catch((err) => {
  console.error("\nFATAL:", err?.stack ?? err);
  process.exitCode = 1;
});
