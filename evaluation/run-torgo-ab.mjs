import fs from "node:fs";
import path from "node:path";
import { pathToFileURL } from "node:url";

const ROOT = process.cwd();
const BASE_URL = "http://localhost:3000";
const SAMPLE_FILE = path.join(ROOT, "evaluation", "selected_samples.json");
const OUTPUT_DIR = path.join(ROOT, "evaluation", "results");

fs.mkdirSync(OUTPUT_DIR, { recursive: true });

function loadEnvFile() {
  const envPath = path.join(ROOT, ".env");
  if (!fs.existsSync(envPath)) throw new Error(".env file not found.");

  const content = fs.readFileSync(envPath, "utf8").replace(/^\uFEFF/, "");
  for (const line of content.split(/\r?\n/)) {
    const match = line.match(/^\s*([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*?)\s*$/);
    if (!match || process.env[match[1]]) continue;

    let value = match[2];
    if (
      (value.startsWith('"') && value.endsWith('"')) ||
      (value.startsWith("'") && value.endsWith("'"))
    ) value = value.slice(1, -1);

    process.env[match[1]] = value;
  }
}

function parseWav(buffer) {
  if (buffer.toString("ascii", 0, 4) !== "RIFF" ||
      buffer.toString("ascii", 8, 12) !== "WAVE") {
    throw new Error("Invalid WAV file.");
  }

  let offset = 12;
  let format = null;
  let data = null;

  while (offset + 8 <= buffer.length) {
    const id = buffer.toString("ascii", offset, offset + 4);
    const size = buffer.readUInt32LE(offset + 4);
    const start = offset + 8;
    const end = start + size;

    if (end > buffer.length) throw new Error("Corrupt WAV chunk.");

    if (id === "fmt ") {
      format = {
        audioFormat: buffer.readUInt16LE(start),
        channels: buffer.readUInt16LE(start + 2),
        sampleRate: buffer.readUInt32LE(start + 4),
        bitsPerSample: buffer.readUInt16LE(start + 14),
      };
    }

    if (id === "data") data = buffer.subarray(start, end);

    offset = end + (size % 2);
  }

  if (!format || !data) throw new Error("WAV format or data chunk missing.");

  if (
    format.audioFormat !== 1 ||
    format.channels !== 1 ||
    format.sampleRate !== 16000 ||
    format.bitsPerSample !== 16
  ) {
    throw new Error(
      `Unexpected WAV format: ${JSON.stringify(format)}. Expected mono 16kHz PCM16.`
    );
  }

  return { pcm: data, format };
}

const sleep = ms => new Promise(resolve => setTimeout(resolve, ms));

async function getStreamingToken() {
  const response = await fetch(`${BASE_URL}/api/streaming-token`, {
    method: "POST",
  });

  const body = await response.json().catch(() => ({}));

  if (!response.ok || !body.token) {
    throw new Error(
      `Streaming token request failed (${response.status}): ${JSON.stringify(body)}`
    );
  }

  return body.token;
}

async function transcribeWithAssemblyAI(pcm, StreamingTranscriber) {
  const token = await getStreamingToken();

  const transcriber = new StreamingTranscriber({
    token,
    sampleRate: 16000,
    encoding: "pcm_s16le",
    speechModel: "assemblyai-stt-3-7-realtime",
    languageCodes: ["en"],
    connectTimeout: 8000,
  });

  let finalTurn = null;
  let streamError = null;
  let resolveFinal;

  const finalPromise = new Promise(resolve => {
    resolveFinal = resolve;
  });

  transcriber.on("turn", turn => {
    if (turn?.end_of_turn && turn?.transcript?.trim()) {
      finalTurn = turn;
      resolveFinal(turn);
    }
  });

  transcriber.on("error", error => {
    streamError = error;
    resolveFinal(null);
  });

  await transcriber.connect();

  // Replay at approximately real-time speed using 100ms PCM chunks.
  const chunkBytes = 16000 * 2 / 10;

  for (let offset = 0; offset < pcm.length; offset += chunkBytes) {
    if (streamError) throw streamError;

    const chunk = pcm.subarray(
      offset,
      Math.min(offset + chunkBytes, pcm.length)
    );

    transcriber.sendAudio(chunk);
    await sleep(100);
  }

  // Send 2 seconds of trailing silence as valid 100 ms audio packets.
  const silenceChunk = Buffer.alloc(16000 * 2 / 10);

  for (let i = 0; i < 20; i++) {
    transcriber.sendAudio(silenceChunk);
    await sleep(100);
  }

  const timeout = new Promise(resolve => {
    setTimeout(() => resolve(null), 15000);
  });

  const result = await Promise.race([finalPromise, timeout]);

  try {
    if (typeof transcriber.close === "function") {
      await transcriber.close();
    }
  } catch {}

  if (streamError) throw streamError;
  if (!result || !finalTurn) {
    throw new Error("AssemblyAI did not return a finalized transcript within 15 seconds.");
  }

  return {
    text: finalTurn.transcript.trim(),
    turnEvent: finalTurn,
  };
}

async function getPhoneticEvidence(pcm, turnKey, durationMs) {
  if (durationMs > 15000) {
    throw new Error(`Recording is ${durationMs}ms; phoneme endpoint limit is 15000ms.`);
  }

  const response = await fetch(`${BASE_URL}/api/phonemes`, {
    method: "POST",
    headers: {
      "Content-Type": "application/octet-stream",
      "X-Turn-Key": turnKey,
      "X-Utterance-Ids": turnKey,
      "X-Audio-Sample-Rate": "16000",
      "X-Audio-Truncated": "false",
    },
    body: pcm,
  });

  const body = await response.json().catch(() => ({}));

  if (!response.ok || !body.phoneticEvidence) {
    throw new Error(
      `Phoneme endpoint failed (${response.status}): ${JSON.stringify(body)}`
    );
  }

  return {
    evidence: body.phoneticEvidence,
    inferenceMs: body.inferenceMs,
  };
}

async function getSuggestions(payload) {
  const started = Date.now();

  const response = await fetch(`${BASE_URL}/api/suggestions`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });

  const body = await response.json().catch(() => ({}));

  if (!response.ok) {
    throw new Error(
      `Suggestions endpoint failed (${response.status}): ${JSON.stringify(body)}`
    );
  }

  return {
    response: body,
    latencyMs: Date.now() - started,
  };
}

function getGroundTruth(row) {
  return String(row.GroundTruth ?? "").trim();
}

function getAudioPath(row) {
  const candidate = String(row.WavPath ?? "").trim();
  if (!candidate) throw new Error("Manifest row has no Wav_path.");
  return candidate;
}

async function runSample(row, index, StreamingTranscriber) {
  const wavPath = getAudioPath(row);
  if (!fs.existsSync(wavPath)) throw new Error(`WAV not found: ${wavPath}`);

  const wavBuffer = fs.readFileSync(wavPath);
  const { pcm } = parseWav(wavBuffer);
  const durationMs = Math.round(pcm.length / (16000 * 2) * 1000);

  if (durationMs > 15000) {
    throw new Error(`Recording exceeds the phoneme endpoint's 15-second limit (${durationMs}ms).`);
  }

  const id = path.basename(wavPath, path.extname(wavPath));
  const turnKey = `torgo-${id}-${index + 1}`;
  const groundTruth = getGroundTruth(row);

  console.log(`\n[${index + 1}] ${id}`);
  console.log(`Duration: ${durationMs}ms`);
  console.log("Running AssemblyAI transcription...");

  const asr = await transcribeWithAssemblyAI(pcm, StreamingTranscriber);
  console.log(`ASR: ${asr.text}`);

  const latestFinalUtterance = {
    turnKey,
    role: "user",
    text: asr.text,
    timestamp: new Date().toISOString(),
    isFinal: true,
  };

  // Both conditions receive exactly the same transcript and context.
  const commonPayload = {
    mode: "reconstruct",
    history: [],
    latestFinalUtterance,
    previousContextSummary: null,
    forceSuggest: true,
  };

  console.log("Running A: without IPA...");
  const A = await getSuggestions(commonPayload);

  console.log("Running phoneme analysis...");
  const phonemes = await getPhoneticEvidence(pcm, turnKey, durationMs);

  console.log(`IPA: ${phonemes.evidence.ipaSequence}`);

  console.log("Running B: with IPA...");
  const B = await getSuggestions({
    ...commonPayload,
    phoneticEvidence: phonemes.evidence,
  });

  const result = {
    sampleId: id,
    wavPath,
    speaker: row.Speaker ?? null,
    isDysarthria: row.Is_dysarthria ?? null,
    gender: row.Gender ?? null,
    durationMs,
    groundTruth,
    asrTranscript: asr.text,
    phoneticEvidence: phonemes.evidence,
    phonemeInferenceMs: phonemes.inferenceMs,
    conditionA: {
      description: "ASR + identical context, without IPA",
      latencyMs: A.latencyMs,
      output: A.response,
    },
    conditionB: {
      description: "Same ASR + same context + IPA",
      latencyMs: B.latencyMs,
      output: B.response,
    },
    comparison: {
      transcriptIdentical: true,
      contextIdentical: true,
      ipaOnlyDifference: true,
    },
    completedAt: new Date().toISOString(),
  };

  const outputPath = path.join(OUTPUT_DIR, `${id}-ab-result.json`);
  fs.writeFileSync(outputPath, JSON.stringify(result, null, 2), "utf8");

  console.log("\n--- RESULT ---");
  console.log(`Ground truth: ${groundTruth}`);
  console.log(`ASR:          ${asr.text}`);
  console.log(`IPA:          ${phonemes.evidence.ipaSequence}`);

  console.log("\nA candidates:");
  for (const item of A.response.suggestions ?? []) {
    console.log(`  ${item.rank}. ${item.text}`);
  }

  console.log("\nB candidates:");
  for (const item of B.response.suggestions ?? []) {
    console.log(`  ${item.rank}. ${item.text}`);
  }

  console.log(`\nSaved: ${outputPath}`);
  return result;
}

async function main() {
  loadEnvFile();

  const samples = JSON.parse(fs.readFileSync(SAMPLE_FILE, "utf8").replace(/^\uFEFF/, ""));
  const rows = Array.isArray(samples) ? samples : [samples];

  if (!rows.length) throw new Error("No samples selected.");
  if (!process.env.ASSEMBLYAI_API_KEY) throw new Error("ASSEMBLYAI_API_KEY missing from .env.");
  if (!process.env.GEMINI_API_KEY) throw new Error("GEMINI_API_KEY missing from .env.");

  const health = await fetch(`${BASE_URL}/api/health`);
  if (!health.ok) throw new Error("NeuroTalk local server is not responding.");

  const { StreamingTranscriber } = await import("assemblyai/streaming");
  if (!StreamingTranscriber) {
    throw new Error("StreamingTranscriber export not found in assemblyai/streaming.");
  }

  console.log(`Starting paired evaluation for ${rows.length} recording(s).`);

  const results = [];
  for (let i = 0; i < rows.length; i++) {
    try {
      results.push(await runSample(rows[i], i, StreamingTranscriber));
    } catch (error) {
      console.error(`Sample ${i + 1} failed:`, error?.stack ?? error);
      results.push({
        sampleIndex: i,
        wavPath: rows[i]?.WavPath ?? null,
        error: String(error?.message ?? error),
      });
    }
  }

  const summaryPath = path.join(
    OUTPUT_DIR,
    `pilot-summary-${new Date().toISOString().replace(/[:.]/g, "-")}.json`
  );

  fs.writeFileSync(summaryPath, JSON.stringify(results, null, 2), "utf8");

  console.log("\n======================================");
  console.log(`Completed: ${results.filter(r => !r.error).length}/${results.length}`);
  console.log(`Summary: ${summaryPath}`);
  console.log("======================================");
}

main().catch(error => {
  console.error("\nFATAL:", error?.stack ?? error);
  process.exitCode = 1;
});
