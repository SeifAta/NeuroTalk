import fs from "node:fs";
import path from "node:path";
import { performance } from "node:perf_hooks";
import {
  AutoFeatureExtractor,
  AutoModelForCTC,
  env,
} from "@huggingface/transformers";

const DEFAULT_MODEL_ID = "onnx-community/wav2vec2-lv-60-espeak-cv-ft-ONNX";
const MODEL_ID =
  typeof process.env.NEUROTALK_PHONEME_MODEL_ID === "string" &&
  process.env.NEUROTALK_PHONEME_MODEL_ID.trim()
    ? process.env.NEUROTALK_PHONEME_MODEL_ID.trim()
    : DEFAULT_MODEL_ID;
const SAMPLE_RATE = 16000;
const MAX_SAMPLES = 15 * SAMPLE_RATE;
const SPECIAL_TOKENS = new Set(["<s>", "</s>", "<pad>", "<unk>", "|"]);

let loadPromise = null;
let loadedState = null;
let activeInference = false;

function sendIpcMessage(payload) {
  if (typeof process.send === "function" && process.connected !== false) {
    process.send(payload);
  }
}

function buildIdToToken(vocabObj) {
  const idToToken = [];
  for (const [token, id] of Object.entries(vocabObj)) {
    if (typeof id === "number" && Number.isInteger(id) && id >= 0) {
      idToToken[id] = token;
    }
  }
  return idToToken;
}

async function loadVocab(modelId) {
  const cacheVocabPath = path.join(env.cacheDir, modelId, "vocab.json");
  if (fs.existsSync(cacheVocabPath)) {
    const raw = fs.readFileSync(cacheVocabPath, "utf8");
    return buildIdToToken(JSON.parse(raw));
  }

  const vocabUrl = `https://huggingface.co/${modelId}/resolve/main/vocab.json`;
  const response = await fetch(vocabUrl);
  if (!response.ok) {
    throw new Error(`Failed to fetch vocab.json (${response.status})`);
  }
  const text = await response.text();
  const parsed = JSON.parse(text);
  fs.mkdirSync(path.dirname(cacheVocabPath), { recursive: true });
  fs.writeFileSync(cacheVocabPath, text, "utf8");
  return buildIdToToken(parsed);
}

async function ensureLoaded() {
  if (loadedState) {
    return loadedState;
  }
  if (!loadPromise) {
    loadPromise = (async () => {
      const start = performance.now();
      const [featureExtractor, model, idToToken] = await Promise.all([
        AutoFeatureExtractor.from_pretrained(MODEL_ID),
        AutoModelForCTC.from_pretrained(MODEL_ID, {
          dtype: "q8",
          device: "cpu",
        }),
        loadVocab(MODEL_ID),
      ]);
      const loadMs = Math.round(performance.now() - start);
      const padTokenId =
        typeof model?.config?.pad_token_id === "number"
          ? model.config.pad_token_id
          : 0;
      loadedState = {
        featureExtractor,
        model,
        idToToken,
        padTokenId,
        loadMs,
      };
      return loadedState;
    })().catch((err) => {
      loadPromise = null;
      throw err;
    });
  }
  return loadPromise;
}

function pcm16BufferToFloat32(pcmBuffer) {
  const bytes =
    pcmBuffer instanceof ArrayBuffer
      ? new Uint8Array(pcmBuffer)
      : ArrayBuffer.isView(pcmBuffer)
        ? new Uint8Array(
            pcmBuffer.buffer,
            pcmBuffer.byteOffset,
            pcmBuffer.byteLength,
          )
        : null;

  if (!bytes || bytes.byteLength < 2 || bytes.byteLength % 2 !== 0) {
    throw new Error("Invalid PCM16 byte length.");
  }

  const sampleCount = bytes.byteLength / 2;
  if (sampleCount > MAX_SAMPLES) {
    throw new Error("Audio exceeds maximum 15-second duration.");
  }

  const alignedBytes =
    bytes.byteOffset % 2 === 0 ? bytes : new Uint8Array(bytes);
  const int16 = new Int16Array(
    alignedBytes.buffer,
    alignedBytes.byteOffset,
    sampleCount,
  );
  const float32 = new Float32Array(sampleCount);
  for (let i = 0; i < sampleCount; i += 1) {
    float32[i] = int16[i] / 32768.0;
  }
  return float32;
}

function decodeCtcLogits(logitsTensor, idToToken, padId) {
  const dims = logitsTensor?.dims;
  const data = logitsTensor?.data;
  if (!Array.isArray(dims) || dims.length < 3 || !data) {
    throw new Error("Unexpected CTC logits tensor shape.");
  }

  const frames = dims[1];
  const vocabSize = dims[2];
  const tokens = [];
  let prevId = -1;

  for (let t = 0; t < frames; t += 1) {
    const offset = t * vocabSize;
    let bestId = 0;
    let bestVal = data[offset];
    for (let v = 1; v < vocabSize; v += 1) {
      const val = data[offset + v];
      if (val > bestVal) {
        bestVal = val;
        bestId = v;
      }
    }

    if (bestId !== prevId) {
      if (bestId !== padId) {
        const tok = idToToken[bestId] ?? "";
        if (tok && !SPECIAL_TOKENS.has(tok)) {
          tokens.push(tok);
        }
      }
      prevId = bestId;
    }
  }

  const ipaSequence = tokens.join(" ").replace(/\s+/g, " ").trim();
  return {
    ipaSequence,
    tokenCount: ipaSequence ? tokens.length : 0,
  };
}

if (typeof process.send === "function") {
  process.on("message", async (msg) => {
    if (!msg || typeof msg !== "object") {
      return;
    }

    if (msg.type === "init") {
      try {
        const state = await ensureLoaded();
        sendIpcMessage({
          type: "ready",
          loadMs: state.loadMs,
          vocabSize: state.idToToken.length,
        });
      } catch (error) {
        sendIpcMessage({
          type: "init_error",
          error: error instanceof Error ? error.message : String(error),
        });
      }
      return;
    }

    if (msg.type === "infer") {
      const jobId = msg.jobId;
      if (activeInference) {
        sendIpcMessage({
          type: "error",
          jobId,
          error: "Phoneme child process is busy with another inference job.",
        });
        return;
      }

      activeInference = true;
      try {
        const state = await ensureLoaded();
        const t0 = performance.now();
        const float32 = pcm16BufferToFloat32(msg.pcmBuffer);
        const sampleDurationMs = Math.round(
          (float32.length / SAMPLE_RATE) * 1000,
        );
        const inputs = await state.featureExtractor(float32);
        const outputs = await state.model(inputs);
        const decoded = decodeCtcLogits(
          outputs.logits,
          state.idToToken,
          state.padTokenId,
        );
        const inferenceMs = Math.round(performance.now() - t0);

        sendIpcMessage({
          type: "result",
          jobId,
          ipaSequence: decoded.ipaSequence,
          tokenCount: decoded.tokenCount,
          sampleDurationMs,
          truncated: Boolean(msg.truncated),
          inferenceMs,
        });
      } catch (error) {
        sendIpcMessage({
          type: "error",
          jobId,
          error: error instanceof Error ? error.message : String(error),
        });
      } finally {
        activeInference = false;
      }
    }
  });

  // Prevent orphan child processes if the parent server exits unexpectedly
  process.on("disconnect", () => {
    process.exit(0);
  });

  process.on("SIGTERM", () => {
    process.exit(0);
  });

  process.on("SIGINT", () => {
    process.exit(0);
  });
}
