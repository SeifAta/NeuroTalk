import test from "node:test";
import assert from "node:assert/strict";
import { EventEmitter } from "node:events";
import fs from "node:fs";
import type { AddressInfo } from "node:net";
import path from "node:path";
import { createApiApp } from "../server.ts";
import {
  createPhonemeService,
  PHONEME_SAMPLE_RATE,
  type PhonemeWorkerLike,
  type WorkerMessageFromChild,
} from "../server/phonemeService.ts";
import {
  buildGeminiRequestConfig,
  parseAndNormalizeGeminiSuggestionText,
} from "../server/suggestionService.ts";
import {
  buildSuggestionRequestPayload,
  fetchSuggestionsFromServer,
  parseSuggestionHttpResponse,
} from "../src/hooks/useResponseSuggestions.ts";
import type {
  ConversationTurn,
  PhoneticEvidence,
  SuggestionRequestPayload,
} from "../src/types/suggestions.ts";

class MockChildWorker extends EventEmitter implements PhonemeWorkerLike {
  terminated = false;
  onMessageReceived?: (msg: {
    type: string;
    jobId?: number;
    truncated?: boolean;
  }) => void;

  postMessage(value: unknown): void {
    const msg = value as { type: string; jobId?: number; truncated?: boolean };
    this.onMessageReceived?.(msg);
  }

  emitWorkerMessage(msg: WorkerMessageFromChild): void {
    this.emit("message", msg);
  }

  async terminate(): Promise<number> {
    this.terminated = true;
    return 0;
  }
}

function makeAcousticTurn(
  turnKey = "1:0",
  role: "user" | "speaker" = "user",
  text = "Want water.",
): ConversationTurn {
  return {
    turnKey,
    role,
    text,
    timestamp: "12:00:00",
    isFinal: true,
    acousticMetadata: {
      wordCount: 2,
      durationMs: 1100,
      avgWordConfidence: 0.62,
      minWordConfidence: 0.45,
      endOfTurnConfidence: 0.91,
      lowConfidenceWords: ["Want"],
      words: [
        { text: "Want", startMs: 100, endMs: 420, confidence: 0.45 },
        { text: "water.", startMs: 460, endMs: 920, confidence: 0.79 },
      ],
    },
  };
}

test("MVP reconstruction sends acousticMetadata without phoneticEvidence, skips /api/phonemes, and avoids startup phoneme warmup", async () => {
  const originalGeminiKey = process.env.GEMINI_API_KEY;
  process.env.GEMINI_API_KEY = "test-key-mvp-no-ipa";

  const mockWorker = new MockChildWorker();
  mockWorker.onMessageReceived = (msg) => {
    if (msg.type === "init") {
      mockWorker.emitWorkerMessage({ type: "ready", loadMs: 5, vocabSize: 392 });
    } else if (msg.type === "infer") {
      mockWorker.emitWorkerMessage({
        type: "result",
        jobId: msg.jobId,
        ipaSequence: "w ɑː n t w ɔː t ɚ",
        tokenCount: 8,
        sampleDurationMs: 1100,
        truncated: Boolean(msg.truncated),
        inferenceMs: 4,
      });
    }
  };

  const phonemeService = createPhonemeService({
    workerFactory: () => mockWorker,
  });

  const capturedPayloads: SuggestionRequestPayload[] = [];
  const capturedGeminiConfigs: Array<ReturnType<typeof buildGeminiRequestConfig>> = [];

  const app = createApiApp({
    phonemeService,
    suggestionGenerator: async (_apiKey, payload) => {
      capturedPayloads.push(payload);
      const geminiCfg = buildGeminiRequestConfig(payload);
      capturedGeminiConfigs.push(geminiCfg);

      if (payload.mode === "reply") {
        return parseAndNormalizeGeminiSuggestionText(
          JSON.stringify({
            opportunity: { shouldSuggest: true, reason: "Direct question." },
            context: {
              currentTopic: "Drink request",
              summaryLine: "Speaker asked about water.",
              discussionPoints: ["Asked if user wants water"],
            },
            candidates: [
              { text: "Yes, please.", intentLabel: "Confirm", relevanceScore: 0.95 },
              { text: "No thank you.", intentLabel: "Decline", relevanceScore: 0.85 },
              { text: "Just a small glass.", intentLabel: "Specify", relevanceScore: 0.8 },
            ],
          }),
          payload.latestFinalUtterance.turnKey,
          { mode: "reply" },
        );
      }

      return parseAndNormalizeGeminiSuggestionText(
        JSON.stringify({
          opportunity: { shouldSuggest: true, reason: "Telegraphic user turn." },
          context: {
            currentTopic: "Water request",
            summaryLine: "User requested water.",
            discussionPoints: ["Short user turn"],
          },
          uncertaintyLevel: "clear",
          requiresClarification: false,
          candidates: [
            {
              text: "I want water.",
              candidateKind: "reconstruction",
              intentLabel: "Suggested reconstruction",
              relevanceScore: 0.94,
            },
          ],
        }),
        payload.latestFinalUtterance.turnKey,
        {
          mode: "reconstruct",
          forceSuggest: payload.forceSuggest,
          latestFinalUtterance: payload.latestFinalUtterance,
        },
      );
    },
  });

  const server = await new Promise<ReturnType<typeof app.listen>>((resolve) => {
    const s = app.listen(0, "127.0.0.1", () => resolve(s));
  });

  try {
    const { port } = server.address() as AddressInfo;
    const baseUrl = `http://127.0.0.1:${port}`;
    const calledPaths: string[] = [];

    const instrumentedFetch: typeof fetch = (input, init) => {
      const urlStr = typeof input === "string" ? input : input.toString();
      calledPaths.push(urlStr);
      const targetUrl = urlStr.startsWith("/") ? `${baseUrl}${urlStr}` : urlStr;
      return fetch(targetUrl, init);
    };

    // 1. Normal MVP reconstruction utterance
    const userTurn = makeAcousticTurn("1:0", "user", "Want water.");
    const builtPayload = buildSuggestionRequestPayload({
      mode: "reconstruct",
      history: [],
      latestFinalUtterance: userTurn,
      activePartialText: "",
      previousContextSummary: null,
      forceSuggest: false,
    });
    assert.equal("phoneticEvidence" in builtPayload, false);

    const reconstructHttp = await fetchSuggestionsFromServer({
      mode: "reconstruct",
      history: [],
      latestFinalUtterance: userTurn,
      activePartialText: "",
      previousContextSummary: null,
      forceSuggest: false,
      fetchFn: instrumentedFetch,
    });

    assert.deepEqual(calledPaths, ["/api/suggestions"]);
    assert.equal(phonemeService.getStats().workerSpawns, 0);

    const parsedReconstruct = parseSuggestionHttpResponse(
      reconstructHttp.response.status,
      reconstructHttp.response.ok,
      reconstructHttp.contentType,
      reconstructHttp.rawText,
    );
    assert.equal(parsedReconstruct.kind, "ready");
    if (parsedReconstruct.kind === "ready") {
      assert.equal(parsedReconstruct.suggestions[0]?.text, "I want water.");
      assert.equal(parsedReconstruct.requiresClarification, false);
    }

    assert.equal(capturedPayloads.length, 1);
    assert.equal("phoneticEvidence" in capturedPayloads[0], false);
    assert.deepEqual(
      capturedPayloads[0].latestFinalUtterance.acousticMetadata,
      userTurn.acousticMetadata,
    );

    const reconstructPrompt = capturedGeminiConfigs[0];
    assert.match(reconstructPrompt.contents, /speech_duration=1\.10s \(1100ms\)/);
    assert.match(reconstructPrompt.contents, /avg_word_confidence=0\.62/);
    assert.match(reconstructPrompt.contents, /low_confidence_words=\[Want\]/);
    assert.doesNotMatch(
      reconstructPrompt.contents,
      /Supplementary phonetic evidence/i,
    );
    assert.match(
      reconstructPrompt.config.systemInstruction,
      /You do NOT receive raw audio waveforms or phonetic alignments/i,
    );
    assert.doesNotMatch(
      reconstructPrompt.config.systemInstruction,
      /Treat the supplementary IPA phonetic sequence/i,
    );

    // 2. Partner Reply mode remains functional without phoneticEvidence
    const partnerTurn = makeAcousticTurn("1:1", "speaker", "Do you want water?");
    const replyHttp = await fetchSuggestionsFromServer({
      mode: "reply",
      history: [],
      latestFinalUtterance: partnerTurn,
      activePartialText: "",
      previousContextSummary: null,
      forceSuggest: false,
      fetchFn: instrumentedFetch,
    });

    assert.deepEqual(calledPaths, ["/api/suggestions", "/api/suggestions"]);
    assert.equal(phonemeService.getStats().workerSpawns, 0);

    const parsedReply = parseSuggestionHttpResponse(
      replyHttp.response.status,
      replyHttp.response.ok,
      replyHttp.contentType,
      replyHttp.rawText,
    );
    assert.equal(parsedReply.kind, "ready");
    if (parsedReply.kind === "ready") {
      assert.equal(parsedReply.suggestions.length, 3);
      assert.equal(parsedReply.suggestions[0]?.text, "Yes, please.");
    }
    assert.equal("phoneticEvidence" in capturedPayloads[1], false);

    // 3. /api/phonemes endpoint remains independently operational on demand
    const pcm = Buffer.alloc(PHONEME_SAMPLE_RATE * 2);
    const phonemeRes = await fetch(`${baseUrl}/api/phonemes`, {
      method: "POST",
      headers: {
        "Content-Type": "application/octet-stream",
        "X-Turn-Key": "eval:1",
        "X-Audio-Sample-Rate": "16000",
        "X-Audio-Truncated": "false",
      },
      body: new Uint8Array(pcm).buffer,
    });
    assert.equal(phonemeRes.status, 200);
    const phonemeJson = (await phonemeRes.json()) as {
      available: boolean;
      phoneticEvidence: PhoneticEvidence | null;
    };
    assert.equal(phonemeJson.available, true);
    assert.equal(
      phonemeJson.phoneticEvidence?.ipaSequence,
      "w ɑː n t w ɔː t ɚ",
    );
    assert.equal(phonemeService.getStats().workerSpawns, 1);

    // 4. Verify server.ts startup no longer calls phoneme warmup
    const serverSource = fs.readFileSync(
      path.join(process.cwd(), "server.ts"),
      "utf8",
    );
    assert.doesNotMatch(
      serverSource,
      /getSharedPhonemeService\(\)\.warmup\(/,
    );
  } finally {
    if (originalGeminiKey === undefined) {
      delete process.env.GEMINI_API_KEY;
    } else {
      process.env.GEMINI_API_KEY = originalGeminiKey;
    }
    await phonemeService.shutdown();
    server.closeAllConnections?.();
    await new Promise<void>((resolve) => server.close(() => resolve()));
  }
});
