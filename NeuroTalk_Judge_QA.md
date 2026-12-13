# NeuroTalk — Judge Q&A Preparation

Concise, technically accurate answers grounded strictly in the finalized NeuroTalk codebase and evaluation artifacts.

---

### 1. Why focus on dysarthria specifically?
**Answer**: Dysarthric speakers often have intact language intent but reduced articulatory precision, breath fatigue, or mid-clause pauses. Standard ASR drops words or swaps phonetically similar words, while typing full corrections is exhausting. NeuroTalk targets that exact gap: repairing imperfect speech recognition with minimal physical effort while keeping the speaker in charge of every spoken word.

### 2. Why did you choose AssemblyAI Universal Streaming v3 (`assemblyai-stt-3-7-realtime`)?
**Answer**: Unlike the browser Web Speech API, AssemblyAI's streaming v3 protocol accepts raw `16 kHz` PCM16 audio over WebSockets, supports tunable turn-endpointing (`minTurnSilence: 700ms`, `maxTurnSilence: 2200ms`), and exposes per-word `start`, `end`, and `confidence` values on finalized turns—which Reconstruction Engine B needs to distinguish reliable words from uncertain regions.

### 3. What makes Reconstruction Engine B different from generic LLM paraphrasing?
**Answer**: Generic LLMs tend to rewrite short input into fluent, polite fiction. Engine B in `server/suggestionService.ts` scores candidates 50/50 between Gemini's semantic relevance (`0.5`) and a deterministic `evaluateCandidateAcousticFit()` score (`0.5`). It locks in high-confidence spoken anchors, enforces duration-aware word-count limits, hard-rejects negation reversals, and penalizes unrequested politeness filler like `"I would like"` or `"please"`.

### 4. How are acoustic cues actually used if raw audio isn't sent to Gemini?
**Answer**: From AssemblyAI's finalized `TurnEvent.words`, `useSpeechTranscription.ts` computes genuine `durationMs`, `avgWordConfidence`, `minWordConfidence`, and `lowConfidenceWords` (`confidence < 0.75`). Engine B uses utterance duration and ASR word count to compute `soft_word_range`, treats words with `confidence >= 0.75` as anchor tokens (`countRetainedReliableAnchors`), and prompts Gemini to focus localized repairs around low-confidence words rather than rewriting reliable ones.

### 5. How does NeuroTalk preserve negation?
**Answer**: Both the Engine B system prompt and deterministic post-validation protect polarity. `evaluateCandidateAcousticFit()` checks candidates against `EXPLICIT_PREDICATE_NEGATION_RE`; any candidate that drops an explicit negation (`"not"`, `"don't"`, `"no"`, `"never"`) or inserts ungrounded negation relative to the ASR input is hard-rejected before ranking (`preservesNegation = false`).

### 6. Why is the explicit confirmation gate mandatory before speaking?
**Answer**: In assistive communication, speaking an unverified AI guess aloud can misrepresent medical symptoms, consent, or negation. Our synchronous `createDraftGuard()` in `useResponseSuggestions.ts` guarantees that raw ASR never masquerades as confirmed user speech and nothing triggers TTS playback until the user explicitly selects/edits a candidate and clicks Confirm.

### 7. What happens when an ASR transcript is too incomplete or garbled?
**Answer**: If a user says a cut-off fragment like `"I need the"` and Engine B cannot reliably infer intent (or all candidates violate length/negation bounds), NeuroTalk sets `requiresClarification: true` with `candidates: []` and displays a brief clarification prompt instead of guessing. Conversely, if a turn is already complete and intelligible, a fallback guard preserves it as a selectable candidate rather than suppressing it over a prior context shift.

### 8. How does continuation buffering prevent mid-pause fragmentation?
**Answer**: Speakers with dysarthria often pause to breathe mid-sentence. In `src/utils/transcriptProcessing.ts`, `stepContinuationBuffer()` inspects incoming finalized turns for syntactic incompleteness—dangling articles/prepositions, trailing cut-off dashes, or unclosed subordinate clauses—and holds for `750–1600ms` (`CONTINUATION_IDLE_WAIT_MS` / `MAX_CONTINUATION_BUFFER_MS`) so continuations and their acoustic word timings merge before hitting Gemini.

### 9. Why run Kokoro-82M locally in the browser instead of a cloud TTS API?
**Answer**: Running `onnx-community/Kokoro-82M-v1.0-ONNX` inside `kokoroTtsWorker.ts` avoids per-utterance cloud TTS costs and latency, keeps confirmed user speech on-device rather than sending it to another external voice provider, and lets us cache up to 24 generated audio buffers for instant zero-network `Replay`. *(We are explicit that only TTS runs locally—ASR and Gemini reconstruction still use external APIs.)*

### 10. What happens when WebGPU isn't available or browser autoplay is blocked?
**Answer**: `kokoroTtsWorker.ts` probes `navigator.gpu.requestAdapter()`; if WebGPU (`fp32`) is unavailable or fails initialization, it transparently falls back to `WASM (q8)`, and `useSpeechSynthesis.ts` falls back further to the browser's `window.speechSynthesis` if Kokoro/Web Workers fail. If browser autoplay policies reject automatic playback (`NotAllowedError`), NeuroTalk surfaces an accessible `Ready to play` / `Play` action on that confirmed message card.

### 11. What happens when Gemini times out or returns malformed output?
**Answer**: `generateContextSuggestions()` enforces a `20s` total budget and `10s` per-attempt timeout. If primary `gemini-3.5-flash-lite` times out or fails with a retryable upstream error (`503`, malformed/empty JSON) with `>= 3s` remaining, it automatically retries once using `gemini-4-hydrogen` (`ThinkingLevel.LOW`). On the client, `parseSuggestionHttpResponse()` catches proxy/warmup HTML errors and `isSuggestionResponseCurrent()` discards stale out-of-order responses.

### 12. How are partner and user turns distinguished on a single microphone?
**Answer**: Continuous `Start Listening` defaults to **Partner Reply** (`speaker` turns). Holding **Hold to reconstruct** (`usePushToReconstruct.ts`) pauses partner evaluation, temporarily tags capture as `reconstruct` (`user` ASR turns), flushes audio on release, and restores **Partner Reply** after confirmation or cancellation. If anything is still misattributed, `FinalizedTranscriptPanel` offers one-click `Mark as mine` / `Mark as partner` overrides that deterministically re-evaluate context without mutating raw transcripts.

### 13. Why was the IPA/phoneme pipeline removed from the live MVP?
**Answer**: We built an optional `wav2vec2-lv-60-espeak-cv-ft` (`q8`) ONNX phoneme endpoint (`/api/phonemes`) and tested it on TORGO. While noisy uncalibrated IPA helped isolated single-word guesses, it degraded multiword sentence accuracy (for example on TORGO sample `0032`), triggered cold-download latency spikes, and added complexity. We retained `/api/phonemes` on disk for offline research while disabling it in the live MVP (`tests/mvp-no-ipa-reconstruction.test.ts`), relying on fast AssemblyAI timing/confidence metadata instead.

### 14. What does the TORGO evaluation establish—and what does it *not* establish?
**Answer**: Our saved TORGO pilot (`pilot-summary-2026-12-12T18-22-50-445Z.json`, 32 recordings across 4 speakers, 24 completed, 89 words) confirmed a high AssemblyAI baseline WER (`32.58%`) and showed the trade-offs of an earlier IPA vs. no-IPA design. A separate exploratory 9-recording Engine B run (`54` trials) showed lower WER (`32.57% → 30.80%`) and fewer unsupported substitutions (`23.08% → 15.38%`), though Top-1 exact accuracy stayed `33.33%` and that full multi-rep artifact isn't saved yet. Neither is clinical validation—real-world trials with dysarthric speakers remain our next step.

### 15. What does the Wellknown integration actually do, and why is it isolated in Settings?
**Answer**: Under **Settings → Developer & Integrations**, `WellknownDiscoveryPanel` calls `POST /api/discover-tools` → `https://wellknown.network/api/v1` (`search`, selective `agents/{id}` + `status`, optional `resolve`) across 6 speech/language presets, displaying `Publisher declared`, `Wellknown derived`, `Wellknown observed` reachability, and ownership verification. We moved it out of the main studio because assistive users need a distraction-free workspace, and we deliberately never execute unvetted external agents inside the live speech or TTS loop.

### 16. How are API keys protected, and is NeuroTalk a medical device?
**Answer**: `ASSEMBLYAI_API_KEY` and `GEMINI_API_KEY` stay strictly on the Express backend; the browser receives only `60s` temporary AssemblyAI streaming tokens, error logs redact secrets, and Wellknown queries block embedded URLs and strip unsafe Unicode. NeuroTalk is strictly an assistive communication aid prototype—not a diagnostic tool, therapy device, or replacement for professional speech-language care.

---

### Likely Follow-Up Questions (Rapid Responses)
- **Q: Could someone use NeuroTalk without holding the button?**  
  Yes—the mode switcher (`Partner Reply` / `Reconstruct Speech`) lets users stay in `Reconstruct Speech` continuously if holding is uncomfortable, and `Hold to reconstruct` also supports keyboard Space/Enter holds.
- **Q: Why did 1 of your 170 tests fail?**  
  Test `3C-2.1` in `milestone3c2-phonetic-integration.test.ts` tests cold-downloading the external `wav2vec2` phoneme model (`HTTP 504` timeout), which is intentionally unused in the live MVP; all 169 remaining tests across all 18 suites—including live Wellknown discovery and Engine B ranking—pass, and `tsc --noEmit` passes with zero errors.
- **Q: How would you validate this clinically after the hackathon?**  
  First finish and archive the multi-repetition Engine B TORGO benchmark, then run IRB-guided usability sessions with speech-language pathologists and dysarthric adults measuring task-completion effort, confirmation latency, and error recovery in everyday noise.
