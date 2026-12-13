# NeuroTalk — Hackathon Submission Description

---

## A. Short Project Description (Submission Form Copy)

NeuroTalk is an AI-powered assisted conversation and speech-reconstruction studio designed to help people with dysarthria communicate with less effort. It pairs continuous Partner Reply listening with a single **Hold to reconstruct** button that captures imperfect speech via AssemblyAI Universal Streaming v3, generates evidence-constrained message interpretations via Gemini (preserving reliable words, negation, and utterance length), requires explicit user selection and confirmation before anything is committed, and speaks the verified message locally in the browser using Kokoro-82M. It also includes an isolated developer discovery panel powered by Wellknown's public API.

---

## B. Extended Project Description

### The Problem
For people living with dysarthria—and many older adults managing slurred articulation, breath fatigue, or mid-sentence pauses—standard voice tools break down in two ways:
1. **Speech recognition errors**: Commercial ASR systems frequently drop quiet syllables, split turns prematurely during natural pauses, or substitute fluent-sounding wrong words even when word-level confidence is low.
2. **Generic LLM rewriting risks**: Feeding broken transcripts into a standard chatbot often introduces unsupported details, reverses negation (`"don't"` / `"no"`), expands telegraphic phrases into invented politeness filler, or speaks over the user without preserving agency. Meanwhile, manually typing corrections creates severe conversational friction.

Real-world dialogue also has two halves: understanding what a conversation partner is saying and expressing your own response before the moment passes.

### Target Users
- Adults experiencing dysarthria (e.g., neurological, post-stroke, or motor speech conditions) who can produce vocalizations or partial speech that standard ASR partially misrecognizes.
- Older adults who benefit from high-contrast interfaces, large touch targets, and minimal setup friction.
- Caregivers, family members, and conversation partners participating in everyday face-to-face dialogue.

> **Important Scope Note**: NeuroTalk is an assistive communication aid prototype. It is **not** a medical device, diagnostic tool, speech therapy platform, or clinically validated intervention, and does not replace professional care.

### Product Workflow
NeuroTalk centers the entire experience on two clear actions:
1. **Partner Speaks (`Start Listening`)**: In **Partner Reply** mode, NeuroTalk streams partner speech via AssemblyAI Universal Streaming v3 (`assemblyai-stt-3-7-realtime`), buffers across natural clause pauses, and generates up to 3 concise, context-grounded reply options when the partner asks a question or invites a response.
2. **User Speaks (`Hold to reconstruct`)**: Pressing and holding the primary **Hold to reconstruct** button (pointer, touch, or Space/Enter) temporarily pivots into reconstruction mode, records the user's speech, and flushes/finalizes the audio turn cleanly upon release.
3. **Evidence-Aware Interpretation (Engine B)**: NeuroTalk combines verbatim ASR, word-level timing and confidence evidence, and prior conversation context to propose either 1 clear reconstruction or up to 3 distinct ranked options—or asks a brief clarification question when speech is too incomplete to guess safely.
4. **Explicit Confirmation Gate**: The user selects, edits inline, or rejects the proposed options. Nothing is added as a confirmed user turn or spoken aloud until the user explicitly confirms.
5. **Local Browser Voice Output**: Immediately upon confirmation, **Kokoro-82M** (`onnx-community/Kokoro-82M-v1.0-ONNX`) synthesizes speech inside a browser Web Worker (`WebGPU` preferred, `WASM` fallback, browser `SpeechSynthesis` fallback) with automatic playback, `Stop`, and cached `Replay` controls, then automatically returns the studio to **Partner Reply**.

### Technical Architecture
- **Frontend**: React 19, TypeScript, Vite, Tailwind CSS v4, custom `AudioWorklet` (`16 kHz` mono PCM16 capture), `usePushToReconstruct` hold state machine, continuation-aware turn buffer (`750–1600ms`), and synchronous `draftGuard` confirmation lock.
- **Speech Recognition**: AssemblyAI Universal Streaming v3 (`assemblyai-stt-3-7-realtime`) using short-lived (`60s` TTL) server-minted tokens, relaxed endpointing (`minTurnSilence: 700ms`, `maxTurnSilence: 2200ms`), and per-word timestamps/confidence extraction (`LOW_WORD_CONFIDENCE_THRESHOLD = 0.75`).
- **Backend & Engine B**: Express (`server.ts`) + Gemini (`gemini-3.5-flash-lite` primary with `10s` per-attempt timeout and automatic failover to `gemini-4-hydrogen` with `ThinkingLevel.LOW` within a `20s` total budget). All API keys remain strictly server-side.
- **Text-to-Speech**: Local in-browser `Kokoro-82M` Web Worker with 4 selectable English voices (`Bella`, `Heart`, `Michael`, `Emma`) and a 24-entry local audio buffer cache. *(Speech recognition and LLM reconstruction use external APIs; TTS runs locally in the browser.)*
- **Wellknown Discovery**: Express proxy (`POST /api/discover-tools`) querying `https://wellknown.network/api/v1` (`GET /api/v1/search`, selective top-3 `GET /api/v1/agents/{id}` + `/status` enrichment, and optional `POST /api/v1/resolve`) behind strict query sanitization, `6s` timeouts, and `5m`/`10m` TTL caches.

### Key Innovation
Rather than paraphrasing text freely, **Reconstruction Engine B** pairs LLM reasoning with deterministic acoustic guardrails:
- **50/50 Hybrid Ranking**: Candidate scores weight Gemini's semantic score (`0.5`) equally against a deterministic acoustic compatibility score (`0.5`).
- **Reliable Anchor Retention**: Words with AssemblyAI confidence `>= 0.75` serve as anchors so fluent LLM paraphrases cannot discard solid acoustic evidence.
- **Hard Guardrails**: Reversed negation (`EXPLICIT_PREDICATE_NEGATION_RE`), runaway expansion (`softMaxWords + 4`), and multi-sentence bloat (`>= 3` sentences) are hard-rejected; unrequested politeness padding is penalized.
- **Honest Uncertainty**: Severely incomplete fragments trigger `requiresClarification` with an empty candidate list rather than placing a system question in a speakable slot.

### Human Agency & Safety
NeuroTalk never speaks on the user's behalf without explicit confirmation, never overwrites the immutable verbatim ASR transcript, distinguishes unconfirmed ASR from confirmed user speech in prompt context, supports one-click `Mark as mine` / `Mark as partner` speaker attribution corrections, and clears transient session caches via `Clear Transcript`.

### Wellknown Integration (Supporting Developer Feature)
Located under **Settings → Developer & Integrations** (collapsed by default), NeuroTalk uses Wellknown's public API to inspect external AI agents, MCP servers, and APIs across 6 speech and language presets (`All Speech & Language`, `Speech Recognition (STT / ASR)`, `Audio Processing & Transcription`, `Phoneme & Pronunciation Analysis`, `Speech Synthesis (TTS)`, `Semantic & Language Processing`). Every result explicitly separates **Publisher declared** metadata, **Wellknown derived** categorization, **Wellknown observed** reachability (`Live`, `Recently observed`, `Unavailable`, `Unknown`), and publisher verification status. External agents discovered through Wellknown are **not** executed inside NeuroTalk's live speech or TTS pipeline.

### Evaluation & Honest Limitations
- **Automated Tests & Type Checking**: `tsc --noEmit` passes with zero errors, and **169/170** automated tests pass across 18 test files (`tests/*.test.ts`). The single failing test (`3C-2.1`) timed out (`HTTP 504`) during cold remote download/warmup of an optional legacy `wav2vec2` phoneme worker that is retained only on `/api/phonemes` and is **not** called at startup or during live MVP reconstruction.
- **TORGO Pilot (Earlier IPA vs. No-IPA Experiment)**: Across 32 recordings from 4 dysarthric TORGO speakers (`24` completed, `8` excluded failures; `89` reference words), AssemblyAI baseline corpus WER was `32.58%`. That pilot evaluated an earlier IPA/no-IPA comparison rather than Engine B in its final form; mixed results on sentence context (e.g., sample `0032`) and latency led us to exclude live IPA from the MVP.
- **Exploratory Multi-Repetition Engine B Evaluation**: An earlier separate 9-recording multiword comparison (`54` successful trials) showed Top-1 exact accuracy `33.33%` vs `33.33%`, Top-1 WER `32.57%` → `30.80%`, and unsupported substitutions dropping from `23.08%` → `15.38%`. These are exploratory results from a small set—not clinical evidence—and the full post-Engine-B multi-repetition result artifact has not yet been saved.
- **Remaining Gaps**: Live browser microphone and Kokoro WebGPU/WASM behavior must be verified on the demo machine, and no clinical study or formal usability trial with dysarthric speakers and older adults has been completed yet.

### Roadmap
1. Execute and archive a full multi-repetition Engine B TORGO benchmark using `evaluation/run-baseline-vs-updated.ts`.
2. Conduct structured usability and accessibility testing with dysarthric speakers, older adults, and speech-language pathologists.
3. Explore speaker-specific vocabulary/phrase priors and opt-in assistive workflow integrations while preserving the strict confirmation gate.

---

## C. Suggested Technology & Track Tags

- **Competition Tracks**:
  - **Main Track**: `Specialized AI Agents`
  - **Special Track**: `Human+Tech Week`
  - **Sponsor Award**: `Best Use of Wellknown Technology`
- **Technology Tags** (concise, accurate):
  `React`, `TypeScript`, `Node.js`, `Express`, `AssemblyAI`, `Gemini`, `Kokoro-TTS`, `WebGPU`, `ONNX`, `Wellknown`, `Accessibility`, `Assistive-Technology`
