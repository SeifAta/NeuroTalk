
# NeuroTalk

<p align="center">
  <img src="./assets/neurotalk-banner.jpeg" alt="NeuroTalk — AI-powered assisted conversation and speech reconstruction" width="100%">
</p>

<p align="center">
  <strong>An AI-powered assisted conversation and speech-reconstruction studio</strong>
  <br>
  Helping people with dysarthria communicate with less effort while keeping complete control over what they say.
</p>

> **Non-Clinical Disclaimer**: NeuroTalk is an assistive communication aid prototype. It is **not** a medical diagnostic tool, speech therapy intervention, clinically validated device, or replacement for professional care.

---

## Overview

Conventional speech recognition often misrecognizes dysarthric speech, breaks mid-pause, or returns fluent-looking wrong words—while generic LLM chatbots frequently over-expand short phrases, invent details, or reverse negation. NeuroTalk bridges both halves of everyday conversation:

1. **Partner Reply (`Start Listening`)**: Continuously transcribes a conversation partner's speech and offers up to 3 concise, context-grounded reply options when a turn calls for a response.
2. **Push-to-Reconstruct (`Hold to reconstruct`)**: Pressing and holding one large button temporarily switches into speech reconstruction, captures the user's speech, and flushes/finalizes the utterance cleanly on release.
3. **Reconstruction Engine B**: Combines verbatim ASR, word-level timing and confidence cues, and conversation context to propose minimal, evidence-aware message interpretations—or request clarification instead of guessing on incomplete fragments.
4. **Explicit Confirmation Gate**: Users select, edit inline, or reject proposed interpretations. Nothing enters confirmed user history or plays aloud without explicit confirmation.
5. **Local Neural Voice Output**: Confirmed messages are synthesized **locally in the browser** via **Kokoro-82M** inside a Web Worker (`WebGPU` → `WASM` → browser `SpeechSynthesis` fallback) with automatic playback, `Stop`, and cached `Replay`.

---

## Key Features

- **Real-Time Streaming Transcription**: `16 kHz` mono PCM16 browser `AudioWorklet` streaming to AssemblyAI Universal Streaming v3 (`assemblyai-stt-3-7-realtime`) using short-lived (`60s` TTL) server-issued tokens.
- **Continuation-Aware Buffering**: Buffers fragmented ASR finals across natural mid-clause pauses (`750–1600ms`) and merges acoustic metadata before evaluation.
- **Evidence-Aware Reconstruction (Engine B)**:
  - Hybrid **50/50 ranking** blending Gemini semantic relevance (`0.5`) with deterministic acoustic compatibility (`0.5`).
  - Preserves reliable ASR word anchors (`confidence >= 0.75`), enforces duration-aware word-count bounds, hard-rejects negation reversals and excessive multi-sentence expansion, and penalizes unrequested politeness padding.
  - Primary model `gemini-3.5-flash-lite` with automatic fallback to `gemini-4-hydrogen` (`ThinkingLevel.LOW`) on timeouts or transient failures (`20s` total / `10s` attempt budgets).
- **Accessible Dual-Mode UI**: High-contrast Light & Dark themes, `17–19px` readable copy, large hit targets, pointer/touch/keyboard `Hold to reconstruct` support, and one-click speaker role overrides (`Mark as mine` / `Mark as partner`).
- **Private Local Browser TTS**: Client-side `onnx-community/Kokoro-82M-v1.0-ONNX` Web Worker with 4 English voices (`Bella`, `Heart`, `Michael`, `Emma`), 24-entry local audio cache, and automatic fallback to native `window.speechSynthesis`.
- **Independent Wellknown Discovery**: Read-only AI-agent & MCP registry lookup (`https://wellknown.network/api/v1`) tucked inside **Settings → Developer & Integrations** (collapsed by default) with explicit provenance and reachability badges.

---

## Architecture

```text
Microphone (16 kHz PCM16 AudioWorklet)
  │
  ├──▶ AssemblyAI Universal Streaming v3 (short-lived token via POST /api/streaming-token)
  │         │ (verbatim transcript + word timings & confidences)
  │         ▼
  │    Continuation Buffer & Local Opportunity Gate (src/utils/transcriptProcessing.ts)
  │         │
  │         ▼
  │    POST /api/suggestions ──▶ Reconstruction Engine B (Gemini 3.5 Flash Lite / 4 Hydrogen)
  │         │                      + 50/50 Hybrid Acoustic Fit & Negation Guardrails
  │         ▼
  │    SuggestionPanel + draftGuard (User Select / Edit / Confirm Gate)
  │         │ (confirmed user turn)
  │         ▼
  └──▶ Kokoro-82M Browser Web Worker (WebGPU / WASM / SpeechSynthesis) ──▶ Audio Output

Settings > Developer & Integrations (Independent, Collapsed by Default)
  └──▶ POST /api/discover-tools ──▶ https://wellknown.network/api/v1 (Search / Agent / Status / Resolve)
```

> **Processing Boundary**: TTS synthesis runs locally inside your browser; speech recognition (`AssemblyAI`) and message reconstruction (`Gemini`) require external API calls routed/authenticated via the Express backend.

---

## Technology Stack

| Layer | Technology |
|---|---|
| Frontend | React 19, TypeScript, Vite, Tailwind CSS v4, Lucide Icons |
| Backend | Node.js, Express 4, `tsx` |
| Speech Recognition | AssemblyAI Universal Streaming v3 (`assemblyai-stt-3-7-realtime`), Web Audio `AudioWorklet` |
| AI Reconstruction & Replies | Google Gemini (`gemini-3.5-flash-lite` primary, `gemini-4-hydrogen` LOW-thinking fallback) via `@google/genai` |
| Text-to-Speech | Local browser `kokoro-js` (`onnx-community/Kokoro-82M-v1.0-ONNX`) via WebGPU / WASM + `SpeechSynthesis` fallback |
| Ecosystem Discovery | Wellknown Public API v1 (`https://wellknown.network/api/v1`) |

---

## Local Setup & Development

### Prerequisites

- Node.js (v20+ recommended; tested on Node v22)
- An **AssemblyAI API key** (with streaming access)
- A **Google Gemini API key**
- A modern Chromium/Edge/Firefox browser with microphone access (WebGPU optional; falls back automatically to WASM or browser `SpeechSynthesis`)

### 1. Install Dependencies

```bash
npm install
```

### 2. Configure Environment Variables

Copy `.env.example` to `.env` and populate your keys (never commit `.env`):

```env
ASSEMBLYAI_API_KEY=
GEMINI_API_KEY=
```

Optional runtime port override:

- `PORT` (defaults to `3000`)

### 3. Run Development Server

```bash
npm run dev
```

The Express + Vite middleware server listens on `http://localhost:3000`.

### 4. Type-Check & Production Build

```bash
npm run lint    # runs tsc --noEmit
npm run build   # builds Vite frontend into dist/
npm start       # runs production Node Express server (NODE_ENV=production node server.ts)
```

---

## Testing

Run the automated test suite (`18` test files in `tests/`):

```bash
npx tsx --test tests/*.test.ts
```

### Verified Test Status

- `npm run lint` (`tsc --noEmit`): **0 errors**.
- `npx tsx --test tests/*.test.ts`: **169/170 tests passed**.
- **Note on the 1 failing test**: `3C-2.1` (`tests/milestone3c2-phonetic-integration.test.ts`) timed out (`HTTP 504`) during cold Hugging Face download/warmup of the optional legacy `wav2vec2` phoneme worker. That endpoint (`/api/phonemes`) is retained on disk for offline research but is **not** called at startup or during live MVP reconstruction (verified in `tests/mvp-no-ipa-reconstruction.test.ts`).

---

## Evaluation & Current Limitations

### TORGO Evaluations

1. **Exploratory A/B Pilot (`evaluation/results/pilot-summary-2026-12-12T18-22-50-445Z.json`)**:
   - **Dataset**: 32 TORGO recordings across 4 dysarthric speakers (`F01`, `F03`, `M03`, `M05`); 24 completed (`8` excluded failures), `89` reference words.
   - **ASR Baseline**: AssemblyAI baseline corpus WER **32.58%**.
   - **Scope**: Tested an earlier IPA vs. no-IPA comparison—**not** Engine B in its finalized form. Mixed multiword effects (including degradation on sample `0032`) and phoneme latency motivated removing live IPA from the MVP.
2. **Exploratory Multi-Repetition Engine B Harness (`evaluation/run-baseline-vs-updated.ts`)**:
   - An earlier 9-recording multiword trial (`54` successful trials) measured baseline vs. Engine B Top-1 exact accuracy (`33.33%` vs. `33.33%`), Top-1 WER (`32.57%` → `30.80%`), and unsupported substitutions (`23.08%` → `15.38%`).
   - These are exploratory benchmarks from a small sample—not clinical validation—and a full post-Engine-B multi-repetition artifact has not yet been saved under `evaluation/results/`.

### Known Limitations

- Live microphone capture and Kokoro WebGPU/WASM audio playback depend on browser permissions and local hardware; verify them on the target machine before demonstrations.
- No formal clinical trial or user study with dysarthric speakers or older adults has been conducted yet.

---

## Wellknown Integration

NeuroTalk integrates Wellknown's anonymous public API (`https://wellknown.network/api/v1`) via `POST /api/discover-tools` (`server/wellknownService.ts`):

- Accessible inside **Settings → Developer & Integrations** (collapsed by default so assistive users have a calm main interface).
- Supports 6 speech/language discovery presets plus keyword search (`max 5` deduplicated results).
- Enriches top results with `/agents/{id}`, `/status`, and optional `/resolve` calls while strictly separating **Publisher declared**, **Wellknown derived**, **Wellknown observed** reachability, and publisher ownership verification.
- **Independent by design**: Discovered third-party agents are displayed for developer inspection only and are never executed inside NeuroTalk's live speech recognition, reconstruction, or TTS loops.

---

## Privacy & Security

- **Server-side secret isolation**: `ASSEMBLYAI_API_KEY` and `GEMINI_API_KEY` remain strictly on the backend; the browser receives only `60s` scoped AssemblyAI streaming tokens.
- **Redacted server logs**: `suggestionService.ts` strips API keys and Bearer tokens from error telemetry.
- **Sanitized Wellknown proxy**: Blocks URLs embedded in search queries (`120`-char limit), applies `6s` timeouts and TTL caches, strips invisible/bidi Unicode from third-party text, and allows only `http:` / `https:` links.
- **No external TTS transmission**: Confirmed messages are synthesized locally in the browser; `Clear Transcript` clears active history and audio caches. *(Note: Live audio and transcripts sent to AssemblyAI and Gemini are subject to their respective API data handling.)*

---

## Roadmap

1. Run and commit a complete multi-repetition Engine B TORGO benchmark (`evaluation/run-baseline-vs-updated.ts` + `analyze-baseline-vs-updated.ts`).
2. Conduct accessibility and usability studies with dysarthric speakers, older adults, and speech-language pathologists.
3. Add optional user-specific vocabulary/phrase adaptation while keeping the mandatory user confirmation gate.

---
