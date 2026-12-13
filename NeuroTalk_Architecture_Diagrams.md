# NeuroTalk — Technical Architecture Diagrams

This document provides three verified architectural diagrams for NeuroTalk, derived directly from the finalized codebase (`src/`, `server.ts`, `server/suggestionService.ts`, `server/wellknownService.ts`).

---

## Diagram 1: End-to-End System Architecture

Shows how speech audio, live transcription metadata, reconstruction requests, confirmed messages, local neural voice output, and independent Wellknown discovery flow through NeuroTalk.

```mermaid
flowchart TB
  subgraph Users["Conversation Participants"]
    Partner["Conversation Partner"]
    User["User with Dysarthria"]
  end

  subgraph Browser["Frontend React 19 + TypeScript Client (Vite / Tailwind CSS v4)"]
    Controls["ListeningControls & usePushToReconstruct\nStart Listening (Partner Reply) | Hold to reconstruct (Pointer/Touch/Keyboard)"]
    Mic["Web Audio API + AudioWorklet (pcmWorklet.ts)\n16 kHz Mono PCM16 Capture"]
    Buffer["Continuation Buffer & Speech-Act Gate\n(transcriptProcessing.ts)\n750–1600ms Pause Merge + Role Overrides"]
    ConfirmGate["SuggestionPanel & draftGuard\nSelect / Edit / Reject / Confirm Gate"]
    History["Conversation Transcript & Confirmed Messages\nRaw ASR (Immutable) vs. Confirmed User Turns"]
    KokoroWorker["Kokoro-82M Web Worker (kokoroTtsWorker.ts)\nonnx-community/Kokoro-82M-v1.0-ONNX\nWebGPU (fp32) -> WASM (q8) -> SpeechSynthesis Fallback"]
    AudioOut["Local Browser Audio Playback\nAuto-Play on Confirm, Stop, Cached Replay (24-item Cache)\nVoices: Bella, Heart, Michael, Emma"]
  end

  subgraph Backend["Express Backend (server.ts)"]
    TokenEP["POST /api/streaming-token\nMints 60s Scoped AssemblyAI Token"]
    SuggestEP["POST /api/suggestions\nStrict JSON Validation + Disconnect Abort"]
    EngineB["Reconstruction Engine B (server/suggestionService.ts)\n20s Total / 10s Attempt Budget + Redacted Logging"]
    DiscoverEP["POST /api/discover-tools\nSanitized Input + TTL Cache (5m / 10m)"]
  end

  subgraph External["External APIs (Server-Side Secrets Isolated)"]
    AAI["AssemblyAI Universal Streaming v3\nassemblyai-stt-3-7-realtime"]
    GemPrimary["Gemini Primary\ngemini-3.5-flash-lite"]
    GemFallback["Gemini Fallback\ngemini-4-hydrogen (ThinkingLevel.LOW)"]
    WK["Wellknown Public API\nwellknown.network/api/v1 (Anonymous Read-Only)"]
  end

  Partner -->|"Audio (Partner Reply mode)"| Mic
  User -->|"Hold to speak (Temp Reconstruct)"| Controls
  Controls -->|"Audio capture control"| Mic
  Controls -.->|"Token request"| TokenEP
  TokenEP -.->|"ASSEMBLYAI_API_KEY (server-only)"| AAI
  Mic -->|"Audio stream: 16 kHz PCM16"| AAI
  AAI -->|"Transcript + word timings & confidences"| Buffer
  Buffer -->|"Reconstruction / Reply request + metadata"| SuggestEP
  SuggestEP --> EngineB
  EngineB -->|"Primary inference (GEMINI_API_KEY)"| GemPrimary
  GemPrimary -.->|"On timeout / 503"| GemFallback
  EngineB -->|"1–3 ranked candidates or clarification"| ConfirmGate
  User -->|"Explicit user selection / edit / confirm"| ConfirmGate
  ConfirmGate -->|"Confirmed message"| History
  ConfirmGate -->|"Confirmed message -> Local TTS"| KokoroWorker
  KokoroWorker -->|"Synthesized Float32 audio"| AudioOut

  Controls -.->|"Settings > Developer & Integrations (Collapsed)"| DiscoverEP
  DiscoverEP -->|"Discovery request (Independent branch)"| WK
```

### Key Signal Separation
- **Audio stream**: Browser `AudioWorklet` streams raw `16 kHz` `pcm_s16le` directly to AssemblyAI over WebSocket using a short-lived (`60s` TTL) token.
- **Transcript & metadata**: AssemblyAI emits live partials and finalized turns with word-level `startMs`, `endMs`, and `confidence` values.
- **Confirmed messages**: Nothing enters confirmed user history or triggers Kokoro speech synthesis until the user explicitly confirms a draft.
- **Local vs. External**: Speech recognition and LLM reconstruction rely on external APIs (`AssemblyAI`, `Gemini`); **TTS synthesis runs locally in the browser** via Kokoro-82M Web Worker (or `window.speechSynthesis` fallback).
- **Discovery isolation**: `POST /api/discover-tools` operates solely inside `Settings → Developer & Integrations` and never runs inside the live conversation or TTS pipeline.

---

## Diagram 2: Reconstruction Engine B Workflow

Shows how verbatim ASR, continuation buffering, genuine acoustic cues, Gemini candidate generation, deterministic acoustic validation, 50/50 hybrid ranking, and the user confirmation gate interact—including hard rejection conditions.

```mermaid
flowchart TD
  ASR["Verbatim AssemblyAI Final Turn(s)\n(Immutable raw text)"] --> Buf["Continuation-Aware Buffering\n(stepContinuationBuffer)\nMerges dangling articles, prepositions, cut-off dashes (750–1600ms)"]
  Meta["Genuine Acoustic Metadata\n- speech duration (durationMs)\n- avgWordConfidence & minWordConfidence\n- lowConfidenceWords (< 0.75)\n(No active IPA/phonemes in MVP)"] --> Prompt
  Buf --> Gate{"Local Speech-Act Gate\n(assessReconstructionOpportunity)"}
  Gate -->|"Pure filler ('um', 'uh')"| Skip["Suppress evaluation\n(Keep active targets intact)"]
  Gate -->|"Substantive or fragment"| Prompt["Context-Aware Prompt Construction\n- Prior summary + Partner vs User (confirmed) vs User ASR (unconfirmed)\n- Verbatim ASR + soft_word_range + reliable/uncertain words\n- Anti-expansion & negation preservation instructions"]

  Prompt --> Gemini["Gemini Candidate Generation\ngemini-3.5-flash-lite -> gemini-4-hydrogen fallback\nStructured JSON: candidates, relevanceScore, uncertaintyLevel, clarification"]
  Gemini --> HardCheck{"Deterministic Acoustic Validation\n(evaluateCandidateAcousticFit)"}

  HardCheck -->|"HARD REJECT:\n1. Negation reversal (e.g. dropped 'not'/'don't')\n2. Excessive expansion (words > softMax + 4)\n3. Invalid multi-sentence bloat (>= 3 sentences)"| Rejected["Candidate Discarded"]
  HardCheck -->|"Passes hard bounds"| FitScore["Compute Deterministic Acoustic Fit (0.0–1.0)\n- Soft duration-aware word-count fit\n- High-confidence anchor retention (conf >= 0.75)\n- Unrequested politeness-padding penalty"]

  FitScore --> Rank["Hybrid 50/50 Ranking\nEffective = 0.5 * Gemini Relevance + 0.5 * Acoustic Fit\nDeduplicate -> Top 1–3 Candidates"]
  Rejected --> CheckEmpty{"Any valid candidates\nremaining?"}

  CheckEmpty -->|"No (Fragment or constraint conflict)"| Fallback{"Complete intelligible\ncurrent utterance?"}
  Fallback -->|"Yes"| Preserve["Preserve verbatim utterance as selectable candidate"]
  Fallback -->|"No (e.g. 'I need the')"| Clarify["Return requiresClarification = true\ncandidates = [] (Never put prompt in candidate slot)"]

  Rank --> UI["SuggestionPanel Review"]
  Preserve --> UI
  Clarify --> UI

  UI --> UserAction{"User Control"}
  UserAction -->|"Select / Edit + Stage"| Confirm["Explicit Confirmation Button\n(draftGuard single-confirm lock)"]
  UserAction -->|"Reject / Cancel"| ReturnReply["Discard unconfirmed draft\nReturn to Partner Reply"]
  Confirm --> Speak["Commit User Turn + Local Kokoro TTS Playback\nReturn to Partner Reply"]
```

### Hard Rejection & Ranking Rules (`server/suggestionService.ts`)
- **Negation preservation**: Any candidate reversing polarity relative to `EXPLICIT_PREDICATE_NEGATION_RE` is hard-rejected (`preservesNegation = false`).
- **Length & expansion bounds**: `deriveSoftWordCountBounds()` computes duration-aware bounds; exceeding `softMaxWords + 4` or turning a 1-sentence input into `>= 3` sentences triggers hard rejection (`severelyOverExpanded = true`).
- **50/50 hybrid weighting**: `relevanceScore * 0.5 + acousticCompatibilityScore * 0.5` ensures fluent LLM paraphrases cannot outrank reconstructions that retain reliable spoken anchor words (`confidence >= 0.75`).
- **Politeness padding penalty**: Unrequested filler phrases (`"would like"`, `"please"`, `"thank you"`) are penalized so brief telegraphic intent (e.g., `"Want water."`) stays direct.

---

## Diagram 3: Independent Wellknown Integration

Shows the strict separation between NeuroTalk's optional developer discovery drawer (`Settings → Developer & Integrations`) and the live speech/TTS communication loop.

```mermaid
flowchart LR
  subgraph LivePipeline["Live Assistive Communication Loop (Zero Wellknown Dependency)"]
    direction TB
    LiveLoop["Microphone Audio -> AssemblyAI Streaming v3\n-> Reconstruction Engine B (Gemini)\n-> User Confirmation Gate -> Local Kokoro-82M TTS"]
  end

  subgraph DevDrawer["Settings > Developer & Integrations (Collapsed by Default)"]
    direction TB
    Presets["6 Speech & Language Presets + Optional Keyword\n(All Speech, STT/ASR, Audio, Phoneme, TTS, Semantic)"]
    Cards["Discovered Resource Cards\n- Type (AI agent / MCP server / Tool / API) & Protocol\n- Publisher declared vs Wellknown derived badges\n- Observed reachability (Live / Recently observed / Unavailable / Unknown)\n- Publisher verified vs Unverified ownership"]
  end

  subgraph Proxy["Express Backend (server/wellknownService.ts)"]
    direction TB
    Validate["POST /api/discover-tools\nValidate category, <=120 char query, block URLs in query"]
    Cache["In-Memory TTL Caches\n5m search TTL | 10m agent TTL | 6s timeout"]
    Sanitize["Normalize & Sanitize\nStrip invisible/bidi Unicode, http/https links only, max 5 deduplicated"]
  end

  subgraph WellknownAPI["Wellknown Public API (https://wellknown.network/api/v1)"]
    direction TB
    SearchEP["GET /api/v1/search (Anonymous read access)"]
    AgentEP["GET /api/v1/agents/{id} & /status\n(Selective top-3 detail enrichment)"]
    ResolveEP["POST /api/v1/resolve\n(Optional resolution)"]
  end

  Presets -->|"Explicit user click: Discover Tools"| Validate
  Validate --> Cache
  Cache -->|"On cache miss"| SearchEP
  SearchEP -->|"Top results"| AgentEP
  AgentEP -.-> ResolveEP
  SearchEP --> Sanitize
  AgentEP --> Sanitize
  Sanitize -->|"Normalized provenance payload"| Cards

  LivePipeline -. "Isolated: external agents are NEVER\nexecuted in live speech or TTS pipeline" .- DevDrawer
```

### Provenance & Trust Separation (`server/wellknownService.ts` & `src/components/WellknownDiscoveryPanel.tsx`)
1. **Publisher declared**: Capabilities, descriptions, and endpoint URLs declared by the publisher manifest.
2. **Wellknown derived**: Resource classification (`agent`, `mcp_server`, `tool`, `api`) and normalized protocol/tags inferred by Wellknown.
3. **Wellknown observed**: Live reachability check (`live`, `recently_observed`, `unavailable`, `unknown`) and `lastCheckedAt` timestamp.
4. **Ownership verification**: Explicitly marks whether domain/publisher verification passed (`Publisher verified`) or not (`Unverified ownership`).
