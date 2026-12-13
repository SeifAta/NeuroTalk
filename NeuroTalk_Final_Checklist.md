# NeuroTalk — Final Submission & Rehearsal Checklist

---

## P0 — Submission Blockers
- [ ] **Public GitHub Repository**: Push latest codebase (`NeuroTalk_README.md` copied/renamed to `README.md` in GitHub repo if desired) and verify repository visibility is **Public**.
- [ ] **Working Application URL**: Verify the live hosted URL responds cleanly (`200 OK` on `/api/health`) and `ASSEMBLYAI_API_KEY` + `GEMINI_API_KEY` secrets are active in deployment settings.
  - Known workspace Dev URL: `https://ais-dev-ebmnhu4bhh5wfinydkbgxh-554501459266.europe-west2.run.app`
  - Known workspace Shared URL: `https://ais-pre-ebmnhu4bhh5wfinydkbgxh-554501459266.europe-west2.run.app`
- [ ] **Demo Video (`2:30–2:45`)**: Recorded cleanly at 1080p with audible microphone + Kokoro TTS audio, uploaded/accessible, and checked end-to-end without playback errors.
- [ ] **Pitch Deck (`NeuroTalk_Pitch_Deck.pptx`)**: Exported/uploaded (PPTX or PDF) with 9 slides verified visually for alignment, contrast, and zero clipped text.
- [ ] **Submission Form Fields**: Title (`NeuroTalk`), Short Description + Extended Description (from `NeuroTalk_Submission_Description.md`), Demo Video URL, App URL, Repo URL.
- [ ] **Track Selection & Tags**:
  - Main Track: **Specialized AI Agents**
  - Special Track: **Human+Tech Week**
  - Sponsor Award: **Best Use of Wellknown Technology**
- [ ] **Final Submission Verification**: Confirm upload preview before deadline; test every public link in an incognito browser window.

---

## P1 — Important
- [ ] **README & Architecture Diagrams**: Include `NeuroTalk_README.md` and `NeuroTalk_Architecture_Diagrams.md` cleanly in the repository (or link architecture diagrams from `README.md`).
- [ ] **Genuine Application Screenshots**: Capture crisp screenshots on the demo machine (Light & Dark main studio, active `Hold to reconstruct` / candidate editing, `Confirmed Messages` speaking state, and `Settings → Developer & Integrations` Wellknown results) and paste into slides 4, 6, and 7 of `NeuroTalk_Pitch_Deck.pptx` if desired.
- [ ] **Evaluation Documentation**: Verify `evaluation/results/pilot-summary-2026-12-12T18-22-50-445Z.json` and `evaluation/run-baseline-vs-updated.ts` match all stated numbers (`169/170` tests, `32.58%` TORGO pilot WER, exploratory multi-rep Engine B bounds).
- [ ] **Wellknown Live Test**: Confirm `POST /api/discover-tools` returns live results on the demo network before recording.
- [ ] **No Committed Secrets**: Run `git status` / inspect `.gitignore` to confirm `.env` is ignored and no `ASSEMBLYAI_API_KEY` or `GEMINI_API_KEY` appears anywhere in committed files.

---

## P2 — Optional Polish
- [ ] **Extra UI Screenshots**: Dark-mode vs. Light-mode comparison screenshot for judge attachments.
- [ ] **Additional Technical Docs**: Attach `NeuroTalk_Judge_QA.md` internally for presenter prep before live Q&A.
- [ ] **Fallback Clip Capture**: Record a genuine backup reconstruction clip during rehearsal (using real live app output, never fabricated UI) in case of transient Wi-Fi drops during final take.

---

## Recording-Machine Pre-Flight Rehearsal Checklist

Execute these steps on the actual demo machine immediately before recording:

1. **Environment & Backend Startup**
   - Confirm `.env` contains valid `ASSEMBLYAI_API_KEY` and `GEMINI_API_KEY` with active credits/quota.
   - Start server (`npm run dev` on port `3000`) or open the deployed Shared App URL and hard-refresh (`Ctrl+Shift+R`).
   - Verify `/api/health` returns `{"ok": true, ...}` and header status shows `Ready · Partner Reply`.
2. **Microphone Setup Check**
   - Open **Settings**, click **Test Microphone**, grant browser permission, and verify input succeeds.
   - Use headphones or position speakers so Kokoro TTS playback does not feed back into the mic while `Start Listening` is active.
3. **Kokoro-82M Preload & Audible Playback**
   - Wait until **Settings → Voice Playback Engine** reports **Local Kokoro-82M voice ready** (`WebGPU` or `WASM`)—never record during first-time model download.
   - Select preferred English voice (`Bella (US)`, `Heart (US)`, `Michael (US)`, or `Emma (UK)`).
   - Run one rehearsal confirmation before recording to unlock browser autoplay and confirm speaker volume balances cleanly in your screen-capture software.
4. **Partner Reply Rehearsal**
   - Click **Start Listening**, speak the partner prompt (`"Hey, how are you feeling? Would you like some tea or water?"`), and verify the `Partner` turn + 3 reply cards appear cleanly.
5. **Hold-to-Reconstruct Rehearsal**
   - Press and hold **Hold to reconstruct** (`~2–3s`), speak a short rehearsable test phrase (e.g., `"Want water, no ice"`), release, and confirm transition `Listening to you…` → `Reconstructing your message…` → ranked candidate cards.
6. **Candidate Edit, Confirm, Stop & Replay**
   - Click **Edit** on Candidate 1, tweak one word, click **Stage Edited Draft**, then click **Confirm Intended Message**.
   - Verify automatic playback starts (`Speaking…`), click **Stop**, then click **Replay** to demonstrate instant cached audio playback.
7. **Wellknown Live Discovery**
   - Open **Settings** → expand **Developer & Integrations** → select `Speech Recognition (STT / ASR)` → click **Discover Tools**.
   - Verify live Wellknown cards appear showing `Publisher declared`, `Wellknown derived`, and `Live (reachability verified)` / observed status.
8. **Clean Final State Before Rolling**
   - Close **Settings**, click **Clear Transcript**, verify chosen theme (`Light` or `Dark`) is active, hide desktop notifications/bookmarks bar, and start recording.
