import type { ListeningStatus } from "../types/transcription";

interface LiveTranscriptPanelProps {
  status: ListeningStatus;
  partialTranscript: string;
}

export function LiveTranscriptPanel({
  status,
  partialTranscript,
}: LiveTranscriptPanelProps) {
  const isListening = status === "listening";
  const isConnecting =
    status === "requesting_permission" || status === "connecting";

  return (
    <section
      aria-labelledby="live-transcription-heading"
      className="bg-white border border-slate-200 rounded-xl p-6 flex flex-col min-h-[280px] lg:min-h-[440px]"
    >
      <div className="flex items-baseline justify-between gap-4 pb-4 border-b border-slate-200">
        <div>
          <h2
            id="live-transcription-heading"
            className="text-lg font-semibold text-slate-900 tracking-tight"
          >
            Live Transcription
          </h2>
          <p className="text-sm text-slate-600 mt-0.5">
            Partial speech updates in real time as the speaker talks
          </p>
        </div>

        <span className="text-xs font-medium text-slate-600 whitespace-nowrap shrink-0">
          {isListening
            ? "Listening · English"
            : isConnecting
              ? "Preparing stream"
              : "Standby"}
        </span>
      </div>

      <div
        className="flex-1 pt-5 flex flex-col justify-between"
        aria-live="polite"
        aria-atomic="true"
      >
        {partialTranscript ? (
          <p className="text-xl sm:text-2xl leading-relaxed font-medium text-slate-900 break-words">
            {partialTranscript}
          </p>
        ) : (
          <div className="my-auto py-8">
            <p className="text-lg text-slate-500 leading-relaxed">
              {isListening
                ? "Listening for English speech. Words will appear here as soon as someone begins speaking."
                : isConnecting
                  ? "Opening microphone and secure streaming session…"
                  : "Press Start Listening to begin capturing live English speech."}
            </p>
          </div>
        )}

        <div className="pt-4 mt-6 border-t border-slate-100 flex items-center justify-between text-xs text-slate-500">
          <span>Utterance status</span>
          <span>
            {partialTranscript
              ? "In progress — waiting for speaker pause"
              : isListening
                ? "Waiting for speech"
                : "Microphone off"}
          </span>
        </div>
      </div>
    </section>
  );
}
