import { useEffect, useRef } from "react";
import type { FinalizedUtterance } from "../types/transcription";

interface FinalizedTranscriptPanelProps {
  utterances: FinalizedUtterance[];
}

export function FinalizedTranscriptPanel({
  utterances,
}: FinalizedTranscriptPanelProps) {
  const endRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: "smooth", block: "end" });
  }, [utterances.length]);

  return (
    <section
      aria-labelledby="finalized-transcript-heading"
      className="bg-white border border-slate-200 rounded-xl p-6 flex flex-col min-h-[340px] lg:min-h-[440px]"
    >
      <div className="flex items-baseline justify-between gap-4 pb-4 border-b border-slate-200">
        <div>
          <h2
            id="finalized-transcript-heading"
            className="text-lg font-semibold text-slate-900 tracking-tight"
          >
            Finalized Transcript
          </h2>
          <p className="text-sm text-slate-600 mt-0.5">
            Completed utterances preserved in chronological order
          </p>
        </div>

        <span className="text-xs font-mono-tabular text-slate-600 whitespace-nowrap shrink-0">
          {utterances.length}{" "}
          {utterances.length === 1 ? "utterance" : "utterances"}
        </span>
      </div>

      <div className="flex-1 overflow-y-auto max-h-[54vh] lg:max-h-[520px] pr-1">
        {utterances.length === 0 ? (
          <div className="h-full min-h-[220px] flex flex-col justify-center py-8">
            <p className="text-base text-slate-600 leading-relaxed max-w-prose">
              No finalized utterances yet. When the speaker finishes a phrase or
              sentence, the formatted transcript entry is appended here in order.
            </p>
          </div>
        ) : (
          <ol className="divide-y divide-slate-200">
            {utterances.map((item, index) => (
              <li key={item.id} className="py-4 first:pt-4 last:pb-2">
                <div className="flex items-center gap-2 text-xs text-slate-500 mb-1.5">
                  <span className="font-mono-tabular font-semibold text-slate-700">
                    Turn {String(index + 1).padStart(2, "0")}
                  </span>
                  <span aria-hidden="true">·</span>
                  <time className="font-mono-tabular">{item.timestamp}</time>
                </div>
                <p className="text-lg leading-relaxed text-slate-900 break-words">
                  {item.text}
                </p>
              </li>
            ))}
          </ol>
        )}
        <div ref={endRef} />
      </div>
    </section>
  );
}
