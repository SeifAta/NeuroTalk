import { useEffect, useRef } from "react";
import type { FinalizedUtterance } from "../types/transcription";
import type {
  ConversationRole,
  SpeakerRoleOverrides,
  SuggestionMode,
  UtteranceCaptureModes,
} from "../types/suggestions";

interface FinalizedTranscriptPanelProps {
  utterances: FinalizedUtterance[];
  activeMode?: SuggestionMode;
  utteranceModes?: UtteranceCaptureModes;
  replacedUtteranceKeys?: ReadonlySet<string>;
  roleOverrides?: SpeakerRoleOverrides;
  onToggleUtteranceRole?: (utteranceId: string) => void;
}

export function FinalizedTranscriptPanel({
  utterances,
  activeMode = "reconstruct",
  utteranceModes = {},
  replacedUtteranceKeys,
  roleOverrides = {},
  onToggleUtteranceRole,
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
            Verbatim speech recognition record preserved in chronological order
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
              No finalized utterances yet. Completed speech recognition turns
              appear here verbatim in chronological order.
            </p>
          </div>
        ) : (
          <ol className="divide-y divide-slate-200">
            {utterances.map((item, index) => {
              const turnLabel = `Turn ${String(index + 1).padStart(2, "0")}`;
              const captureMode: SuggestionMode =
                utteranceModes[item.id] ?? activeMode;
              const defaultRole: ConversationRole =
                captureMode === "reconstruct" ? "user" : "speaker";
              const effectiveRole: ConversationRole =
                roleOverrides[item.id] ?? defaultRole;
              const isOverridden = roleOverrides[item.id] !== undefined;
              const isUserRole = effectiveRole === "user";
              const isConfirmedReconstruction = Boolean(
                replacedUtteranceKeys?.has(item.id),
              );

              const roleLabel = isUserRole
                ? isOverridden
                  ? "You (marked manually)"
                  : isConfirmedReconstruction
                    ? "You (ASR · confirmed)"
                    : "You (speech)"
                : isOverridden
                  ? "Partner (marked manually)"
                  : "Partner";

              const toggleButtonText = isOverridden
                ? "Undo"
                : isUserRole
                  ? "Mark as partner"
                  : "Mark as mine";

              const toggleAriaLabel = isOverridden
                ? isUserRole
                  ? `Restore ${turnLabel} to partner speech`
                  : `Restore ${turnLabel} to my speech`
                : isUserRole
                  ? `Mark ${turnLabel} as partner speech`
                  : `Mark ${turnLabel} as my speech`;

              return (
                <li
                  key={item.id}
                  className={`py-4 first:pt-4 last:pb-2 ${
                    isUserRole ? "border-l-2 border-l-blue-600 pl-3" : ""
                  }`}
                >
                  <div className="flex flex-wrap items-center justify-between gap-2 mb-1.5">
                    <div className="flex items-center gap-2 text-xs text-slate-500">
                      <span className="font-mono-tabular font-semibold text-slate-700">
                        {turnLabel}
                      </span>
                      <span aria-hidden="true">·</span>
                      <time className="font-mono-tabular">{item.timestamp}</time>
                      <span aria-hidden="true">·</span>
                      <span
                        className={
                          isUserRole
                            ? "font-semibold text-blue-800"
                            : "text-slate-600"
                        }
                      >
                        {roleLabel}
                      </span>
                    </div>

                    {onToggleUtteranceRole && (
                      <button
                        type="button"
                        onClick={() => onToggleUtteranceRole(item.id)}
                        aria-label={toggleAriaLabel}
                        className="text-xs font-medium text-slate-600 hover:text-blue-800 underline underline-offset-2 px-1.5 py-1 rounded focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-blue-700 cursor-pointer"
                      >
                        {toggleButtonText}
                      </button>
                    )}
                  </div>
                  <p className="text-lg leading-relaxed text-slate-900 break-words">
                    {item.text}
                  </p>
                </li>
              );
            })}
          </ol>
        )}
        <div ref={endRef} />
      </div>
    </section>
  );
}

