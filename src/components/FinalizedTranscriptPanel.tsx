import { useEffect, useRef } from "react";
import { MessageSquare, User } from "lucide-react";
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
  embedded?: boolean;
  onToggleUtteranceRole?: (utteranceId: string) => void;
}

export function FinalizedTranscriptPanel({
  utterances,
  activeMode = "reply",
  utteranceModes = {},
  replacedUtteranceKeys,
  roleOverrides = {},
  embedded = false,
  onToggleUtteranceRole,
}: FinalizedTranscriptPanelProps) {
  const endRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: "smooth", block: "end" });
  }, [utterances.length]);

  return (
    <section
      aria-labelledby="finalized-transcript-heading"
      className={
        embedded
          ? "p-5 sm:p-6 flex flex-col h-full min-h-[340px] lg:min-h-[540px] transition-colors duration-200"
          : "bg-white dark:bg-[#0C172B] border border-[#DCE4EF] dark:border-[#1E3254] rounded-2xl p-5 sm:p-6 flex flex-col min-h-[340px] lg:min-h-[540px] transition-colors duration-200"
      }
    >
      <div className="flex items-baseline justify-between gap-4 pb-4 border-b border-[#E6EDF6] dark:border-[#192B4A]">
        <div>
          <h2
            id="finalized-transcript-heading"
            className="text-xl font-semibold text-[#0B1B36] dark:text-slate-100 tracking-tight"
          >
            Conversation History
          </h2>
          <p className="text-base text-slate-600 dark:text-slate-400 mt-0.5">
            Raw speech recognition record in chronological order
          </p>
        </div>

        <span className="text-sm font-mono-tabular font-medium text-slate-600 dark:text-slate-400 whitespace-nowrap shrink-0">
          {utterances.length}{" "}
          {utterances.length === 1 ? "turn" : "turns"}
        </span>
      </div>

      <div className="flex-1 overflow-y-auto max-h-[58vh] lg:max-h-[720px] -mx-5 sm:-mx-6">
        {utterances.length === 0 ? (
          <div className="h-full min-h-[240px] flex flex-col justify-center px-5 sm:px-6 py-6">
            <p className="text-[17px] text-slate-600 dark:text-slate-300 leading-relaxed max-w-prose">
              Completed speech turns appear here so you can review who spoke,
              correct speaker attribution if needed, and keep track of the
              conversation.
            </p>
          </div>
        ) : (
          <ol className="divide-y divide-[#E4ECF6] dark:divide-[#172847]">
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
                    : "You (raw speech)"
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
                  className={`px-5 sm:px-6 py-4 transition-colors ${
                    isUserRole
                      ? "bg-[#EFF5FF]/85 dark:bg-[#102242]/80"
                      : "bg-transparent hover:bg-[#F3F7FD] dark:hover:bg-[#0D1A32]"
                  }`}
                >
                  <div className="flex flex-wrap items-center justify-between gap-2 mb-1.5">
                    <div className="flex flex-wrap items-center gap-2 text-sm text-slate-600 dark:text-slate-400">
                      <span
                        className={`inline-flex items-center gap-1.5 font-semibold ${
                          isUserRole
                            ? "text-[#1D4ED8] dark:text-cyan-300"
                            : "text-[#0B1B36] dark:text-slate-200"
                        }`}
                      >
                        {isUserRole ? (
                          <User className="w-4 h-4 shrink-0" aria-hidden="true" />
                        ) : (
                          <MessageSquare
                            className="w-4 h-4 shrink-0 text-slate-600 dark:text-slate-400"
                            aria-hidden="true"
                          />
                        )}
                        <span>{roleLabel}</span>
                      </span>
                      <span aria-hidden="true">·</span>
                      <span className="font-mono-tabular text-slate-600 dark:text-slate-400">
                        {turnLabel}
                      </span>
                      <span aria-hidden="true">·</span>
                      <time className="font-mono-tabular text-slate-600 dark:text-slate-400">
                        {item.timestamp}
                      </time>
                    </div>

                    {onToggleUtteranceRole && (
                      <button
                        type="button"
                        onClick={() => onToggleUtteranceRole(item.id)}
                        aria-label={toggleAriaLabel}
                        className="inline-flex items-center justify-center min-h-11 px-3.5 py-2 rounded-lg text-sm font-semibold text-slate-700 dark:text-slate-200 bg-white dark:bg-[#11213D] border border-slate-300 dark:border-[#243B63] hover:bg-slate-50 dark:hover:bg-[#172C50] hover:text-slate-900 dark:hover:text-white transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#1D4ED8] whitespace-nowrap shrink-0 cursor-pointer"
                      >
                        {toggleButtonText}
                      </button>
                    )}
                  </div>
                  <p className="text-lg leading-relaxed text-[#0B1B36] dark:text-slate-100 break-words">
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
