import { useCallback, useState } from "react";
import { AlertCircle, CheckCircle2, Play } from "lucide-react";

interface EnvironmentSnapshot {
  isSecureContext: boolean;
  inIframe: boolean;
  hasMediaDevices: boolean;
  hasGetUserMedia: boolean;
  permissionsPolicyAllowsMic: string;
  permissionQueryState: string;
}

interface GetUserMediaCaptureResult {
  status: "success" | "error";
  errorName: string | null;
  errorMessage: string | null;
  diagnosis: string;
}

type PolicyAwareDocument = Document & {
  featurePolicy?: { allowsFeature?: (feature: string) => boolean };
  permissionsPolicy?: { allowsFeature?: (feature: string) => boolean };
};

function readPolicySupport(): string {
  const doc = document as PolicyAwareDocument;
  const checker =
    doc.permissionsPolicy?.allowsFeature ?? doc.featurePolicy?.allowsFeature;
  if (typeof checker !== "function") {
    return "API not supported in this browser";
  }
  try {
    const contextObj = doc.permissionsPolicy ?? doc.featurePolicy;
    const allowed = checker.call(contextObj, "microphone");
    return allowed ? "Allowed (true)" : "Blocked by Permissions Policy (false)";
  } catch (err) {
    return `Check failed: ${err instanceof Error ? err.message : String(err)}`;
  }
}

function diagnoseFailure(
  env: EnvironmentSnapshot,
  errorName: string,
  errorMessage: string,
): string {
  if (!env.isSecureContext) {
    return "Insecure context (window.isSecureContext === false): getUserMedia requires HTTPS or localhost.";
  }
  if (!env.hasMediaDevices || !env.hasGetUserMedia) {
    return "Browser API unavailable: navigator.mediaDevices.getUserMedia is missing.";
  }
  if (
    env.inIframe &&
    env.permissionsPolicyAllowsMic.includes("Blocked by Permissions Policy")
  ) {
    return "Preview iframe Permissions Policy: The embedding iframe does not allow 'microphone' (likely because requestFramePermissions in metadata.json does not include 'microphone').";
  }
  if (
    errorName === "NotAllowedError" ||
    errorName === "PermissionDeniedError" ||
    errorName === "SecurityError"
  ) {
    if (errorMessage.toLowerCase().includes("policy")) {
      return "Iframe Permissions Policy: The embedding frame policy explicitly blocked microphone access.";
    }
    if (env.inIframe && env.permissionQueryState === "denied") {
      return "Blocked by browser site settings or preview iframe Permissions Policy (state is 'denied' inside iframe).";
    }
    return "Browser permission denial: The browser or user blocked microphone access for this origin.";
  }
  if (errorName === "NotFoundError" || errorName === "DevicesNotFoundError") {
    return "Hardware/OS issue: No microphone device was found by the browser.";
  }
  if (errorName === "NotReadableError" || errorName === "TrackStartError") {
    return "Hardware/OS issue: Microphone exists but could not be opened (busy or OS-level block).";
  }
  return `Runtime error (${errorName}): Inspect the exact DOMException message and browser console.`;
}

export function MicDiagnostics() {
  const [isTesting, setIsTesting] = useState(false);
  const [result, setResult] = useState<GetUserMediaCaptureResult | null>(null);

  const refreshEnvironment = useCallback(async () => {
    const isSecureContext = window.isSecureContext;
    const inIframe = window.self !== window.top;
    const hasMediaDevices = Boolean(navigator.mediaDevices);
    const hasGetUserMedia = Boolean(navigator.mediaDevices?.getUserMedia);
    const permissionsPolicyAllowsMic = readPolicySupport();

    let permissionQueryState = "navigator.permissions.query unavailable";
    if (navigator.permissions?.query) {
      try {
        const permStatus = await navigator.permissions.query({
          name: "microphone" as PermissionName,
        });
        permissionQueryState = permStatus.state;
      } catch (err) {
        const domErr = err as { name?: string; message?: string };
        permissionQueryState = `Query threw ${domErr?.name ?? "Error"}: ${domErr?.message ?? String(err)}`;
      }
    }

    const snapshot: EnvironmentSnapshot = {
      isSecureContext,
      inIframe,
      hasMediaDevices,
      hasGetUserMedia,
      permissionsPolicyAllowsMic,
      permissionQueryState,
    };

    return snapshot;
  }, []);

  const runPermissionCheck = useCallback(async () => {
    setIsTesting(true);
    const snapshot = await refreshEnvironment();

    if (!snapshot.hasGetUserMedia) {
      const missingResult: GetUserMediaCaptureResult = {
        status: "error",
        errorName: "UnsupportedError",
        errorMessage: "navigator.mediaDevices.getUserMedia is not available.",
        diagnosis: diagnoseFailure(
          snapshot,
          "UnsupportedError",
          "navigator.mediaDevices.getUserMedia is not available.",
        ),
      };
      console.warn("[NeuroTalk MicDiagnostics] Error:", missingResult);
      setResult(missingResult);
      setIsTesting(false);
      return;
    }

    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: {
          channelCount: 1,
          echoCancellation: true,
          noiseSuppression: true,
          autoGainControl: true,
        },
      });
      for (const track of stream.getTracks()) {
        track.stop();
      }
      const updated = await refreshEnvironment();
      const successResult: GetUserMediaCaptureResult = {
        status: "success",
        errorName: null,
        errorMessage: null,
        diagnosis: `Microphone access succeeded (permission state: ${updated.permissionQueryState}).`,
      };
      console.info("[NeuroTalk MicDiagnostics] Success:", successResult);
      setResult(successResult);
    } catch (err: unknown) {
      const domErr = err as { name?: string; message?: string } | undefined;
      const errorName = domErr?.name ?? "UnknownError";
      const errorMessage = domErr?.message ?? String(err);
      const updated = await refreshEnvironment();
      const failureResult: GetUserMediaCaptureResult = {
        status: "error",
        errorName,
        errorMessage,
        diagnosis: diagnoseFailure(updated, errorName, errorMessage),
      };
      console.warn("[NeuroTalk MicDiagnostics] DOMException captured:", {
        name: errorName,
        message: errorMessage,
        environment: updated,
      });
      setResult(failureResult);
    } finally {
      setIsTesting(false);
    }
  }, [refreshEnvironment]);

  return (
    <div aria-labelledby="mic-diagnostics-heading" className="space-y-4">
      <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-3">
        <div>
          <h3
            id="mic-diagnostics-heading"
            className="text-base font-semibold text-[#0B1B36] dark:text-slate-100"
          >
            Microphone Setup Check
          </h3>
          <p className="text-sm text-slate-600 dark:text-slate-400 mt-0.5">
            Verify browser permissions and audio input availability
          </p>
        </div>

        <button
          type="button"
          onClick={() => void runPermissionCheck()}
          disabled={isTesting}
          className="inline-flex items-center justify-center gap-2 min-h-12 px-5 py-2.5 rounded-xl text-base font-semibold text-white bg-[#0B1B36] hover:bg-[#13294B] dark:bg-[#2563EB] dark:hover:bg-[#3B82F6] disabled:bg-slate-300 dark:disabled:bg-slate-800 disabled:text-slate-600 dark:disabled:text-slate-500 transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#1D4ED8] whitespace-nowrap shrink-0 cursor-pointer"
        >
          <Play className="w-4 h-4 shrink-0" aria-hidden="true" />
          <span>
            {isTesting ? "Checking microphone…" : "Test Microphone"}
          </span>
        </button>
      </div>

      {result && (
        <div
          role="status"
          className={`rounded-xl border p-4 text-base ${
            result.status === "success"
              ? "bg-emerald-50 dark:bg-emerald-950/60 border-emerald-300 dark:border-emerald-700/60 text-emerald-950 dark:text-emerald-100"
              : "bg-red-50 dark:bg-red-950/50 border-red-200 dark:border-red-800/70 text-red-950 dark:text-red-100"
          }`}
        >
          <div className="flex items-start gap-3">
            {result.status === "success" ? (
              <CheckCircle2
                className="w-5 h-5 text-emerald-700 dark:text-emerald-400 shrink-0 mt-0.5"
                aria-hidden="true"
              />
            ) : (
              <AlertCircle
                className="w-5 h-5 text-red-700 dark:text-red-400 shrink-0 mt-0.5"
                aria-hidden="true"
              />
            )}
            <div className="min-w-0 space-y-1">
              {result.status === "error" ? (
                <p className="font-semibold">
                  {result.errorName}:{" "}
                  <span className="font-normal">
                    {result.errorMessage || "Microphone permission error"}
                  </span>
                </p>
              ) : (
                <p className="font-semibold">
                  Microphone access succeeded and is ready for use
                </p>
              )}
              <p className="text-slate-800 dark:text-slate-200">
                {result.diagnosis}
              </p>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
