import { useCallback, useEffect, useState } from "react";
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
  const [env, setEnv] = useState<EnvironmentSnapshot | null>(null);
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

    console.info("[NeuroTalk MicDiagnostics] Environment snapshot:", snapshot);
    setEnv(snapshot);
    return snapshot;
  }, []);

  useEffect(() => {
    void refreshEnvironment();
  }, [refreshEnvironment]);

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
      console.error("[NeuroTalk MicDiagnostics] Error:", missingResult);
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
      console.error("[NeuroTalk MicDiagnostics] DOMException captured:", {
        name: errorName,
        message: errorMessage,
        environment: updated,
        rawError: err,
      });
      setResult(failureResult);
    } finally {
      setIsTesting(false);
    }
  }, [refreshEnvironment]);

  return (
    <section
      aria-labelledby="mic-diagnostics-heading"
      className="bg-white border border-slate-200 rounded-xl p-5 sm:p-6 space-y-4"
    >
      <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-3 pb-4 border-b border-slate-200">
        <div>
          <h2
            id="mic-diagnostics-heading"
            className="text-base font-semibold text-slate-900"
          >
            Microphone Permission Diagnostics
          </h2>
          <p className="text-sm text-slate-600 mt-0.5">
            Inspects runtime context, iframe Permissions Policy, and actual{" "}
            <code className="font-mono-tabular text-xs">getUserMedia()</code>{" "}
            DOMException output
          </p>
        </div>

        <button
          type="button"
          onClick={() => void runPermissionCheck()}
          disabled={isTesting}
          className="inline-flex items-center justify-center gap-2 min-h-11 px-4 py-2.5 rounded-lg text-sm font-semibold text-white bg-slate-900 hover:bg-slate-800 disabled:bg-slate-300 disabled:text-slate-600 transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-slate-900 whitespace-nowrap shrink-0 cursor-pointer"
        >
          <Play className="w-4 h-4 shrink-0" aria-hidden="true" />
          <span>
            {isTesting ? "Running check…" : "Test Microphone Permission"}
          </span>
        </button>
      </div>

      {env && (
        <dl className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-x-6 gap-y-3 text-sm">
          <div>
            <dt className="text-xs text-slate-500">window.isSecureContext</dt>
            <dd className="font-mono-tabular text-slate-900 mt-0.5">
              {String(env.isSecureContext)}
            </dd>
          </div>
          <div>
            <dt className="text-xs text-slate-500">Embedded in iframe</dt>
            <dd className="font-mono-tabular text-slate-900 mt-0.5">
              {String(env.inIframe)}
            </dd>
          </div>
          <div>
            <dt className="text-xs text-slate-500">navigator.mediaDevices</dt>
            <dd className="font-mono-tabular text-slate-900 mt-0.5">
              {env.hasMediaDevices ? "defined" : "undefined"} (getUserMedia:{" "}
              {env.hasGetUserMedia ? "available" : "unavailable"})
            </dd>
          </div>
          <div>
            <dt className="text-xs text-slate-500">
              permissions.query(microphone)
            </dt>
            <dd className="font-mono-tabular text-slate-900 mt-0.5">
              {env.permissionQueryState}
            </dd>
          </div>
          <div className="sm:col-span-2">
            <dt className="text-xs text-slate-500">
              Frame Permissions Policy (microphone)
            </dt>
            <dd className="font-mono-tabular text-slate-900 mt-0.5">
              {env.permissionsPolicyAllowsMic}
            </dd>
          </div>
        </dl>
      )}

      {result && (
        <div
          role="status"
          className={`rounded-lg border p-4 text-sm ${
            result.status === "success"
              ? "bg-emerald-50 border-emerald-200 text-emerald-950"
              : "bg-red-50 border-red-200 text-red-950"
          }`}
        >
          <div className="flex items-start gap-2.5">
            {result.status === "success" ? (
              <CheckCircle2
                className="w-5 h-5 text-emerald-700 shrink-0 mt-0.5"
                aria-hidden="true"
              />
            ) : (
              <AlertCircle
                className="w-5 h-5 text-red-700 shrink-0 mt-0.5"
                aria-hidden="true"
              />
            )}
            <div className="min-w-0 space-y-1.5">
              {result.status === "error" ? (
                <>
                  <p className="font-semibold">
                    DOMException.name:{" "}
                    <span className="font-mono-tabular">
                      {result.errorName}
                    </span>
                  </p>
                  <p>
                    <span className="font-semibold">DOMException.message:</span>{" "}
                    <span className="font-mono-tabular break-all">
                      {result.errorMessage || "(empty string)"}
                    </span>
                  </p>
                </>
              ) : (
                <p className="font-semibold">
                  getUserMedia() succeeded and immediately released tracks
                </p>
              )}
              <p className="text-slate-800">{result.diagnosis}</p>
            </div>
          </div>
        </div>
      )}
    </section>
  );
}
