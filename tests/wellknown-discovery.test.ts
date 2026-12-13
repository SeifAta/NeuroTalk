import test from "node:test";
import assert from "node:assert/strict";
import React from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { createApiApp } from "../server.ts";
import {
  normalizeSearchHit,
  sanitizePublicHttpUrl,
  sanitizeUntrustedText,
  validateDiscoverToolsPayload,
  WellknownDiscoveryService,
} from "../server/wellknownService.ts";
import App from "../src/App.tsx";
import { WellknownDiscoveryPanel } from "../src/components/WellknownDiscoveryPanel.tsx";
import type { DiscoverToolsResponse } from "../src/types/wellknown.ts";

async function withTestServer<T>(
  app: ReturnType<typeof createApiApp>,
  fn: (baseUrl: string) => Promise<T>,
): Promise<T> {
  const server = await new Promise<import("node:http").Server>((resolve) => {
    const s = app.listen(0, "127.0.0.1", () => resolve(s));
  });
  try {
    const addr = server.address() as import("node:net").AddressInfo;
    return await fn(`http://127.0.0.1:${addr.port}`);
  } finally {
    await new Promise<void>((resolve) => server.close(() => resolve()));
  }
}

test("WK.1 validateDiscoverToolsPayload enforces allowlists and blocks arbitrary URLs", () => {
  const validCat = validateDiscoverToolsPayload({
    category: "speech_recognition",
    limit: 3,
    includeResolve: true,
  });
  assert.equal(validCat.ok, true);
  if (validCat.ok) {
    assert.equal(validCat.value.category, "speech_recognition");
    assert.equal(validCat.value.limit, 3);
    assert.equal(validCat.value.capabilityParam, "media.speech-recognition");
    assert.equal(validCat.value.includeResolve, true);
  }

  const validCustom = validateDiscoverToolsPayload({
    category: "all_speech",
    query: "phonetic pronunciation coach",
  });
  assert.equal(validCustom.ok, true);
  if (validCustom.ok) {
    assert.equal(validCustom.value.query, "phonetic pronunciation coach");
    assert.equal(validCustom.value.categoryParam, undefined);
  }

  const ssrfAttempt = validateDiscoverToolsPayload({
    query: "https://169.254.169.254/latest/meta-data",
  });
  assert.equal(ssrfAttempt.ok, false);
  if (!ssrfAttempt.ok) {
    assert.equal(ssrfAttempt.status, 400);
    assert.equal(ssrfAttempt.code, "INVALID_DISCOVERY_REQUEST");
  }

  const badCategory = validateDiscoverToolsPayload({
    category: "arbitrary_category",
  });
  assert.equal(badCategory.ok, false);

  const badLimit = validateDiscoverToolsPayload({
    category: "speech_synthesis",
    limit: 50,
  });
  assert.equal(badLimit.ok, false);
});

test("WK.2 sanitizes untrusted third-party text, blocks unsafe endpoint schemes, and separates provenance", () => {
  const dirty = "Hello\u202E\u200B\u0007 world\u{E0041}!";
  assert.equal(sanitizeUntrustedText(dirty), "Hello world !");
  assert.equal(sanitizePublicHttpUrl("javascript:alert(1)"), null);
  assert.equal(sanitizePublicHttpUrl("data:text/html,hi"), null);
  assert.equal(
    sanitizePublicHttpUrl("https://spoken.md/mcp"),
    "https://spoken.md/mcp",
  );

  const hitWithPackageEndpoint = normalizeSearchHit({
    id: "ag_test123",
    handle: "mac-voice-mcp",
    name: "mac-voice-mcp",
    kind: "mcp_server",
    summary: "Local macOS TTS tool",
    publisherName: "demo",
    protocols: ["mcp"],
    status: "unknown",
    claimVerified: false,
    primaryEndpointUrl: "npm:mac-voice-mcp",
    capabilities: [
      {
        slug: "media.speech-recognition",
        name: "Speech Recognition",
        provenance: "declared",
      },
      {
        slug: "media.speech-synthesis",
        name: "Speech Synthesis",
        confidence: 0.91,
        provenance: "derived",
      },
    ],
  });

  assert.ok(hitWithPackageEndpoint);
  assert.equal(hitWithPackageEndpoint.endpointUrl, null);
  assert.equal(hitWithPackageEndpoint.endpointDisplay, "npm:mac-voice-mcp");
  assert.equal(hitWithPackageEndpoint.declaredCapabilities.length, 1);
  assert.equal(hitWithPackageEndpoint.derivedCapabilities.length, 1);
  assert.equal(hitWithPackageEndpoint.publisherVerified, false);
});

test("WK.3 WellknownDiscoveryService deduplicates, enriches, caches, and handles errors gracefully", async () => {
  const calls: string[] = [];
  let fakeNow = 1_700_000_000_000;

  const mockFetch: typeof fetch = async (input) => {
    const url = typeof input === "string" ? input : input.toString();
    calls.push(url);

    if (url.includes("/api/v1/search")) {
      return new Response(
        JSON.stringify({
          total: 2,
          count: 2,
          results: [
            {
              id: "ag_k8unvx6gtjbz",
              handle: "spoken-mcp",
              name: "Spoken MCP server",
              kind: "mcp_server",
              summary: "Podcast transcript tool",
              publisherName: "spoken.md",
              protocols: ["mcp"],
              status: "live",
              statusReason: "Responded 2h ago.",
              lastObservedOkAt: null,
              claimVerified: true,
              primaryEndpointUrl: "https://spoken.md/mcp",
              capabilities: [
                {
                  slug: "media.speech-recognition",
                  name: "Speech Recognition",
                  provenance: "declared",
                },
              ],
              score: 0.9,
            },
            // Duplicate endpoint should be deduplicated
            {
              id: "ag_dup999",
              handle: "spoken-dup",
              name: "Duplicate Spoken",
              kind: "mcp_server",
              protocols: ["mcp"],
              status: "live",
              claimVerified: false,
              primaryEndpointUrl: "https://spoken.md/mcp",
              capabilities: [],
            },
          ],
        }),
        { status: 200, headers: { "content-type": "application/json" } },
      );
    }

    if (url.endsWith("/api/v1/agents/ag_k8unvx6gtjbz")) {
      return new Response(
        JSON.stringify({
          id: "ag_k8unvx6gtjbz",
          declared: {
            tools: ["get_transcript", "search_podcasts"],
          },
          derived: {
            capabilities: [
              {
                slug: "data.search",
                name: "Search",
                confidence: 0.77,
                provenance: "derived",
              },
            ],
          },
          observed: {
            status: "live",
            statusReason: "Responded 2h ago.",
            lastProbedAt: null,
            lastOkAt: null,
          },
          verification: {
            claimed: true,
            claimedAt: "2026-10-05T14:11:19.201Z",
          },
          provenance: {
            sources: [{ source: "mcp_registry", fetchedAt: "2026-12-12T00:00:00Z" }],
          },
        }),
        { status: 200, headers: { "content-type": "application/json" } },
      );
    }

    if (url.includes("/api/v1/agents/ag_k8unvx6gtjbz/status")) {
      return new Response(
        JSON.stringify({
          status: "live",
          statusReason: "Responded 1h ago.",
          lastProbedAt: "2026-12-13T10:00:00Z",
          lastOkAt: "2026-12-13T10:00:00Z",
        }),
        { status: 200, headers: { "content-type": "application/json" } },
      );
    }

    if (url.endsWith("/api/v1/resolve")) {
      return new Response(
        JSON.stringify({
          recommendation: {
            id: "ag_k8unvx6gtjbz",
            agent: "Spoken MCP server",
            endpoint: "https://spoken.md/mcp",
            confidence: "observed",
            basis: "Highest-ranked candidate with a successful liveness check.",
          },
          candidates: [{ id: "ag_k8unvx6gtjbz", callable: true }],
        }),
        { status: 200, headers: { "content-type": "application/json" } },
      );
    }

    return new Response("Not found", { status: 404 });
  };

  const service = new WellknownDiscoveryService({
    fetchFn: mockFetch,
    enrichTopN: 1,
    now: () => fakeNow,
  });

  const validation = validateDiscoverToolsPayload({
    category: "speech_recognition",
    limit: 5,
    includeResolve: true,
  });
  assert.equal(validation.ok, true);
  if (!validation.ok) return;

  const first = await service.discoverTools(validation.value);
  assert.equal(first.cached, false);
  assert.equal(first.returnedCount, 1);
  assert.deepEqual(first.operationsUsed, [
    "GET /api/v1/search",
    "GET /api/v1/agents/{id}",
    "GET /api/v1/agents/{id}/status",
    "POST /api/v1/resolve",
  ]);
  assert.equal(first.results[0].publisherVerified, true);
  assert.equal(first.results[0].lastCheckedAt, "2026-12-13T10:00:00Z");
  assert.deepEqual(first.results[0].declaredTools, [
    "get_transcript",
    "search_podcasts",
  ]);
  assert.equal(first.results[0].isCallableRecommendation, true);
  assert.equal(first.recommendation?.confidence, "observed");

  const callCountAfterFirst = calls.length;
  const second = await service.discoverTools(validation.value);
  assert.equal(second.cached, true);
  assert.equal(calls.length, callCountAfterFirst);

  // Test HTTP 429 rate-limit handling & empty results via API route
  const rateLimitService = new WellknownDiscoveryService({
    fetchFn: async () =>
      new Response(JSON.stringify({ error: { code: "RATE_LIMIT", message: "Slow down" } }), {
        status: 429,
        headers: { "retry-after": "30" },
      }),
  });
  const app429 = createApiApp({ wellknownService: rateLimitService });
  await withTestServer(app429, async (baseUrl) => {
    const res = await fetch(`${baseUrl}/api/discover-tools`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ category: "speech_synthesis" }),
    });
    assert.equal(res.status, 429);
    const body = (await res.json()) as { code: string; error: string };
    assert.equal(body.code, "WELLKNOWN_RATE_LIMITED");
  });

  // Test malformed JSON handling via API route
  const malformedService = new WellknownDiscoveryService({
    fetchFn: async () =>
      new Response("<html>not json</html>", { status: 200 }),
  });
  const appMalformed = createApiApp({ wellknownService: malformedService });
  await withTestServer(appMalformed, async (baseUrl) => {
    const res = await fetch(`${baseUrl}/api/discover-tools`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ query: "nonexistent tool xyz" }),
    });
    assert.equal(res.status, 500);
    const body = (await res.json()) as { code: string };
    assert.equal(body.code, "WELLKNOWN_MALFORMED_RESPONSE");
  });
});

test("WK.4 WellknownDiscoveryPanel renders provenance, observed status, empty, and error states distinctly", () => {
  const sampleResponse: DiscoverToolsResponse = {
    queryUsed: "speech recognition",
    category: "speech_recognition",
    totalMatching: 1,
    returnedCount: 1,
    cached: false,
    fetchedAt: "2026-12-13T11:50:00Z",
    operationsUsed: ["GET /api/v1/search"],
    recommendation: null,
    note: "Reachability only.",
    results: [
      {
        id: "ag_ysa5r3kzckqk",
        handle: "speech-ai",
        name: "Speech AI - Pronunciation, STT & TTS",
        description: "Multi-engine pronunciation assessment, STT and TTS.",
        resourceType: "mcp_server",
        protocols: ["mcp"],
        endpointUrl: "https://apim-ai-apis.azure-api.net/mcp/pronunciation/mcp",
        endpointDisplay: "https://apim-ai-apis.azure-api.net/mcp/pronunciation/mcp",
        wellknownRecordUrl: "https://wellknown.network/agents/speech-ai",
        publisherName: "fasuizu-br",
        declaredCapabilities: [],
        derivedCapabilities: [
          {
            slug: "media.speech-recognition",
            name: "Speech Recognition",
            confidence: 1,
            provenance: "derived",
          },
        ],
        declaredTools: ["assess_pronunciation"],
        observedStatus: "live",
        observedStatusReason: "Responded 8h ago.",
        lastCheckedAt: "2026-12-13T03:29:40.511Z",
        lastObservedOkAt: "2026-12-13T03:29:40.511Z",
        publisherVerified: false,
        publisherVerifiedAt: null,
        provenanceSources: [],
        score: 0.72,
      },
    ],
  };

  const resultsHtml = renderToStaticMarkup(
    React.createElement(WellknownDiscoveryPanel, {
      initialResponse: sampleResponse,
    }),
  );
  assert.match(resultsHtml, /Discover AI Tools — Powered by Wellknown/);
  assert.match(resultsHtml, /Speech AI - Pronunciation, STT &amp; TTS/);
  assert.match(resultsHtml, /Type: MCP server/);
  assert.match(resultsHtml, /Protocol: MCP/);
  assert.match(resultsHtml, /Publisher declared/);
  assert.match(resultsHtml, /Wellknown derived/);
  assert.match(resultsHtml, /Wellknown observed/);
  assert.match(resultsHtml, /Live \(reachability verified\)/);
  assert.match(resultsHtml, /Publisher unverified/);

  const emptyHtml = renderToStaticMarkup(
    React.createElement(WellknownDiscoveryPanel, {
      initialResponse: {
        ...sampleResponse,
        totalMatching: 0,
        returnedCount: 0,
        results: [],
      },
    }),
  );
  assert.match(emptyHtml, /No matching tools found in Wellknown/);

  const errorHtml = renderToStaticMarkup(
    React.createElement(WellknownDiscoveryPanel, {
      initialError: "Wellknown discovery timed out.",
    }),
  );
  assert.match(errorHtml, /Wellknown discovery timed out\./);
  assert.match(errorHtml, /Retry/);
});

test("WK.5 Live Wellknown integration via POST /api/discover-tools returns real parsed results and honest empty results", async () => {
  const liveService = new WellknownDiscoveryService({ enrichTopN: 2 });
  const app = createApiApp({ wellknownService: liveService });

  await withTestServer(app, async (baseUrl) => {
    const sttRes = await fetch(`${baseUrl}/api/discover-tools`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({
        category: "speech_recognition",
        limit: 3,
        includeResolve: true,
      }),
    });
    assert.equal(sttRes.status, 200);
    const sttBody = (await sttRes.json()) as DiscoverToolsResponse;
    assert.ok(sttBody.results.length >= 1, "Expected at least 1 real speech_recognition result");
    assert.ok(sttBody.operationsUsed.includes("GET /api/v1/search"));
    for (const r of sttBody.results) {
      assert.ok(r.id && r.name);
      assert.ok(Array.isArray(r.declaredCapabilities));
      assert.ok(Array.isArray(r.derivedCapabilities));
      assert.ok(["live", "recently_observed", "unavailable", "unknown"].includes(r.observedStatus));
      assert.equal(typeof r.publisherVerified, "boolean");
    }

    const emptyRes = await fetch(`${baseUrl}/api/discover-tools`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({
        query: "zqwxv_nonexistent_dysarthria_probe_9991",
        limit: 3,
      }),
    });
    assert.equal(emptyRes.status, 200);
    const emptyBody = (await emptyRes.json()) as DiscoverToolsResponse;
    assert.equal(emptyBody.returnedCount, 0);
    assert.deepEqual(emptyBody.results, []);
  });
});

test("WK.6 WellknownDiscoveryPanel is absent from default main screen and collapsed by default inside Settings > Developer & Integrations", () => {
  const defaultHtml = renderToStaticMarkup(React.createElement(App));
  assert.doesNotMatch(defaultHtml, /Discover AI Tools — Powered by Wellknown/);
  assert.doesNotMatch(defaultHtml, /Developer &amp; Integrations/);

  const settingsOpenHtml = renderToStaticMarkup(
    React.createElement(App, { initialSettingsOpen: true }),
  );
  assert.match(settingsOpenHtml, /Developer &amp; Integrations/);
  assert.match(settingsOpenHtml, /Advanced · Developer-facing/);
  assert.match(settingsOpenHtml, /aria-expanded="false"/);
  assert.doesNotMatch(
    settingsOpenHtml,
    /Discover AI Tools — Powered by Wellknown/,
  );

  const devExpandedHtml = renderToStaticMarkup(
    React.createElement(App, {
      initialSettingsOpen: true,
      initialDevIntegrationsOpen: true,
    }),
  );
  assert.match(devExpandedHtml, /Wellknown Integration \(Developer Feature\)/);
  assert.match(devExpandedHtml, /Discover AI Tools — Powered by Wellknown/);
  assert.match(devExpandedHtml, /Discover Relevant Tools/);
});

