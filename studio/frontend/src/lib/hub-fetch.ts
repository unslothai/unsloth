// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  getHfDatasetsServerBase,
  getHfEndpoint,
  getHubSource,
  isModelScopeHubUrl,
  isProxiedHubUrl,
  refreshHubSession,
} from "@/lib/hf-endpoint";
import {
  clearHfTokenRejected,
  hfTokenRejectionMark,
  isHfTokenRejected,
  noteHfTokenRejected,
} from "@/lib/hf-token-rejection";

// The relay sets this on upstream answers, whose 401 is about the HF token.
const UPSTREAM_HEADER = "X-Hub-Upstream";

function requestUrl(input: Parameters<typeof fetch>[0]): string {
  return typeof input === "string"
    ? input
    : input instanceof URL
      ? input.href
      : input.url;
}

function requestHeaders(input: Parameters<typeof fetch>[0], init: RequestInit): Headers {
  if (init.headers !== undefined) return new Headers(init.headers);
  return new Headers(
    typeof Request !== "undefined" && input instanceof Request ? input.headers : undefined,
  );
}

function takesSession(url: string): boolean {
  return isModelScopeHubUrl(url) || isProxiedHubUrl(url);
}

function withHubAuth(
  input: Parameters<typeof fetch>[0],
  init: RequestInit,
): RequestInit {
  const url = requestUrl(input);
  if (!takesSession(url)) return init;
  const headers = requestHeaders(input, init);
  const hfToken = headers.get("Authorization");
  if (hfToken && isProxiedHubUrl(url)) headers.set("X-HF-Authorization", hfToken);
  let token: string | null = null;
  try {
    token = localStorage.getItem("unsloth_auth_token");
  } catch {
    token = null;
  }
  if (token) headers.set("Authorization", `Bearer ${token}`);
  else headers.delete("Authorization");
  return { ...init, headers };
}

function sentHfToken(
  input: Parameters<typeof fetch>[0],
  init: RequestInit,
  url: string,
): string | null {
  if (isModelScopeHubUrl(url)) return null;
  const header = requestHeaders(input, init).get("Authorization");
  const token = header?.replace(/^Bearer\s+/i, "").trim();
  return token || null;
}

function withoutHfToken(input: Parameters<typeof fetch>[0], init: RequestInit): RequestInit {
  const headers = requestHeaders(input, init);
  headers.delete("Authorization");
  return { ...init, headers };
}

const HUGGING_FACE_HOST = /(?:^|\.)(?:huggingface\.co|hf\.co)$/;

/** Another server's token must not reach huggingface.co (datasets server, pagination links). */
function withoutForeignToken(
  input: Parameters<typeof fetch>[0],
  init: RequestInit,
): RequestInit {
  const url = requestUrl(input);
  const token = sentHfToken(input, init, url);
  if (!token || token.startsWith("hf_")) return init;
  try {
    const { hostname } = new URL(url, globalThis.location?.href);
    return HUGGING_FACE_HOST.test(hostname) ? withoutHfToken(input, init) : init;
  } catch {
    return init;
  }
}

function isRetryableRead(input: Parameters<typeof fetch>[0], init: RequestInit): boolean {
  const method = (
    init.method ?? (typeof input === "object" && "method" in input ? input.method : "GET")
  ).toUpperCase();
  return method === "GET" || method === "HEAD";
}

async function fetchWithSession(
  input: Parameters<typeof fetch>[0],
  init: RequestInit,
  url: string,
): Promise<Response> {
  let response = await fetch(input, withHubAuth(input, init));
  if (
    response.status === 401 &&
    !response.headers.has(UPSTREAM_HEADER) &&
    takesSession(url) &&
    (await refreshHubSession())
  ) {
    response = await fetch(input, withHubAuth(input, init));
  }
  return response;
}

function isHubRefusal(response: Response, url: string): boolean {
  if (response.status !== 401) return false;
  return isProxiedHubUrl(url) ? response.headers.has(UPSTREAM_HEADER) : !takesSession(url);
}

/** A 403/404 still means the token was read. */
function tokenAccepted(response: Response, url: string): boolean {
  if (isProxiedHubUrl(url) && !response.headers.has(UPSTREAM_HEADER) && !response.ok) return false;
  return response.ok || response.status === 403 || response.status === 404;
}

export function hubRejectionScope(url?: string): string {
  const endpoint = getHfEndpoint();
  let target = endpoint;
  if (url !== undefined) {
    // Most specific first: a datasets server can live under the model endpoint.
    target =
      [endpoint, getHfDatasetsServerBase()]
        .sort((a, b) => b.length - a.length)
        .find((base) => url === base || url.startsWith(`${base.replace(/\/+$/, "")}/`)) ??
      urlOrigin(url);
  }
  return `${getHubSource()}|${target}`;
}

function urlOrigin(url: string): string {
  try {
    return new URL(url, globalThis.location?.href).origin;
  } catch {
    return url;
  }
}

async function probe(
  input: Parameters<typeof fetch>[0],
  init: RequestInit,
  url: string,
): Promise<Response | null> {
  try {
    return await fetchWithSession(input, init, url);
  } catch (error) {
    const signal = init.signal ?? (input instanceof Request ? input.signal : undefined);
    if (signal?.aborted || (error instanceof Error && error.name === "AbortError")) {
      throw error;
    }
    return null;
  }
}

// A 429 blocks its bucket locally, since asking again extends the limit.
const RATE_LIMIT_DEFAULT_MS = 60_000;
const RATE_LIMIT_MAX_MS = 10 * 60_000;
const rateLimitedUntil = new Map<string, number>();

function credentialMark(token: string | null): string {
  if (!token) return "anonymous";
  let hash = 0x811c9dc5;
  for (let i = 0; i < token.length; i++) {
    hash = Math.imul(hash ^ token.charCodeAt(i), 0x01000193) >>> 0;
  }
  return hash.toString(16);
}

function rateLimitBucket(
  input: Parameters<typeof fetch>[0],
  init: RequestInit,
  url: string,
): string | null {
  try {
    const here = globalThis.location?.href ?? "http://localhost/";
    const parsed = new URL(url, here);
    let scope = parsed.origin;
    let path = parsed.pathname;
    for (const configured of [getHfEndpoint(), getHfDatasetsServerBase()]) {
      if (!configured) continue;
      const base = new URL(configured, here);
      const prefix = base.pathname.replace(/\/+$/, "");
      if (base.origin === parsed.origin && prefix && (path === prefix || path.startsWith(`${prefix}/`))) {
        scope = `${base.origin}${prefix}`;
        path = path.slice(prefix.length) || "/";
        break;
      }
    }
    const kind = path.includes("/resolve/") ? "resolve" : path.startsWith("/api/") ? "api" : "pages";
    return `${scope}|${kind}|${credentialMark(sentHfToken(input, init, url))}`;
  } catch {
    return null;
  }
}

function rateLimitWindowMs(response: Response): number {
  const retryAfter = response.headers.get("Retry-After")?.trim();
  let ms = Number.NaN;
  if (retryAfter) {
    ms = /^\d+$/.test(retryAfter) ? Number(retryAfter) * 1000 : Date.parse(retryAfter) - Date.now();
  } else {
    // HF's RateLimit header: "api";r=0;t=<seconds until reset>
    const reset = response.headers.get("RateLimit")?.match(/;\s*t=(\d+)/);
    if (reset) ms = Number(reset[1]) * 1000;
  }
  if (!Number.isFinite(ms) || ms <= 0) ms = RATE_LIMIT_DEFAULT_MS;
  return Math.min(Math.max(ms, 1000), RATE_LIMIT_MAX_MS);
}

export function resetHubRateLimits(): void {
  rateLimitedUntil.clear();
}

export async function fetchHub(
  input: Parameters<typeof fetch>[0],
  request: RequestInit = {},
): Promise<Response> {
  const init = withoutForeignToken(input, request);
  const bucket = rateLimitBucket(input, init, requestUrl(input));
  const until = bucket === null ? undefined : rateLimitedUntil.get(bucket);
  if (until !== undefined) {
    const left = until - Date.now();
    if (left > 0) {
      const local = new Response(null, {
        status: 429,
        statusText: "Too Many Requests",
        headers: { "Retry-After": String(Math.ceil(left / 1000)) },
      });
      Object.defineProperty(local, "url", { value: requestUrl(input) });
      return local;
    }
    rateLimitedUntil.delete(bucket as string);
  }
  const response = await fetchHubOnce(input, init);
  if (response.status === 429 && bucket !== null) {
    rateLimitedUntil.set(bucket, Date.now() + rateLimitWindowMs(response));
  }
  return response;
}

async function fetchHubOnce(
  input: Parameters<typeof fetch>[0],
  init: RequestInit,
): Promise<Response> {
  const url = requestUrl(input);
  const hfToken = sentHfToken(input, init, url);
  const retryable = hfToken !== null && isRetryableRead(input, init);
  const scope = hubRejectionScope(url);
  const skipToken = retryable && isHfTokenRejected(hfToken, scope);
  const started = hfTokenRejectionMark();
  let response = await fetchWithSession(input, skipToken ? withoutHfToken(input, init) : init, url);
  if (skipToken && !response.ok && [401, 403, 404].includes(response.status)) {
    const withToken = await probe(input, init, url);
    if (withToken) {
      // Keep the token's reply: an anonymous 404 gets cached.
      void response.body?.cancel().catch(() => undefined);
      if (tokenAccepted(withToken, url)) clearHfTokenRejected(scope);
      response = withToken;
    }
  } else if (retryable && !skipToken && tokenAccepted(response, url)) {
    clearHfTokenRejected(scope);
  } else if (retryable && !skipToken && isHubRefusal(response, url)) {
    // A valid token gets 404 for a hidden repo, so 401 means refused.
    const anonymous = await probe(input, withoutHfToken(input, init), url);
    if (anonymous?.ok) {
      void response.body?.cancel().catch(() => undefined);
      noteHfTokenRejected(hfToken, scope, started);
      response = anonymous;
    } else {
      void anonymous?.body?.cancel().catch(() => undefined);
    }
  }
  if (response.status === 502 && !response.headers.has(UPSTREAM_HEADER) && isProxiedHubUrl(url)) {
    throw new TypeError("The Hub endpoint could not be reached.");
  }
  return response;
}

export const hubFetch: typeof fetch = (input, init) =>
  fetchHub(input, init ?? {});
