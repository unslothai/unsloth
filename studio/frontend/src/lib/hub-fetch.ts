// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified 2026-11-27: source relay authentication from the active profile-scoped session.

/** The adapter and relays take the Unsloth session; a relay forwards the HF token in
 * `X-HF-Authorization`. */

import { getApiTarget } from "@/lib/api-base";
// eslint-disable-next-line no-restricted-imports -- Leaf storage module; the auth barrel adds unrelated UI.
import { readProfileSession } from "@/features/auth/profile-sessions";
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

// Set by the relay on the endpoint's own answers, whose 401 is about the HF token.
const UPSTREAM_HEADER = "X-Hub-Upstream";

function requestUrl(input: Parameters<typeof fetch>[0]): string {
  return typeof input === "string"
    ? input
    : input instanceof URL
      ? input.href
      : input.url;
}

/** As fetch does, `init.headers` replaces a Request input's own. */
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
    const target = getApiTarget();
    token = readProfileSession(
      target.kind === "remote" ? target.profileId : null,
      undefined,
      target.kind === "remote" ? target.baseUrl : undefined,
    ).accessToken;
  } catch {
    token = null;
  }
  if (token) headers.set("Authorization", `Bearer ${token}`);
  else headers.delete("Authorization");
  return { ...init, headers };
}

/** ModelScope's relay drops the HF token, so it is excluded. */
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

/** Explicit headers, so a Request input's Authorization cannot come back later. */
function withoutHfToken(input: Parameters<typeof fetch>[0], init: RequestInit): RequestInit {
  const headers = requestHeaders(input, init);
  headers.delete("Authorization");
  return { ...init, headers };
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

/** A 403/404 still means the token was read; a refused token gets 401. */
function tokenAccepted(response: Response, url: string): boolean {
  if (isProxiedHubUrl(url) && !response.headers.has(UPSTREAM_HEADER) && !response.ok) return false;
  return response.ok || response.status === 403 || response.status === 404;
}

/** Per endpoint or datasets server, so one Hub's refusal never skips the token on another. */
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

/** Optional: its network error must not replace the first answer. */
async function probe(
  input: Parameters<typeof fetch>[0],
  init: RequestInit,
  url: string,
): Promise<Response | null> {
  try {
    return await fetchWithSession(input, init, url);
  } catch (error) {
    // The caller's abort or timeout is the answer, not a failed probe.
    const signal = init.signal ?? (input instanceof Request ? input.signal : undefined);
    if (signal?.aborted || (error instanceof Error && error.name === "AbortError")) {
      throw error;
    }
    return null;
  }
}

// Asking a rate-limited Hub again only extends the limit: until its window ends, a 429 answers
// every request to that origin's bucket (API, /resolve/ downloads, pages) without a network call.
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

/** Per upstream service (a relay counts as its upstream), bucket and credential: a new token is a new limit. */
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

/** Test hook: forget every rate-limit window. */
export function resetHubRateLimits(): void {
  rateLimitedUntil.clear();
}

export async function fetchHub(
  input: Parameters<typeof fetch>[0],
  init: RequestInit = {},
): Promise<Response> {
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
      // Errors built from response.url read as the Hub's own 429.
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
  // Already refused this session, so ask anonymously.
  const scope = hubRejectionScope(url);
  const skipToken = retryable && isHfTokenRejected(hfToken, scope);
  const started = hfTokenRejectionMark();
  let response = await fetchWithSession(input, skipToken ? withoutHfToken(input, init) : init, url);
  if (skipToken && !response.ok && [401, 403, 404].includes(response.status)) {
    // Retry the token in case the refusal was transient.
    const withToken = await probe(input, init, url);
    if (withToken) {
      // Keep the token's answer: an anonymous 404 would be cached as a missing repo.
      void response.body?.cancel().catch(() => undefined);
      if (tokenAccepted(withToken, url)) clearHfTokenRejected(scope);
      response = withToken;
    }
  } else if (retryable && !skipToken && tokenAccepted(response, url)) {
    clearHfTokenRejected(scope);
  } else if (retryable && !skipToken && isHubRefusal(response, url)) {
    // A valid token gets 404 for a hidden repo, so this 401 is a refused token.
    const anonymous = await probe(input, withoutHfToken(input, init), url);
    if (anonymous?.ok) {
      void response.body?.cancel().catch(() => undefined);
      noteHfTokenRejected(hfToken, scope, started);
      response = anonymous;
    } else {
      void anonymous?.body?.cancel().catch(() => undefined);
    }
  }
  // The relay's own 502 means it could not reach the endpoint.
  if (response.status === 502 && !response.headers.has(UPSTREAM_HEADER) && isProxiedHubUrl(url)) {
    throw new TypeError("The Hub endpoint could not be reached.");
  }
  return response;
}

export const hubFetch: typeof fetch = (input, init) =>
  fetchHub(input, init ?? {});
