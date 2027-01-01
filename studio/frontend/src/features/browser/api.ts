// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { authFetch } from "@/features/auth";
import { apiUrl } from "@/lib/api-base";
import { formatApiErrorBody } from "@/lib/format-fastapi-error";
import { type PageBlock, pageBlock } from "./blocklists";
import type { PageRequest } from "./frame-message";
import { onPageStorageWrite, pageOrigin, readPageStorage, writePageStorage } from "./page-storage";

export type BrowserPage =
  | {
      kind: "html";
      url: string;
      base: string;
      ownBase?: boolean;
      anyOrigin?: boolean;
      siteCookies?: boolean;
      html: string;
      refresh: { delay: number; url: string } | null;
      cookies?: SiteCookies;
      cookiesVersion?: CookiesVersion;
      block?: PageBlock | null;
    }
  | {
      kind: "raw";
      url: string;
      blob: Blob;
      contentType: string;
      fileName?: string;
      attachment?: boolean;
    };

export type BrowserRequest = {
  url: string;
  method?: "GET" | "POST";
  body?: string;
  maxBytes?: number;
  errorPage?: boolean;
  /** Source page for SameSite; none when typed. */
  initiator?: string;
  credentials?: "include" | "omit";
  /** What a tab's page may not load. */
  blocking?: { blockAds: boolean; blockHarmful: boolean };
};

let annotateCode: Promise<string> | null = null;

/** the page annotate code (`_ANNOTATE_JS`), cached after success so failed fetches can retry. */
export function annotateScript(): Promise<string> {
  annotateCode ??= authFetch("/api/browser/annotate.js")
    .then((response) => {
      if (!response.ok) throw new Error(`annotate code: ${response.status}`);
      return response.text();
    })
    .catch((error: unknown) => {
      annotateCode = null;
      throw error;
    });
  return annotateCode;
}

export type SiteCookies = Array<[string, string]>;
/** [process epoch, cookie store version] */
export type CookiesVersion = [string, number];

// Serialised so no write queued before a clear lands after it.
let lastCookieWrite: Promise<unknown> | null = null;
let cookieClears = 0;

function afterCookieWrites<T>(work: () => Promise<T>): Promise<T> {
  const run = lastCookieWrite ? lastCookieWrite.then(work) : work();
  const settled: Promise<unknown> = run.catch(() => undefined);
  lastCookieWrite = settled;
  void settled.finally(() => {
    if (lastCookieWrite === settled) lastCookieWrite = null;
  });
  return run;
}

// Stamps page cookie writes so an older answer can't undo them.
let cookieWriteCount = 0;
const cookieWrittenAt = new Map<string, number>();

onPageStorageWrite(({ origin, area, key, value, from, sameSite }) => {
  // Only a page's own write; the mirror writes with no `from`.
  if (area !== "cookie" || key === null || !from) return;
  if (cookieWrittenAt.size >= 4096) cookieWrittenAt.clear();
  cookieWrittenAt.set(`${origin} ${key}`, ++cookieWriteCount);
  const clears = cookieClears;
  void afterCookieWrites(async () => {
    if (clears !== cookieClears) return;
    await authFetch("/api/browser/cookie", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ page: `${origin}/`, key, value, ...(sameSite && { same_site: sameSite }) }),
    }).catch(() => undefined);
  });
});

async function cookieWritesSent(): Promise<void> {
  if (lastCookieWrite) await lastCookieWrite;
}

const mirroredVersion = new Map<string, CookiesVersion>();

/** `asked`: cookie write count at request time. */
export function mirrorSiteCookies(url: string, cookies: SiteCookies | undefined, asked = cookieWriteCount, version?: CookiesVersion): void {
  const origin = pageOrigin(url);
  if (!origin || !Array.isArray(cookies)) return;
  if (Array.isArray(version)) {
    const applied = mirroredVersion.get(origin);
    if (applied && applied[0] === version[0] && applied[1] > version[1]) return;
    if (mirroredVersion.size >= 4096) mirroredVersion.clear();
    mirroredVersion.set(origin, version);
  }
  const newer = (key: string) => (cookieWrittenAt.get(`${origin} ${key}`) ?? 0) > asked;
  const next = new Map(cookies);
  const held = new Map(readPageStorage(origin, "").cookie);
  for (const key of held.keys()) if (!next.has(key) && !newer(key)) writePageStorage(origin, "", "cookie", key, null);
  for (const [key, value] of next) if (held.get(key) !== value && !newer(key)) writePageStorage(origin, "", "cookie", key, value);
}

export class BrowserFetchError extends Error {
  readonly botCheck: boolean;
  readonly sizeLimit: number | null;
  readonly harmful: boolean;

  constructor(message: string, botCheck: boolean, sizeLimit: number | null = null, harmful = false) {
    super(message);
    this.botCheck = botCheck;
    this.sizeLimit = sizeLimit;
    this.harmful = harmful;
  }
}

export async function fetchBrowserPage(request: BrowserRequest, signal: AbortSignal): Promise<BrowserPage> {
  await cookieWritesSent();
  const asked = cookieWriteCount;
  const clears = cookieClears;
  const response = await authFetch("/api/browser/fetch", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      url: request.url,
      method: request.method ?? "GET",
      body: request.body ?? null,
      max_bytes: request.maxBytes ?? null,
      error_page: request.errorPage ?? false,
      initiator: request.initiator ?? null,
      credentials: request.credentials ?? "include",
      block_ads: request.blocking?.blockAds ?? false,
      block_harmful: request.blocking?.blockHarmful ?? false,
    }),
    signal,
  });
  if (!response.ok) {
    const payload = (await response.json().catch(() => null)) as { detail?: unknown } | null;
    const detail = payload?.detail;
    const { botCheck, sizeLimit, harmful } = (typeof detail === "object" && detail !== null ? detail : {}) as {
      botCheck?: unknown;
      sizeLimit?: unknown;
      harmful?: unknown;
    };
    const message = formatApiErrorBody(payload) ?? `HTTP ${response.status}`;
    throw new BrowserFetchError(message.replace(/^Failed to fetch URL:\s*/, ""), botCheck === true, typeof sizeLimit === "number" ? sizeLimit : null, harmful === true);
  }
  if (response.headers.get("X-Unsloth-Browser-Kind") === "html") {
    const { block, ...page } = (await response.json()) as Omit<Extract<BrowserPage, { kind: "html" }>, "kind" | "block"> & {
      block?: Parameters<typeof pageBlock>[0];
    };
    if (clears === cookieClears) mirrorSiteCookies(page.url, page.cookies, asked, page.cookiesVersion);
    const blocked = request.blocking ? await pageBlock(block, request.blocking) : null;
    signal.throwIfAborted();
    return { kind: "html", ...page, block: blocked };
  }
  const finalUrl = response.headers.get("X-Unsloth-Browser-Url");
  const blob = await response.blob();
  let fileName: string | undefined;
  try {
    fileName = decodeURIComponent(response.headers.get("X-Unsloth-Browser-Filename") ?? "") || undefined;
  } catch {
    fileName = undefined;
  }
  return {
    kind: "raw",
    url: finalUrl ?? request.url,
    blob,
    contentType: response.headers.get("Content-Type") ?? blob.type,
    fileName,
    ...(response.headers.get("X-Unsloth-Browser-Attachment") === "1" && { attachment: true }),
  };
}

export type PageResponse = {
  status: number;
  statusText: string;
  url: string;
  headers: Array<[string, string]>;
  body: ArrayBuffer;
  opaqueRedirect?: boolean;
  redirected?: boolean;
  cors?: boolean;
};

function toBase64(bytes: Uint8Array): string {
  let binary = "";
  for (let at = 0; at < bytes.length; at += 0x8000) binary += String.fromCharCode(...bytes.subarray(at, at + 0x8000));
  return btoa(binary);
}

function fromBase64(text: string): ArrayBuffer {
  const binary = atob(text);
  const bytes = new Uint8Array(binary.length);
  for (let at = 0; at < binary.length; at++) bytes[at] = binary.charCodeAt(at);
  return bytes.buffer;
}

export async function clearSiteCookies(): Promise<void> {
  cookieClears++;
  cookieWrittenAt.clear();
  const response = await afterCookieWrites(() => authFetch("/api/browser/clear-cookies", { method: "POST" }));
  if (!response.ok) throw new Error(`HTTP ${response.status}`);
}

export async function requestForPage(page: string, request: PageRequest, signal: AbortSignal): Promise<PageResponse> {
  await cookieWritesSent();
  const asked = cookieWriteCount;
  const clears = cookieClears;
  const response = await authFetch("/api/browser/request", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      page,
      url: request.url,
      method: request.method,
      headers: request.headers,
      redirect: request.redirect,
      integrity: request.integrity,
      credentials: request.credentials,
      body: request.body ? toBase64(new Uint8Array(request.body)) : null,
    }),
    signal,
  });
  if (!response.ok) throw new Error(`HTTP ${response.status}`);
  const answer = (await response.json()) as Omit<PageResponse, "body"> & {
    body: string;
    cookies?: SiteCookies;
    cookiesVersion?: CookiesVersion;
  };
  if (clears === cookieClears) mirrorSiteCookies(page, answer.cookies, asked, answer.cookiesVersion);
  return { ...answer, body: fromBase64(answer.body) };
}

export function browserFrameUrl(loadId: string): string {
  return apiUrl(`/api/browser/frame?v=${encodeURIComponent(loadId)}`);
}
