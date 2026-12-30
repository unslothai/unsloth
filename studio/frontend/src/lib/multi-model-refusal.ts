// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { readFastApiError } from "@/lib/format-fastapi-error";

export const REFUSAL_HEADER = "x-unsloth-refusal";
export const MULTI_MODEL_REFUSAL_KIND = "multi-model-always";
/** Mirrors gpu_arbiter.MULTI_MODEL_REFUSAL_MARKERS. */
export const MULTI_MODEL_REFUSAL_MARKERS = [
  "is set to Always",
  "is set to keep loaded",
] as const;
export const MULTI_MODEL_REFUSAL_TITLE = "Model not loaded";

type HeaderBag = Headers | Record<string, string> | null | undefined;

export class LoadRequestError extends Error {
  status: number;
  headers: Record<string, string>;

  constructor(
    message: string,
    status: number,
    headers: Record<string, string>,
  ) {
    super(message);
    this.name = "LoadRequestError";
    this.status = status;
    this.headers = headers;
  }
}

export async function loadRequestError(
  response: Response,
): Promise<LoadRequestError> {
  const headers: Record<string, string> = {};
  for (const name of [REFUSAL_HEADER, "retry-after"]) {
    const value = response.headers.get(name);
    if (value != null) headers[name] = value;
  }
  return new LoadRequestError(
    await readFastApiError(response),
    response.status,
    headers,
  );
}

/** The server kept the loaded model: this load's files are not on this computer (files_not_here.py). */
export function isFilesNotHereRefusal(failure: unknown): boolean {
  return refusalHeaderValue(refusalHeadersOf(failure)) === "files-not-here";
}

export async function parseLoadJson<T>(response: Response): Promise<T> {
  if (!response.ok) throw await loadRequestError(response);
  return (await response.json()) as T;
}

export function isLoadCancelled(failure: unknown): boolean {
  return (
    failure instanceof LoadRequestError &&
    failure.status === 409 &&
    /^(Diffusion|Video) load was cancelled\.$/.test(failure.message)
  );
}

export function refusalHeadersOf(failure: unknown): HeaderBag {
  if (!failure || typeof failure !== "object") return undefined;
  const headers = (failure as { headers?: unknown }).headers;
  if (!headers || typeof headers !== "object") return undefined;
  return headers as HeaderBag;
}

export function failureMessage(failure: unknown): string {
  if (failure instanceof Error) return failure.message;
  return typeof failure === "string" ? failure : "";
}

function refusalHeaderValue(headers: HeaderBag): string | null {
  if (!headers) return null;
  if (typeof (headers as Headers).get === "function") {
    return (headers as Headers).get(REFUSAL_HEADER);
  }
  for (const [name, value] of Object.entries(headers)) {
    if (name.toLowerCase() === REFUSAL_HEADER && typeof value === "string") {
      return value;
    }
  }
  return null;
}

/** The status is never checked, since a padded body answers 200. */
export function isMultiModelRefusal(
  _status: number | null | undefined,
  headers: HeaderBag,
  message: string | null | undefined,
): boolean {
  const value = refusalHeaderValue(headers)?.trim().toLowerCase();
  if (value) return value === MULTI_MODEL_REFUSAL_KIND;
  const text = message ?? "";
  return MULTI_MODEL_REFUSAL_MARKERS.some((marker) => text.includes(marker));
}
