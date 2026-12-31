// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

/* eslint-disable no-restricted-imports -- keeps the media pages split */
import { getAuthSessionEpoch } from "@/features/auth";
import {
  type DiffusionDownloadPlan,
  type DiffusionLoadRequest,
  getDiffusionDownloadPlan,
} from "@/features/images/api";
import { type VideoLoadRequest, getVideoDownloadPlan } from "@/features/video/api";
import { withDownloadFolder } from "@/lib/download-folder";
import { withAllowOversizedLoad } from "@/lib/unified-memory-load-refusal";

export type MediaPlanPage = "images" | "video";

export type MediaPlanBody = Omit<
  DiffusionLoadRequest & VideoLoadRequest,
  "transformer_quant" | "text_encoder_quant"
> &
  Partial<Pick<DiffusionLoadRequest, "transformer_quant" | "text_encoder_quant">>;

const SHARE_WINDOW_MS = 5_000;

const inFlight = new Map<
  string,
  { request: Promise<DiffusionDownloadPlan>; started: number }
>();

function planKey(page: MediaPlanPage, body: MediaPlanBody, inventoryVersion: number): string {
  return JSON.stringify([
    page,
    getAuthSessionEpoch(),
    inventoryVersion,
    JSON.stringify(withDownloadFolder(withAllowOversizedLoad<DiffusionLoadRequest>(body))),
  ]);
}

export function inFlightMediaDownloadPlan(
  page: MediaPlanPage,
  body: MediaPlanBody,
  inventoryVersion: number,
): Promise<DiffusionDownloadPlan> {
  const key = planKey(page, body, inventoryVersion);
  const pending = inFlight.get(key);
  if (pending && Date.now() - pending.started < SHARE_WINDOW_MS) {
    return pending.request;
  }
  const request =
    page === "video"
      ? getVideoDownloadPlan(body as VideoLoadRequest)
      : getDiffusionDownloadPlan(body);
  inFlight.set(key, { request, started: Date.now() });
  const settle = () => {
    if (inFlight.get(key)?.request === request) {
      inFlight.delete(key);
    }
  };
  request.then(settle, settle);
  return request;
}

const RETRY_MS = 60_000;

const kept = new Map<string, { request: Promise<DiffusionDownloadPlan>; until: number }>();
let keptInventory = 0;

/** The plan a list shows its size from: asked once and kept until the installed files change. */
export function keptMediaDownloadPlan(
  page: MediaPlanPage,
  body: MediaPlanBody,
  inventoryVersion: number,
): Promise<DiffusionDownloadPlan> {
  if (keptInventory !== inventoryVersion) {
    kept.clear();
    keptInventory = inventoryVersion;
  }
  const key = planKey(page, body, inventoryVersion);
  const held = kept.get(key);
  if (held && Date.now() < held.until) return held.request;
  const record = {
    request: inFlightMediaDownloadPlan(page, body, inventoryVersion),
    until: Number.POSITIVE_INFINITY,
  };
  kept.set(key, record);
  const retryLater = () => {
    record.until = Date.now() + RETRY_MS;
  };
  record.request.then((plan) => {
    if (plan.plan_failed) retryLater();
  }, retryLater);
  return record.request;
}
