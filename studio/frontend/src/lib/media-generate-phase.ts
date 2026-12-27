// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

export interface MediaGeneratePhaseProgress {
  // No phase (sd.cpp) means denoise.
  phase?: string | null;
  step: number;
  total: number;
  eta_seconds?: number | null;
  phase_seconds?: number | null;
  phase_fraction?: number | null;
  // The first clip of a model: how long its decode takes is not known yet.
  eta_without_decode?: boolean;
}

function elapsed(seconds: number): string {
  const s = Math.floor(seconds);
  if (s < 60) return `${s}s`;
  return s < 3600 ? `${Math.floor(s / 60)}m ${s % 60}s` : `${Math.floor(s / 3600)}h ${Math.floor((s % 3600) / 60)}m`;
}

function decodeDetail(p: MediaGeneratePhaseProgress, eta: string): string {
  const part = p.phase_fraction != null ? `${Math.floor(p.phase_fraction * 100)}%` : "";
  const seconds = p.phase_seconds ?? 0;
  const known = [part, eta && `~${eta}`].filter(Boolean).join(" · ");
  return known || (seconds >= 5 ? `${elapsed(seconds)} so far` : "");
}

export function generatePhaseLabel(
  p: MediaGeneratePhaseProgress,
  opts: { hasAudio?: boolean; formatEta?: (seconds: number) => string } = {},
): string {
  if (p.phase === "enhance") return "Enhancing prompt…";
  if (p.phase === "encode") return "Encoding prompt…";
  const fmt = opts.formatEta ?? ((seconds: number) => `${Math.max(0, Math.round(seconds))}s`);
  const eta = p.eta_seconds != null ? fmt(p.eta_seconds) : "";
  if (p.phase === "decode") {
    const detail = decodeDetail(p, eta);
    if (detail) return `Decoding… \u2022 ${detail}`;
    return opts.hasAudio ? "Decoding video and audio…" : "Decoding…";
  }
  if (p.phase === "export") return "Encoding video…";
  // Step 0 is still running.
  if (p.step <= 0 || p.total <= 0) return "Denoising please wait…";
  // Shorter here: a narrow card cuts the end off, where the time is.
  return `Denoising… \u2022 Step ${p.step}/${p.total}${eta ? ` · ~${eta}${p.eta_without_decode ? ", then decoding" : ""}` : ""}`;
}

type ShownProgress = Pick<MediaGeneratePhaseProgress, "step" | "eta_seconds" | "phase" | "phase_seconds" | "phase_fraction"> & {
  preview_seq?: number;
};

export function sameGenerateProgress(a: ShownProgress, b: ShownProgress): boolean {
  const seconds = (p: ShownProgress) => Math.floor(p.phase_seconds ?? 0);
  return (
    a.step === b.step &&
    (a.eta_seconds === b.eta_seconds || a.phase_seconds != null) &&
    a.phase === b.phase &&
    seconds(a) === seconds(b) &&
    a.phase_fraction === b.phase_fraction &&
    (a.preview_seq ?? 0) === (b.preview_seq ?? 0)
  );
}
