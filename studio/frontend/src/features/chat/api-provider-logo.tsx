// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { cn } from "@/lib/utils";
import { DashboardSquare01Icon, GithubIcon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { useLayoutEffect, useRef, useState } from "react";
import { isCustomProviderType } from "./external-providers";
import { providerLogoPath } from "./provider-logo-path";
import {
  type ProviderIconShape,
  useProviderIcon,
  useProviderIconShape,
} from "./stores/provider-icons-store";

export function apiProviderLogoSrc(
  providerType: string | undefined | null,
): string | undefined {
  const path = providerLogoPath(providerType);
  return path ? `${import.meta.env.BASE_URL}${path.slice(1)}` : undefined;
}

const ICON_SHAPE: Record<ProviderIconShape, string> = {
  circle: "rounded-full object-cover",
  rounded: "rounded-[22%] object-cover",
  none: "object-contain",
};

interface ApiProviderLogoProps {
  providerType: string | undefined | null;
  className?: string;
  title?: string;
  /** The connection's name: a type with no logo shows its first letter on a colour from it. */
  name?: string;
  /** Connection id: an icon the user uploaded for it replaces the type's logo. */
  providerId?: string | null;
  /** Overrides the stored upload (the edit form's unsaved choice); null shows the type's logo. */
  customSrc?: string | null;
  /** Overrides the stored shape of an uploaded icon. */
  shape?: ProviderIconShape;
}

export function letterTileColor(name: string): string {
  let hash = 0x811c9dc5;
  for (const ch of name.toLowerCase()) {
    hash = Math.imul(hash ^ ch.charCodeAt(0), 0x01000193);
  }
  // murmur3 finalizer, or names sharing "-GGUF" cluster on one hue.
  hash ^= hash >>> 16;
  hash = Math.imul(hash, 0x85ebca6b);
  hash ^= hash >>> 13;
  hash = Math.imul(hash, 0xc2b2ae35);
  hash ^= hash >>> 16;
  const h = hash >>> 0;
  const lightness = 0.52 + ((h >>> 20) % 4) * 0.04;
  return `oklch(${lightness.toFixed(2)} 0.15 ${h % 360})`;
}

const DARK_INVERT_LOGOS = new Set(["openai", "openai_codex", "ollama", "liquid", "typesafe", "vercel", "xai", "zai", "kimi", "opencode", "opencode_go"]);
// Pale brand marks get a hairline edge on light surfaces instead of inverting.
const LIGHT_OUTLINE_LOGOS = new Set(["openrouter"]);

interface TileJob {
  letter: string;
  color: string;
}

// Tiles paint in one batch, all reads before any write: one layout effect per tile forced N layouts.
const liveTiles = new Map<HTMLCanvasElement, TileJob>();
const queuedTiles = new Set<HTMLCanvasElement>();
const paintedTiles = new WeakMap<HTMLCanvasElement, string>();
let tileFlushQueued = false;
let tileFontWait = false;
let tileResizeObserver: ResizeObserver | null = null;

function queueTile(canvas: HTMLCanvasElement, force = false) {
  if (force) {
    paintedTiles.delete(canvas);
  }
  queuedTiles.add(canvas);
  if (!tileFlushQueued) {
    tileFlushQueued = true;
    // After the commit's layout effects and before the frame paints, as a layout effect draws.
    queueMicrotask(flushTiles);
  }
}

function flushTiles() {
  tileFlushQueued = false;
  const batch = [...queuedTiles];
  queuedTiles.clear();
  const plans = batch.map((canvas) => {
    const job = liveTiles.get(canvas);
    if (!job || canvas.offsetWidth <= 0) {
      return null;
    }
    // Layout size; a CSS scale on an ancestor only raises the backing resolution.
    const size = canvas.offsetWidth;
    const dpr = (window.devicePixelRatio || 1) * (canvas.getBoundingClientRect().width / size || 1);
    const font = `600 ${size * 0.54}px ${getComputedStyle(canvas).fontFamily}`;
    return { canvas, job, size, dpr, font };
  });
  for (const plan of plans) {
    if (!plan) {
      continue;
    }
    const { canvas, job, size, dpr, font } = plan;
    const ctx = canvas.getContext("2d");
    if (!ctx) {
      continue;
    }
    const width = Math.round(size * dpr);
    const height = Math.round(size * dpr);
    const key = `${width}x${height}|${dpr}|${font}|${job.letter}|${job.color}`;
    if (paintedTiles.get(canvas) === key) {
      continue;
    }
    paintedTiles.set(canvas, key);
    canvas.width = width;
    canvas.height = height;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, size, size);
    ctx.fillStyle = job.color;
    ctx.beginPath();
    ctx.arc(size / 2, size / 2, size / 2, 0, Math.PI * 2);
    ctx.fill();
    ctx.font = font;
    const m = ctx.measureText(job.letter);
    ctx.fillStyle = "#fff";
    ctx.fillText(
      job.letter,
      size / 2 - (m.actualBoundingBoxRight - m.actualBoundingBoxLeft) / 2,
      size / 2 + (m.actualBoundingBoxAscent - m.actualBoundingBoxDescent) / 2,
    );
  }
  // Drawn before the font loads, the letter sat off centre: repaint every tile once it has.
  const fonts = document.fonts;
  if (fonts && fonts.status !== "loaded" && !tileFontWait) {
    tileFontWait = true;
    void fonts.ready.then(() => {
      tileFontWait = false;
      for (const canvas of liveTiles.keys()) {
        queueTile(canvas, true);
      }
    });
  }
}

function observeTileSize(canvas: HTMLCanvasElement) {
  tileResizeObserver ??= new ResizeObserver((entries) => {
    for (const entry of entries) {
      queueTile(entry.target as HTMLCanvasElement);
    }
  });
  tileResizeObserver.observe(canvas);
}

/**
 * A letter in its circle, painted on a canvas and placed by its measured ink: HTML and SVG text
 * centre the glyph's advance and snap it to device pixels, which left letters a pixel off.
 */
function LetterTile({
  letter,
  name,
  title,
  className,
}: { letter: string; name: string; title?: string; className?: string }) {
  const ref = useRef<HTMLCanvasElement>(null);
  const color = letterTileColor(name);
  useLayoutEffect(() => {
    const canvas = ref.current;
    if (!canvas) {
      return;
    }
    liveTiles.set(canvas, { letter, color });
    queueTile(canvas, true);
    observeTileSize(canvas);
    return () => {
      liveTiles.delete(canvas);
      queuedTiles.delete(canvas);
      tileResizeObserver?.unobserve(canvas);
    };
  }, [letter, color]);
  return (
    <canvas
      ref={ref}
      title={title}
      aria-hidden
      className={cn("shrink-0 rounded-full", className)}
    />
  );
}

export function ApiProviderLogo({
  providerType,
  className,
  title,
  name,
  providerId,
  customSrc,
  shape,
}: ApiProviderLogoProps) {
  const stored = useProviderIcon(providerId);
  const storedShape = useProviderIconShape(providerId);
  const custom = customSrc === undefined ? stored : customSrc;
  if (custom) {
    return (
      <img
        src={custom}
        alt=""
        title={title}
        aria-hidden
        className={cn(
          "shrink-0",
          ICON_SHAPE[shape ?? storedShape],
          className,
        )}
      />
    );
  }
  if (providerType === "github_copilot") {
    return (
      <span title={title} aria-hidden className="inline-flex shrink-0">
        <HugeiconsIcon icon={GithubIcon} className={cn("shrink-0", className)} />
      </span>
    );
  }
  const src = apiProviderLogoSrc(providerType);
  const letter = name?.trim().charAt(0).toUpperCase();
  if (!src && letter) {
    return (
      <LetterTile
        letter={letter}
        name={name ?? ""}
        title={title}
        className={className}
      />
    );
  }
  if (!src && isCustomProviderType(providerType)) {
    return (
      <span title={title} aria-hidden className="inline-flex shrink-0">
        <HugeiconsIcon icon={DashboardSquare01Icon} className={cn("shrink-0", className)} />
      </span>
    );
  }

  if (!src) return null;
  return (
    <img
      src={src}
      alt=""
      title={title}
      aria-hidden
      className={cn(
        "shrink-0 object-contain",
        providerType && DARK_INVERT_LOGOS.has(providerType) && "dark:invert",
        providerType &&
          LIGHT_OUTLINE_LOGOS.has(providerType) &&
          "drop-shadow-[0_0_0.5px_rgb(0_0_0/0.7)] dark:drop-shadow-none",
        className,
      )}
    />
  );
}
