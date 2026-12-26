// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { COLOR_THEME_IDS } from "../src/features/settings/lib/color-themes.ts";
import { readSrc } from "./helpers/kit.ts";

const CSS = readSrc("index.css");
const TOKEN = /(--[\w-]+):\s*([^;]+);/g;
const HEX = /^#[0-9a-f]{6}$/i;
const PALETTE_ATTR = /data-palette="([\w-]+)"/g;
const DIM_RULE =
  /\n\t:root:is\(([^)]*)\)\.dark\s+\.composer-pill-btn\[data-active="false"\]:not\([^)]*\) \{\s*color: color-mix\(in oklab, var\(--foreground\) calc\((\d+)% \/ min\(1, var\(--contrast-wash-gain, 1\)\)\), transparent\);/;
const COLLIDES = 0.1;
// OKLab chroma. Below this a dimmer accent reads as faded ink rather than a colour: Espresso is 0.105, the next palette 0.121.
const NEAR_GREY = 0.11;

function darkTokens(selector: string): Map<string, string> {
  const tokens = new Map<string, string>();
  const escaped = selector.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
  for (const block of CSS.matchAll(
    new RegExp(`\\n${escaped} \\{([^}]*)\\}`, "g"),
  )) {
    for (const [, name, value] of block[1].matchAll(TOKEN)) {
      tokens.set(name, value.trim());
    }
  }
  return tokens;
}

function oklab(hex: string): number[] {
  const [r, g, b] = [1, 3, 5].map((i) => {
    const c = Number.parseInt(hex.slice(i, i + 2), 16) / 255;
    return c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4;
  });
  const l = Math.cbrt(0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b);
  const m = Math.cbrt(0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b);
  const s = Math.cbrt(0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b);
  return [
    0.2104542553 * l + 0.793617785 * m - 0.0040720468 * s,
    1.9779984951 * l - 2.428592205 * m + 0.4505937099 * s,
    0.0259040371 * l + 0.7827717662 * m - 0.808675766 * s,
  ];
}

const base = darkTokens(".dark");

function darkColors(id: string) {
  const own =
    id === "standard" ? base : darkTokens(`:root[data-palette="${id}"].dark`);
  const primary =
    own.get("--primary") ??
    own.get("--th-accent") ??
    base.get("--primary") ??
    "";
  const ink =
    own.get("--foreground-base") ??
    own.get("--th-fg") ??
    base.get("--foreground-base") ??
    "";
  assert.match(primary, HEX, `${id} --primary`);
  assert.match(ink, HEX, `${id} ink`);
  return { primary, ink, card: own.get("--th-surface") ?? base.get("--card-base") ?? "" };
}

function onLooksOff(id: string): boolean {
  const { primary, ink } = darkColors(id);
  const [a, b] = [oklab(primary), oklab(ink)];
  const distance = Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
  const fadedInk = a[0] < b[0] && Math.hypot(a[1], a[2]) < NEAR_GREY;
  return distance < COLLIDES || fadedInk;
}

const channels = (hex: string) =>
  [1, 3, 5].map((i) => Number.parseInt(hex.slice(i, i + 2), 16));

const mix = (top: number[], under: number[], alpha: number) =>
  top.map((c, i) => c * alpha + under[i] * (1 - alpha));

function contrast(a: number[], b: number[]): number {
  const [x, y] = [a, b].map((rgb) => {
    const [r, g, bl] = rgb.map((v) => {
      const c = v / 255;
      return c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4;
    });
    return 0.2126 * r + 0.7152 * g + 0.0722 * bl + 0.05;
  });
  return Math.max(x, y) / Math.min(x, y);
}

const [, dimList = "", dimPercent = ""] = DIM_RULE.exec(CSS) ?? [];
const dimmed = new Set([...dimList.matchAll(PALETTE_ATTR)].map((m) => m[1]));

test("every dark palette whose on pill would look off dims its off pills", () => {
  for (const id of COLOR_THEME_IDS.filter(onLooksOff)) {
    assert.ok(dimmed.has(id), `${id} dark: off pills not dimmed`);
  }
});

test("a dimmed off pill is quieter than the on pill and still readable", () => {
  assert.ok(dimmed.size > 0, "dim rule not found");
  for (const id of dimmed) {
    const { primary, ink, card } = darkColors(id);
    // The dark composer surface: the card with 4% ink.
    const surface = mix(channels(ink), channels(card), 0.04);
    const off = mix(channels(ink), surface, Number(dimPercent) / 100);
    const offRatio = contrast(off, surface);
    assert.ok(offRatio >= 4.5, `${id} off pill ${offRatio.toFixed(2)}:1`);
    assert.ok(contrast(channels(primary), surface) > offRatio, `${id}: on pill not brighter`);
  }
});

test("palettes whose accent already stands apart keep full-ink off pills", () => {
  for (const id of dimmed) {
    assert.ok(
      onLooksOff(id),
      `${id} is dimmed without needing it`,
    );
  }
});
