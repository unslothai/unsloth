// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

const GGUF_REPO_SUFFIX_PATTERN = /-GGUF$/i;
const STRATA_REPO_SUFFIX_PATTERN = /-Strata$/i;
const STRATA_FILENAME_PATTERN = /\.strata(?:\.part-[a-z0-9]+)?$/i;

function normalizedLeaf(value: string): string {
  const normalized = value.trim().replace(/[\\/]+$/, "");
  return normalized.split(/[\\/]/).pop() ?? normalized;
}

export function hasGgufRepoSuffix(value: string | undefined | null): boolean {
  if (!value) return false;
  const leaf = normalizedLeaf(value);
  return leaf.length > 0 && GGUF_REPO_SUFFIX_PATTERN.test(leaf);
}

export function hasStrataRepoSuffix(value: string | undefined | null): boolean {
  if (!value) return false;
  const leaf = normalizedLeaf(value);
  return leaf.length > 0 && STRATA_REPO_SUFFIX_PATTERN.test(leaf);
}

export function isGgufFilename(value: string | undefined | null): boolean {
  if (!value) return false;
  return normalizedLeaf(value).toLowerCase().endsWith(".gguf");
}

export function isStrataFilename(value: string | undefined | null): boolean {
  if (!value) return false;
  return STRATA_FILENAME_PATTERN.test(normalizedLeaf(value));
}

export function isGgufLike(value: string | undefined | null): boolean {
  return (
    isGgufFilename(value) ||
    hasGgufRepoSuffix(value) ||
    isStrataFilename(value) ||
    hasStrataRepoSuffix(value)
  );
}
