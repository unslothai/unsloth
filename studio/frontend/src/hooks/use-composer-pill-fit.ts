// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useCallback, useLayoutEffect, useState } from "react";

export type PillCompact = undefined | "first" | "true";

const STAGES: PillCompact[] = [undefined, "first", "true"];

function applyStage(row: HTMLElement, stage: PillCompact) {
  if (stage === undefined) {
    row.removeAttribute("data-pill-compact");
  } else {
    row.setAttribute("data-pill-compact", stage);
  }
}

function fitsOnOneLine(row: HTMLElement) {
  const rect = row.getBoundingClientRect();
  let lineHeight = 0;
  for (const child of Array.from(row.children)) {
    lineHeight = Math.max(lineHeight, child.getBoundingClientRect().height);
  }
  if (lineHeight === 0) {
    return true;
  }
  if (rect.height > lineHeight + 4) {
    return false;
  }
  for (
    let sibling = row.nextElementSibling;
    sibling;
    sibling = sibling.nextElementSibling
  ) {
    const siblingRect = sibling.getBoundingClientRect();
    if (siblingRect.width === 0) {
      continue;
    }
    if (siblingRect.top >= rect.bottom - 2) {
      return false;
    }
  }
  return true;
}

export function measurePillCompact(
  row: HTMLElement,
  forceCompact: boolean,
): PillCompact {
  if (forceCompact) {
    applyStage(row, "true");
    return "true";
  }
  let fitted: PillCompact = "true";
  for (const stage of STAGES) {
    applyStage(row, stage);
    if (fitsOnOneLine(row)) {
      fitted = stage;
      break;
    }
  }
  applyStage(row, fitted);
  return fitted;
}

function isTypedText({ target }: MutationRecord) {
  return (
    target.nodeName === "TEXTAREA" || target.parentNode?.nodeName === "TEXTAREA"
  );
}

export function useComposerPillFit(forceCompact: boolean) {
  const [row, setRow] = useState<HTMLElement | null>(null);
  const [compact, setCompact] = useState<PillCompact>(
    forceCompact ? "true" : undefined,
  );

  const measure = useCallback(
    (el: HTMLElement) => {
      const next = measurePillCompact(el, forceCompact);
      setCompact((prev) => (prev === next ? prev : next));
    },
    [forceCompact],
  );

  useLayoutEffect(() => {
    if (!row) {
      return;
    }
    let frame = 0;
    const schedule = () => {
      if (frame) {
        return;
      }
      frame = requestAnimationFrame(() => {
        frame = 0;
        measure(row);
      });
    };
    measure(row);
    const resize = new ResizeObserver(schedule);
    resize.observe(row);
    if (row.parentElement) {
      resize.observe(row.parentElement);
    }
    // A later sibling can widen without resizing the row or parent.
    for (
      let sibling = row.nextElementSibling;
      sibling;
      sibling = sibling.nextElementSibling
    ) {
      resize.observe(sibling);
    }
    // MutationObserver measures before paint; schedule would show a wrapped row.
    const mutations = new MutationObserver((records) => {
      if (!records.every(isTypedText)) measure(row);
    });
    mutations.observe(row.parentElement ?? row, {
      childList: true,
      characterData: true,
      subtree: true,
    });
    return () => {
      if (frame) {
        cancelAnimationFrame(frame);
      }
      resize.disconnect();
      mutations.disconnect();
    };
  }, [row, measure]);

  return { pillRowRef: setRow, pillCompact: compact };
}
