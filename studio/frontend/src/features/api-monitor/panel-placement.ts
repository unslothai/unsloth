// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

export interface PanelRect {
  left: number;
  top: number;
  right: number;
  bottom: number;
}

export interface PanelSize {
  width: number;
  height: number;
}

export interface PanelViewport {
  width: number;
  height: number;
}

export interface PanelAnchor {
  left: number;
  top: number;
}

export const PANEL_MARGIN = 16;
export const PANEL_GAP = 8;
/** Clears the navbar or Tauri titlebar, which publish no box. */
export const PANEL_TOP_MARGIN = 64;

interface Candidate {
  anchor: PanelAnchor;
  clearRank: number;
  refugeRank: number;
}

function overlapArea(
  anchor: PanelAnchor,
  size: PanelSize,
  box: PanelRect,
): number {
  const width =
    Math.min(anchor.left + size.width, box.right) -
    Math.max(anchor.left, box.left);
  const height =
    Math.min(anchor.top + size.height, box.bottom) -
    Math.max(anchor.top, box.top);
  return width > 0 && height > 0 ? width * height : 0;
}

export function clampPanelToViewport(
  anchor: PanelAnchor,
  size: PanelSize,
  viewport: PanelViewport,
): PanelAnchor {
  return {
    left: Math.max(
      PANEL_MARGIN,
      Math.min(anchor.left, viewport.width - PANEL_MARGIN - size.width),
    ),
    top: Math.max(
      PANEL_TOP_MARGIN,
      Math.min(anchor.top, viewport.height - PANEL_MARGIN - size.height),
    ),
  };
}

function candidates(
  size: PanelSize,
  obstacles: readonly PanelRect[],
  viewport: PanelViewport,
): Candidate[] {
  const right = viewport.width - PANEL_MARGIN - size.width;
  const bottom = viewport.height - PANEL_MARGIN - size.height;
  const steps = [...obstacles]
    .sort((a, b) => b.top - a.top)
    .map((box) => ({ left: right, top: box.top - PANEL_GAP - size.height }));
  // Inferring the side from `left` misranks wide panels.
  const ordered: Array<PanelAnchor & { rightSide: boolean }> = [
    { left: right, top: bottom, rightSide: true },
    ...steps.map((step) => ({ ...step, rightSide: true })),
    { left: PANEL_MARGIN, top: bottom, rightSide: false },
    { left: PANEL_MARGIN, top: PANEL_TOP_MARGIN, rightSide: false },
    { left: right, top: PANEL_TOP_MARGIN, rightSide: true },
  ];
  return ordered.map((anchor, index) => {
    const placed = clampPanelToViewport(anchor, size, viewport);
    return {
      anchor: placed,
      clearRank: index,
      refugeRank:
        (anchor.rightSide ? 2 : 0) +
        (placed.top > viewport.height / 2 ? 0 : 1),
    };
  });
}

export function placeFloatingPanel(
  size: PanelSize,
  obstacles: readonly PanelRect[],
  viewport: PanelViewport,
): PanelAnchor {
  const options = candidates(size, obstacles, viewport);
  let best = options[0];
  let bestOverlap = Number.POSITIVE_INFINITY;
  for (const option of options) {
    let overlap = 0;
    for (const box of obstacles) {
      overlap += overlapArea(option.anchor, size, box);
    }
    if (overlap === 0) {
      return option.anchor;
    }
    if (
      overlap < bestOverlap ||
      (overlap === bestOverlap && option.refugeRank < best.refugeRank)
    ) {
      best = option;
      bestOverlap = overlap;
    }
  }
  return best.anchor;
}

export function isFullyCovered(
  anchor: PanelAnchor,
  size: PanelSize,
  obstacles: readonly PanelRect[],
): boolean {
  return obstacles.some(
    (box) =>
      box.left <= anchor.left &&
      box.top <= anchor.top &&
      box.right >= anchor.left + size.width &&
      box.bottom >= anchor.top + size.height,
  );
}
