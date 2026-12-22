// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { useT } from "@/i18n";
import type { AnnotationLocation } from "./document-annotations";

/** Where a selection is, for its reader: "Lines 12–14", "Page 3", "Costs!B7". Null when nothing short says it. */
export function annotationPlace(location: AnnotationLocation | undefined, t: ReturnType<typeof useT>): string | null {
  if (!location) return null;
  const { lines, page, slide, sheet, cells, section } = location;
  if (lines) {
    const [from, to] = lines;
    return from === to ? t("browser.annotate.line", { line: from }) : t("browser.annotate.lines", { from, to });
  }
  if (page) return t("browser.annotate.pageNumber", { page });
  if (slide) return t("browser.annotate.slide", { slide });
  if (cells) return sheet ? `${sheet}!${cells}` : cells;
  return section ?? null;
}
