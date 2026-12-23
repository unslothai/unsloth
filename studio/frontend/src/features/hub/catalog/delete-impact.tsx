// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import "@/i18n/en/surfaces";
import { useEffect, useState } from "react";
import { formatBytes } from "@/features/hub/lib/format";
import { translate, useT } from "@/i18n";
import { deleteCachedModel, fetchDeleteImpact, type DeleteImpact } from "../inventory";
import { useHfTokenStore } from "../stores/hf-token-store";

/** preview reclaimed and shared companion bytes; return `null` so confirmation stays available. */
export function useDeleteImpact(
  open: boolean,
  repoId: string,
  variant?: string | null,
  cachePath?: string | null,
): DeleteImpact | null {
  const [impact, setImpact] = useState<DeleteImpact | null>(null);
  const hfToken = useHfTokenStore((state) => state.token);
  useEffect(() => {
    if (!open) {
      setImpact(null);
      return;
    }
    let cancelled = false;
    void fetchDeleteImpact(
      repoId,
      variant ?? undefined,
      cachePath ?? undefined,
      hfToken || undefined,
    ).then((result) => {
      if (!cancelled) setImpact(result);
    });
    return () => {
      cancelled = true;
    };
  }, [open, repoId, variant, cachePath, hfToken]);
  return impact;
}

function joinNames(names: string[]): string {
  if (names.length < 2) return names.join("");
  if (names.length === 2) {
    return translate("composerModelPicker.deleteImpact.namesPair", { first: names[0], second: names[1] });
  }
  return translate("composerModelPicker.deleteImpact.namesMore", {
    first: names[0],
    second: names[1],
    count: names.length - 2,
  });
}

function copiesToDeleteFirst(impact: DeleteImpact | null) {
  return impact?.blocked_by.length ? (impact.delete_with ?? []) : [];
}

/** Offer to delete the models still using these files too; stay blocked when the server lists none. */
export function deleteConfirmGate(impact: DeleteImpact | null): {
  blocked: boolean;
  confirmLabel?: string;
} {
  const others = new Set(copiesToDeleteFirst(impact).map((copy) => copy.repo_id)).size;
  if (others === 0) return { blocked: (impact?.blocked_by.length ?? 0) > 0 };
  return {
    blocked: false,
    confirmLabel:
      others === 1
        ? translate("composerModelPicker.deleteImpact.deleteBoth")
        : translate("composerModelPicker.deleteImpact.deleteAll", { count: others + 1 }),
  };
}

/** Delete the models the dialog listed, so the caller's own delete is no longer refused. */
export async function deleteListedDependents(impact: DeleteImpact | null): Promise<void> {
  const copies = copiesToDeleteFirst(impact);
  if (!impact || copies.length === 0) return;
  const together: Record<string, string | null> = { [impact.repo_id]: impact.variant ?? null };
  for (const copy of copies) together[copy.repo_id] = null;
  const hfToken = useHfTokenStore.getState().token || undefined;
  for (const copy of copies) {
    const path = copy.cache_ref ?? copy.cache_path;
    await deleteCachedModel(copy.repo_id, undefined, hfToken, path, false, together);
  }
}

/** report reclaimed and retained bytes, but render nothing when the preview is unavailable. */
export function DeleteImpactSummary({ impact }: { impact: DeleteImpact | null }) {
  const t = useT();
  if (!impact) return null;
  const together = copiesToDeleteFirst(impact);
  if (together.length > 0) {
    const total = together.reduce((sum, copy) => sum + copy.size_bytes, impact.reclaimed_bytes);
    return (
      <span className="mt-2 block space-y-1 text-ui-12p5" data-testid="delete-impact-together">
        <span className="block text-destructive">
          {t("composerModelPicker.deleteImpact.together")}
        </span>
        {together.map((copy) => (
          <span
            key={`${copy.repo_id}${copy.cache_ref ?? copy.cache_path ?? ""}`}
            className="block break-all font-medium text-foreground"
          >
            {copy.repo_id} ({formatBytes(copy.size_bytes)})
          </span>
        ))}
        <span className="block text-foreground">
          {t("composerModelPicker.deleteImpact.reclaimed", { size: formatBytes(total) })}
        </span>
      </span>
    );
  }
  if (impact.blocked_by.length > 0) {
    return (
      <span className="mt-2 block text-ui-12p5 text-destructive">
        {t("composerModelPicker.deleteImpact.blocked", { models: joinNames(impact.blocked_by) })}
      </span>
    );
  }
  const retained = impact.retained_companions.reduce((sum, c) => sum + c.size_bytes, 0);
  const freeable = impact.freeable_companions.reduce((sum, c) => sum + c.size_bytes, 0);
  return (
    <span className="mt-2 block space-y-1 text-ui-12p5">
      {impact.cache_path && (
        <span className="block break-all text-muted-foreground" data-testid="delete-impact-folder">
          {t("composerModelPicker.deleteImpact.folder", { path: impact.cache_path })}
        </span>
      )}
      <span className="block text-foreground" data-testid="delete-impact-reclaimed">
        {t("composerModelPicker.deleteImpact.reclaimed", { size: formatBytes(impact.reclaimed_bytes) })}
      </span>
      {retained > 0 ? (
        <span className="block text-muted-foreground" data-testid="delete-impact-retained">
          {t("composerModelPicker.deleteImpact.retained", {
            size: formatBytes(retained),
            assets: joinNames(impact.retained_companions.map((c) => c.repo_id)),
            models: joinNames(
              Array.from(new Set(impact.retained_companions.flatMap((c) => c.needed_by))),
            ),
          })}
        </span>
      ) : null}
      {freeable > 0 ? (
        <span className="block text-muted-foreground" data-testid="delete-impact-freeable">
          {t("composerModelPicker.deleteImpact.freeable", {
            size: formatBytes(freeable),
            assets: joinNames(impact.freeable_companions.map((c) => c.repo_id)),
          })}
        </span>
      ) : null}
    </span>
  );
}
