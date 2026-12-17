// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import "@/i18n/en/surfaces";
import { useCallback, useEffect, useState } from "react";
import { usePinnedModelsStore } from "@/features/model-picker/components/model-selector/pinned-models";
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

export interface DeleteWithUsers {
  /** Installed models that need these shared assets; deleting them is what unblocks this one. */
  users: string[];
  /** Everything the combined delete frees: the users, this repo, and assets they leave orphaned. */
  bytes: number;
  /** Deletes the users and their other orphaned assets; the caller then deletes this repo. */
  run: () => Promise<void>;
}

/** For a blocked delete, the one-click way through: delete the models using these files too. */
export function useDeleteWithUsers(impact: DeleteImpact | null): DeleteWithUsers | null {
  const hfToken = useHfTokenStore((state) => state.token);
  const [plan, setPlan] = useState<{ users: string[]; bytes: number; extra: string[] } | null>(
    null,
  );
  const users = impact?.blocked_by ?? [];
  const usersKey = users.join("\u0001");
  useEffect(() => {
    setPlan(null);
    // A model cached in several folders can't be deleted unambiguously from here; the plain block stays.
    if (!impact || users.length === 0 || impact.blocked_by_single_copy !== true) return;
    let cancelled = false;
    void Promise.all(
      users.map((id) => fetchDeleteImpact(id, undefined, undefined, hfToken || undefined)),
    ).then((userImpacts) => {
      // Offer it only when every user deletes cleanly on its own, so nothing cascades past this list.
      if (cancelled || userImpacts.some((u) => !u || u.blocked_by.length > 0)) return;
      const self = impact.repo_id.toLowerCase();
      const extra = new Map<string, number>();
      for (const u of userImpacts) {
        for (const c of u!.freeable_companions) {
          if (c.repo_id.toLowerCase() !== self) extra.set(c.repo_id, c.size_bytes);
        }
      }
      const bytes =
        impact.reclaimed_bytes +
        userImpacts.reduce((sum, u) => sum + u!.reclaimed_bytes, 0) +
        Array.from(extra.values()).reduce((sum, n) => sum + n, 0);
      setPlan({ users, bytes, extra: Array.from(extra.keys()) });
    });
    return () => {
      cancelled = true;
    };
    // usersKey stands in for the users array, which is a fresh object per render.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [impact, usersKey, hfToken]);
  const run = useCallback(async () => {
    if (!plan) return;
    const token = hfToken || undefined;
    for (const id of plan.users) {
      await deleteCachedModel(id, undefined, token);
      usePinnedModelsStore.getState().unpinRepo(id);
    }
    // only_if_orphan: the server refuses any of these that something still needs.
    for (const id of plan.extra) {
      await deleteCachedModel(id, undefined, token, undefined, true);
    }
  }, [plan, hfToken]);
  if (!plan) return null;
  return { users: plan.users, bytes: plan.bytes, run };
}

function shortName(repoId: string): string {
  return repoId.includes("/") ? repoId.slice(repoId.indexOf("/") + 1) : repoId;
}

/** Button text and the line explaining it, for a blocked delete that can take its users along. */
export function deleteWithUsersCopy(withUsers: DeleteWithUsers): { button: string; hint: string } {
  const models = joinNames(withUsers.users.map(shortName));
  return {
    button: translate("composerModelPicker.deleteImpact.deleteWithUsersButton", { models }),
    hint: translate("composerModelPicker.deleteImpact.deleteWithUsersHint", {
      models,
      size: formatBytes(withUsers.bytes),
    }),
  };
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

/** report reclaimed and retained bytes, but render nothing when the preview is unavailable. */
export function DeleteImpactSummary({ impact }: { impact: DeleteImpact | null }) {
  const t = useT();
  if (!impact) return null;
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
