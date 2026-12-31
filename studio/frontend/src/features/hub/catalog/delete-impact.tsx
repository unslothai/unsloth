// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import "@/i18n/en/surfaces";
import { useEffect, useState } from "react";
import { formatBytes } from "@/features/hub/lib/format";
import { translate, useT } from "@/i18n";
import {
  type CachedCopyInfo,
  type DeleteImpact,
  type LocalDeletePlan,
  type LocalDeleteResult,
  fetchDeleteImpact,
  fetchLocalDeletePlan,
} from "../inventory";
import { useHfTokenStore } from "../stores/hf-token-store";

/** Returns null on failure so confirmation stays available. */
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

export interface LocalDeleteQuestion {
  /** Null while the folder is read, or when there is nothing to ask. */
  plan: LocalDeletePlan | null;
  /** Delete stays off until the plan is there, and when it refuses. */
  blocked: boolean;
}

/** Like `useDeleteImpact`, for a model outside the Hugging Face cache; no `path` asks nothing. */
export function useLocalDeletePlan(
  open: boolean,
  path: string | null | undefined,
  id?: string,
  trained?: boolean,
): LocalDeleteQuestion {
  const asked = open && Boolean(path);
  const [plan, setPlan] = useState<LocalDeletePlan | null>(null);
  useEffect(() => {
    setPlan(null);
    if (!asked || !path) return;
    let cancelled = false;
    fetchLocalDeletePlan(path, id, trained)
      .catch((err: unknown) => ({
        file_count: 0,
        size_bytes: 0,
        kept: [],
        kept_count: 0,
        refusal:
          err instanceof Error
            ? err.message
            : translate("composerModelPicker.rowMenu.deleteFailed"),
      }))
      .then((result) => {
        if (!cancelled) setPlan(result);
      });
    return () => {
      cancelled = true;
    };
  }, [asked, path, id, trained]);
  return { plan, blocked: asked && (!plan || Boolean(plan.refusal)) };
}

/** Names what a delete left in the folder, for the line in the question and the toast after it. */
export function localKeptLine({ kept = [], kept_count = 0 }: LocalDeleteResult): string | undefined {
  if (kept_count === 0) return undefined;
  const names = [...kept, ...Array<string>(Math.max(0, kept_count - kept.length)).fill("")];
  return translate("composerModelPicker.deleteImpact.localKept", { names: joinNames(names) });
}

export function LocalDeletePlanSummary({ plan, blocked }: LocalDeleteQuestion) {
  const t = useT();
  if (!plan) {
    return blocked ? (
      <span className="mt-2 block text-ui-12p5" data-testid="local-delete-counting">
        {t("composerModelPicker.deleteImpact.localCounting")}
      </span>
    ) : null;
  }
  if (plan.refusal) {
    return (
      <span className="mt-2 block text-ui-12p5 text-destructive" data-testid="local-delete-refusal">
        {plan.refusal.replace(/\.?$/, ".")}
      </span>
    );
  }
  if (plan.file_count === 0) return null;
  const kept = localKeptLine(plan);
  return (
    <span className="mt-2 block space-y-1 text-ui-12p5">
      <span className="block text-foreground" data-testid="local-delete-files">
        {t("composerModelPicker.deleteImpact.localFiles", {
          count: plan.file_count,
          size: formatBytes(plan.size_bytes),
        })}
      </span>
      {kept && (
        <span className="block break-words" data-testid="local-delete-kept">
          {kept}
        </span>
      )}
    </span>
  );
}

export function ForeignFilesNote({ path }: { path: string | null | undefined }) {
  const t = useT();
  const { foreign, foreign_count = 0 } = useLocalDeletePlan(true, path, undefined, true).plan ?? {};
  if (!foreign?.length) return null;
  const names = foreign
    .map(([name, count]) => {
      if (count === null) return name;
      if (count === 1) return t("composerModelPicker.deleteImpact.foreignFolderOne", { name });
      return t("composerModelPicker.deleteImpact.foreignFolder", { name, count });
    })
    .join(", ");
  const count = foreign_count - foreign.length;
  return (
    <span className="late-line-shield mt-2 block break-words text-ui-12p5 text-foreground" data-testid="delete-foreign">
      {t("composerModelPicker.deleteImpact.foreign", {
        names: count > 0 ? t("composerModelPicker.deleteImpact.foreignMore", { names, count }) : names,
      })}
    </span>
  );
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

/** The confirmed delete must name these listed copies. */
export function listedDependents(impact: DeleteImpact | null): CachedCopyInfo[] {
  return impact?.blocked_by.length ? (impact.delete_with ?? []) : [];
}

export function deleteConfirmGate(impact: DeleteImpact | null): {
  blocked: boolean;
  confirmLabel?: string;
} {
  const others = new Set(listedDependents(impact).map((copy) => copy.repo_id)).size;
  if (others === 0) return { blocked: (impact?.blocked_by.length ?? 0) > 0 };
  return {
    blocked: false,
    confirmLabel:
      others === 1
        ? translate("composerModelPicker.deleteImpact.deleteBoth")
        : translate("composerModelPicker.deleteImpact.deleteAll", { count: others + 1 }),
  };
}

export function DeleteImpactSummary({ impact }: { impact: DeleteImpact | null }) {
  const t = useT();
  if (!impact) return null;
  const together = listedDependents(impact);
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
    const ownFiles = impact.own_files_blocking ?? [];
    return (
      <span className="mt-2 block space-y-1 text-ui-12p5 [overflow-wrap:anywhere]">
        <span className="block text-destructive">
          {t("composerModelPicker.deleteImpact.blocked", { models: joinNames(impact.blocked_by) })}
        </span>
        {ownFiles.length > 0 ? (
          <span className="block text-muted-foreground" data-testid="delete-impact-own-files">
            {t("composerModelPicker.deleteImpact.ownFiles", { names: joinNames(ownFiles) })}
          </span>
        ) : null}
      </span>
    );
  }
  const retained = impact.retained_companions.reduce((sum, c) => sum + c.size_bytes, 0);
  const freeable = impact.freeable_companions.reduce((sum, c) => sum + c.size_bytes, 0);
  const ownParts = impact.own_parts ?? [];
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
      {impact.unread_folders?.length ? (
        <span className="block text-destructive [overflow-wrap:anywhere]" data-testid="delete-impact-unread">
          {t("composerModelPicker.deleteImpact.unread", { path: joinNames(impact.unread_folders) })}
        </span>
      ) : null}
      {ownParts.length > 0 ? (
        <span className="block text-muted-foreground" data-testid="delete-impact-own-parts">
          {t("composerModelPicker.deleteImpact.ownParts", {
            size: formatBytes(ownParts.reduce((sum, part) => sum + part.size_bytes, 0)),
            assets: joinNames([...new Set(ownParts.map((part) => part.repo_id))]),
          })}
        </span>
      ) : null}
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
