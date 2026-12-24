// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { NewBadge } from "@/components/new-badge";
import { Button } from "@/components/ui/button";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { getAuthSessionEpoch } from "@/features/auth";
import { getHfToken } from "@/features/hub";
import {
  checkDatasetFormat,
  previewCell,
  useRlWorkspaceStore,
  useTrainingConfigStore,
  useTrainingRuntimeStore,
  RL_IGNORE,
  RL_REQUIRED_ROLES,
  RL_ROLES,
  type RlObjective,
  type RlRole,
  isRlRole,
  joinedPromptColumns,
  resolveRlMapping,
  rlStartMissing,
  syncRlMapping,
} from "@/features/training";
import { type TranslationKey, useT } from "@/i18n";
import { cn } from "@/lib/utils";
import {
  AiChat02Icon,
  Cancel01Icon,
  Message01Icon,
  RefreshIcon,
  Target02Icon,
  Tick02Icon,
  ViewOffIcon,
} from "@hugeicons/core-free-icons";
import { HugeiconsIcon, type IconSvgElement } from "@hugeicons/react";
import {
  type ReactElement,
  useCallback,
  useEffect,
  useRef,
  useState,
} from "react";
import { useShallow } from "zustand/react/shallow";
import { RL_PANEL_CLASS } from "./rl-panel";

const ROLE_LABEL: Record<RlRole, TranslationKey> = {
  prompt: "rl.dataset.role.prompt",
  answer: "rl.dataset.role.answer",
  chosen: "rl.dataset.role.chosen",
  rejected: "rl.dataset.role.rejected",
  system: "rl.dataset.role.system",
};
const ROLE_ICON: Record<RlRole, IconSvgElement> = {
  prompt: Message01Icon,
  answer: Target02Icon,
  chosen: Tick02Icon,
  rejected: Cancel01Icon,
  system: AiChat02Icon,
};
const ROLE_TONE: Record<RlRole, string> = {
  prompt: "text-sky-700 dark:text-sky-300",
  answer: "text-amber-700 dark:text-amber-300",
  chosen: "text-emerald-700 dark:text-emerald-300",
  rejected: "text-rose-700 dark:text-rose-300",
  system: "text-violet-700 dark:text-violet-300",
};
const IGNORE = "__ignore";

function RoleChip({
  role,
  mapped,
  required,
}: {
  role: RlRole;
  mapped: boolean;
  required: boolean;
}): ReactElement {
  const t = useT();
  return (
    <span
      className={cn(
        "inline-flex items-center gap-1 rounded-full px-2 py-0.5 text-ui-10 font-medium",
        mapped
          ? "bg-emerald-100 text-emerald-700 dark:bg-emerald-950/50 dark:text-emerald-300"
          : required
            ? "bg-amber-100 text-amber-700 dark:bg-amber-950/50 dark:text-amber-300"
            : "bg-muted text-muted-foreground",
      )}
    >
      <HugeiconsIcon
        icon={mapped ? Tick02Icon : ROLE_ICON[role]}
        className="size-3"
      />
      {t(ROLE_LABEL[role])}
    </span>
  );
}

export function RlDatasetRoles({
  objective,
}: {
  objective: RlObjective;
}): ReactElement {
  const t = useT();
  const config = useTrainingConfigStore(
    useShallow((s) => ({
      datasetSource: s.datasetSource,
      dataset: s.dataset,
      uploadedFile: s.uploadedFile,
      datasetSubset: s.datasetSubset,
      datasetSplit: s.datasetSplit,
      datasetKnownCached: s.datasetKnownCached,
      datasetLocalPath: s.datasetLocalPath,
      mapping: s.rlRoleMapping,
      setMapping: s.setRlRoleMapping,
      grpoRewards: s.grpoRewards,
    })),
  );
  const { previewRow, setPreviewRow, library, setStartMissing } =
    useRlWorkspaceStore(
      useShallow((s) => ({
        previewRow: s.previewRow,
        setPreviewRow: s.setPreviewRow,
        library: s.library,
        setStartMissing: s.setStartMissing,
      })),
    );
  // Columns stay tied to their dataset so a switch never maps roles from the previous one.
  const [loaded, setLoaded] = useState<{ key: string; columns: string[] } | null>(
    null,
  );
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const latestRequest = useRef(0);
  const roles = RL_ROLES[objective];
  const datasetName =
    config.datasetSource === "huggingface"
      ? config.dataset
      : config.datasetSource === "upload"
        ? config.uploadedFile
        : null;

  const { datasetSubset, datasetSplit, mapping } = config;
  // Same cache choice as the store's dataset check, so a cached snapshot shows its own columns.
  const preferLocalCache =
    config.datasetSource === "huggingface" && config.datasetKnownCached;
  const localPath = preferLocalCache ? config.datasetLocalPath : null;
  const datasetKey = JSON.stringify([
    datasetName,
    datasetSubset,
    datasetSplit,
    localPath,
  ]);
  const columns = loaded?.key === datasetKey ? loaded.columns : null;
  const loadColumns = useCallback(async () => {
    // The row is the reward tester's reference: never show one dataset's under another.
    setPreviewRow(null);
    if (!datasetName) {
      return;
    }
    // The split changes just after the dataset: a reply for the old one must not land last.
    const request = ++latestRequest.current;
    const epoch = getAuthSessionEpoch();
    const current = () =>
      request === latestRequest.current && epoch === getAuthSessionEpoch();
    setLoading(true);
    setError(null);
    try {
      const res = await checkDatasetFormat({
        datasetName,
        hfToken: getHfToken() || null,
        subset: datasetSubset,
        split: datasetSplit,
        isVlm: false,
        preferLocalCache,
        localPath,
      });
      if (current()) {
        setLoaded({ key: datasetKey, columns: res.columns });
        setPreviewRow(res.preview_samples?.[0] ?? null);
      }
    } catch (err) {
      if (current()) {
        setLoaded(null);
        setPreviewRow(null);
        setError(err instanceof Error ? err.message : String(err));
      }
    } finally {
      if (current()) {
        setLoading(false);
      }
    }
  }, [
    datasetName,
    datasetSubset,
    datasetSplit,
    preferLocalCache,
    localPath,
    datasetKey,
    setPreviewRow,
  ]);

  useEffect(() => {
    let live = true;
    void Promise.resolve().then(() => {
      if (live) void loadColumns();
    });
    // The preview row is shared: a reply landing after unmount must not overwrite it.
    return () => {
      live = false;
      latestRequest.current += 1;
    };
  }, [loadColumns]);

  const starting = useTrainingRuntimeStore((s) => s.isStarting);
  useEffect(() => {
    // A Start in flight compares its whole request, so filling roles now would cancel it.
    if (!columns || starting) {
      return;
    }
    const next = syncRlMapping(objective, columns, mapping);
    if (JSON.stringify(next) !== JSON.stringify(mapping)) {
      useTrainingConfigStore.setState({ rlRoleMapping: next });
    }
  }, [columns, objective, mapping, starting]);

  const setRole = (column: string, role: string) => {
    const next = { ...config.mapping };
    if (role === IGNORE) {
      next[column] = RL_IGNORE;
    } else {
      for (const [col, r] of Object.entries(next)) {
        if (r === role) {
          delete next[col];
        }
      }
      next[column] = role;
    }
    config.setMapping(next);
  };

  const selectedRewards = new Set(config.grpoRewards.map((r) => r.name));
  const compareTo = library
    .filter((r) => selectedRewards.has(r.name) && !r.shadowed)
    .map((r) => r.rule?.compare_to)
    .filter((c): c is string => typeof c === "string");
  const missing = columns
    ? rlStartMissing(objective, columns, config.mapping, compareTo)
    : [];
  // Training joins these to the prompt, so they read as Prompt until set to Ignore.
  const joined = joinedPromptColumns(
    objective,
    columns ?? [],
    config.mapping,
    compareTo,
    previewRow,
  );
  const joinedColumns = [...joined.before, ...joined.after];
  const missingKey = columns ? JSON.stringify(missing) : null;
  useEffect(() => {
    setStartMissing(missingKey === null ? null : JSON.parse(missingKey));
  }, [missingKey, setStartMissing]);
  useEffect(() => () => setStartMissing(null), [setStartMissing]);
  const mappedRoles = new Set(Object.values(config.mapping));
  const required = RL_REQUIRED_ROLES[objective];
  const chipRoles = roles.filter(
    (role) =>
      required.includes(role) || role === "answer" || role === "prompt",
  );
  const implicitPrompt =
    columns !== null &&
    objective !== "grpo" &&
    missing.length === 0 &&
    !Object.values(
      resolveRlMapping(objective, columns, config.mapping),
    ).includes("prompt");

  return (
    <div className={RL_PANEL_CLASS}>
      <div className="flex flex-wrap items-start justify-between gap-2">
        <div className="min-w-0">
          <p className="flex items-center gap-1.5 text-xs font-medium text-foreground">
            {t("rl.dataset.title")}
            <NewBadge />
          </p>
          <p className="text-ui-11p5 text-muted-foreground/85">
            {t("rl.dataset.description")}
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-1.5">
          {columns &&
            chipRoles.map((role) => (
              <RoleChip
                key={role}
                role={role}
                mapped={mappedRoles.has(role)}
                required={required.includes(role)}
              />
            ))}
          <Button
            type="button"
            size="icon-sm"
            variant="ghost"
            aria-label={t("rl.dataset.loadColumns")}
            title={t("rl.dataset.loadColumns")}
            disabled={!datasetName}
            onClick={loadColumns}
          >
            <HugeiconsIcon
              icon={RefreshIcon}
              className={cn("size-3.5", loading && "animate-spin")}
            />
          </Button>
        </div>
      </div>
      {config.datasetSource === "s3" ? (
        <p className="text-ui-11p5 text-destructive">
          {t("rl.dataset.s3Unsupported")}
        </p>
      ) : (
        !datasetName && (
          <p className="text-ui-11p5 text-muted-foreground">
            {t("rl.dataset.noDataset")}
          </p>
        )
      )}
      {error && (
        <p className="text-ui-11p5 text-destructive">
          {t("rl.dataset.error", { error })}
        </p>
      )}
      {loading && !columns && (
        <p className="text-ui-11p5 text-muted-foreground">
          {t("rl.dataset.loading")}
        </p>
      )}
      {columns && columns.length > 0 && (
        <div className="flex flex-col">
          <div className="grid grid-cols-[minmax(0,9rem)_minmax(0,1fr)_calc(220px*var(--ui-space-scale,1))] gap-3 pb-1.5 text-ui-10 uppercase tracking-[0.05em] text-muted-foreground/70">
            <span>{t("rl.dataset.columnHeader")}</span>
            <span>{t("rl.dataset.sampleHeader")}</span>
            <span>{t("rl.dataset.roleHeader")}</span>
          </div>
          {columns.map((column) => {
            const mapped = config.mapping[column] as RlRole | undefined;
            const role = mapped && roles.includes(mapped) ? mapped : undefined;
            const sample = previewCell(previewRow?.[column]);
            return (
              <div
                key={column}
                className="grid grid-cols-[minmax(0,9rem)_minmax(0,1fr)_calc(220px*var(--ui-space-scale,1))] items-center gap-3 border-t border-border/50 py-2"
              >
                <span className="truncate font-mono text-xs text-foreground">
                  {column}
                </span>
                <span
                  className="truncate text-ui-11p5 text-muted-foreground"
                  title={sample}
                >
                  {sample || "—"}
                </span>
                <Select
                  value={
                    role ?? (joinedColumns.includes(column) ? "prompt" : IGNORE)
                  }
                  onValueChange={(next) => setRole(column, next)}
                >
                  <SelectTrigger size="sm" className="w-full">
                    <SelectValue />
                  </SelectTrigger>
                  <SelectContent>
                    <SelectItem value={IGNORE}>
                      {t("rl.dataset.role.ignore")}
                    </SelectItem>
                    {roles.map((r: RlRole) => (
                      <SelectItem key={r} value={r}>
                        <span className="flex items-center gap-1.5">
                          <HugeiconsIcon
                            icon={ROLE_ICON[r]}
                            className={cn("size-3.5", ROLE_TONE[r])}
                          />
                          {t(ROLE_LABEL[r])}
                        </span>
                      </SelectItem>
                    ))}
                  </SelectContent>
                </Select>
              </div>
            );
          })}
        </div>
      )}
      {columns && missing.length > 0 && (
        <p className="text-ui-11p5 text-amber-700 dark:text-amber-300">
          {t("rl.dataset.missing", {
            roles: missing
              .map((name) => (isRlRole(name) ? t(ROLE_LABEL[name]) : name))
              .join(", "),
          })}
        </p>
      )}
      {implicitPrompt && (
        <p className="text-ui-11p5 text-muted-foreground/85">
          {t("rl.dataset.implicitPrompt", {
            prompt: t(ROLE_LABEL.prompt),
            chosen: t(ROLE_LABEL.chosen),
            rejected: t(ROLE_LABEL.rejected),
          })}
        </p>
      )}
      {objective === "grpo" && (
        <p className="flex items-center gap-1.5 text-ui-11p5 text-muted-foreground/85">
          <HugeiconsIcon icon={ViewOffIcon} className="size-3.5 shrink-0" />
          {t("rl.dataset.answerNote")}
        </p>
      )}
    </div>
  );
}
