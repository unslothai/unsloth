// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  ArrowTurnBackwardIcon,
  CheckmarkCircle02Icon,
} from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { useEffect, useRef, useState } from "react";

import { Button } from "@/components/ui/button";
import { InfoHint } from "@/components/ui/info-hint";
import {
  type ModelRef,
  type Recipe,
  clearModelSettings,
  recipeFor,
  recommendedRecipe,
  saveModelSettings,
  useMediaCatalog,
  useSavedModelSettings,
} from "@/features/media-catalog";
import { toast } from "@/lib/toast";

type Kind = "image" | "video";
export interface FormSettings {
  steps: number;
  guidance: number;
  width?: number;
  height?: number;
}

export interface ModelSettings {
  /** What the model starts from: the user's own settings, else the recommended ones. */
  start: Recipe;
  recommended: Recipe;
}

export function modelSettings(
  kind: Kind,
  model: ModelRef,
  reported?: FormSettings | null,
): ModelSettings {
  return {
    start: recipeFor(kind, model.repoId, model, reported),
    recommended: recommendedRecipe(kind, model, reported),
  };
}

/** `modelSettings`, kept current as the server's list and the saved settings arrive. */
export function useModelSettings(
  kind: Kind,
  model: ModelRef | null,
  reported?: FormSettings | null,
): ModelSettings | null {
  useMediaCatalog();
  useSavedModelSettings(kind, model?.repoId, model?.filename);
  return model ? modelSettings(kind, model, reported) : null;
}

/** The loaded model as a pick names it, so both find the same saved settings. */
export function loadedModelRef(
  status:
    | {
        loaded: boolean;
        repo_id: string | null;
        display_repo_id?: string | null;
        gguf_filename?: string | null;
      }
    | null
    | undefined,
  family?: string | null,
): ModelRef | null {
  const repoId = status?.loaded
    ? (status.display_repo_id ?? status.repo_id)
    : null;
  return repoId ? { repoId, filename: status?.gguf_filename, family } : null;
}

/** "unsloth/FLUX.2-klein-4B-GGUF" -> "FLUX.2-klein-4B" */
export function modelShortName({ repoId, filename }: ModelRef): string {
  const base = (text: string) =>
    text.split(/[\\/]/).filter(Boolean).pop() ?? "";
  const name =
    /^([\\/~.]|[a-z]:)/i.test(repoId) && filename
      ? base(filename)
      : base(repoId);
  return name.replace(/\.(gguf|safetensors)$/i, "").replace(/-gguf$/i, "");
}

export const sameSettings = (a: FormSettings, b: FormSettings): boolean =>
  a.steps === b.steps &&
  a.guidance === b.guidance &&
  a.width === b.width &&
  a.height === b.height;

function settingsText({
  steps,
  guidance,
  width,
  height,
}: FormSettings): string {
  const parts = [
    `${steps} ${steps === 1 ? "step" : "steps"}`,
    `guidance ${guidance}`,
  ];
  if (width && height) parts.push(`${width} × ${height}`);
  return parts.join(" · ");
}

const toastId = (kind: Kind) => `${kind}-model-settings`;

/** Says that a newly picked model replaced the form's settings, and offers the old ones back. */
export function announceModelSettings(
  kind: Kind,
  model: ModelRef,
  applied: FormSettings,
  undo: () => void,
): void {
  toast.info(`Settings updated for ${modelShortName(model)}`, {
    id: toastId(kind),
    description: settingsText(applied),
    action: { label: "Undo", onClick: undo },
  });
}

export const dismissModelSettings = (kind: Kind) =>
  void toast.dismiss(toastId(kind));

const LABEL: Record<Recipe["source"], string> = {
  saved: "Your settings",
  recommended: "Recommended",
  family: "Recommended",
  guess: "Best guess",
};
const HINT: Record<Recipe["source"], string> = {
  saved:
    "The settings you saved for this model. They apply every time you pick it.",
  recommended:
    "Tested settings for this model. They apply every time you pick it.",
  family:
    "The usual settings for this type of model. They apply every time you pick it.",
  guess:
    "Unsloth does not know this model, so these are typical values. If results look wrong, try more steps or a higher guidance.",
};

/** Where the current settings come from, with a way back to them and a way to keep changed ones. */
export function ModelSettingsBar({
  kind,
  model,
  settings,
  current,
  changed,
  onApply,
}: {
  kind: Kind;
  model: ModelRef;
  settings: ModelSettings;
  current: FormSettings;
  changed: boolean;
  onApply: (recipe: Recipe) => void;
}) {
  const { start, recommended } = settings;
  const [busy, setBusy] = useState(false);
  const saved = start.source === "saved";
  // Saved settings that arrive after the page still reach a form nobody has touched.
  const key = `${model.repoId}\0${model.filename ?? ""}`;
  const last = useRef({ key, saved, changed });
  useEffect(() => {
    const before = last.current;
    last.current = { key, saved, changed };
    if (before.key === key && saved && !before.saved && !before.changed)
      onApply(start);
  });

  const run = async (
    write: Promise<boolean>,
    done: string,
    then?: () => void,
  ) => {
    setBusy(true);
    const ok = await write;
    setBusy(false);
    if (!ok) return;
    then?.();
    toast.success(done);
  };
  const button =
    "h-6 rounded-full px-2 text-ui-12 text-muted-foreground hover:text-foreground";
  return (
    <div
      data-testid="model-settings"
      className="ml-auto flex min-h-6 flex-wrap items-center justify-end gap-x-1"
    >
      {!changed && (
        <span className="flex items-center gap-1 text-ui-12 text-muted-foreground">
          <InfoHint>
            {HINT[start.source]}
            <span className="mt-1 block tabular-nums">
              {settingsText(start)}
            </span>
          </InfoHint>
          <HugeiconsIcon
            icon={CheckmarkCircle02Icon}
            strokeWidth={1.75}
            className="size-3.5 text-control-accent"
          />
          {LABEL[start.source]}
        </span>
      )}
      <span className="-mr-2 flex items-center empty:hidden">
        {changed ? (
          <>
            <Button
              type="button"
              variant="ghost"
              size="sm"
              className={button}
              title={`Back to ${settingsText(start)}`}
              onClick={() => onApply(start)}
            >
              Reset
            </Button>
            <Button
              type="button"
              variant="ghost"
              size="sm"
              className={button}
              disabled={busy}
              title={`Use these settings every time you pick ${modelShortName(model)}`}
              onClick={() =>
                void run(
                  saveModelSettings(
                    kind,
                    model.repoId,
                    model.filename,
                    current,
                  ),
                  `Saved as default for ${modelShortName(model)}`,
                )
              }
            >
              Save as default
            </Button>
          </>
        ) : saved ? (
          <Button
            type="button"
            variant="ghost"
            size="sm"
            className={button}
            disabled={busy}
            title={`Forget your settings and go back to ${settingsText(recommended)}`}
            onClick={() =>
              void run(
                clearModelSettings(kind, model.repoId, model.filename),
                `Recommended settings are back for ${modelShortName(model)}`,
                () => onApply(recommended),
              )
            }
          >
            Use recommended
          </Button>
        ) : null}
      </span>
    </div>
  );
}

/** Beside a slider that moved away from the model's own value. */
export function ResetValue({
  label,
  value,
  onReset,
}: { label: string; value: number; onReset: () => void }) {
  return (
    <button
      type="button"
      aria-label={`Reset ${label.toLowerCase()} to ${value}`}
      title={`Reset to ${value}`}
      onClick={onReset}
      className="grid size-5 shrink-0 place-items-center rounded-full text-muted-foreground outline-none hover:bg-accent hover:text-foreground focus-visible:ring-2 focus-visible:ring-ring"
    >
      <HugeiconsIcon
        icon={ArrowTurnBackwardIcon}
        strokeWidth={2}
        className="size-3"
      />
    </button>
  );
}
