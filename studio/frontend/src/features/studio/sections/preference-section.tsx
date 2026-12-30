// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { Input } from "@/components/ui/input";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import {
  PREFERENCE_METHODS,
  type PreferenceConfig,
  type PreferenceLossType,
  type PreferenceMethod,
} from "@/config/training";
import { preferenceLossTypes, useTrainingConfigStore } from "@/features/training";
import { type TranslationKey, useT } from "@/i18n";
import type { ReactElement } from "react";
import { useShallow } from "zustand/react/shallow";
import { ParamsRow } from "./params-section-controls";

const METHOD_LABELS: Record<PreferenceMethod, string> = {
  dpo: "DPO",
  orpo: "ORPO",
  kto: "KTO",
};

const METHOD_HINT_KEYS: Record<PreferenceMethod, TranslationKey> = {
  dpo: "studio.params.preferenceDpoHint",
  orpo: "studio.params.preferenceOrpoHint",
  kto: "studio.params.preferenceKtoHint",
};

const DEFAULT = "__default__";

function nullableNumber(raw: string): number | null {
  const value = Number(raw);
  return raw.trim() === "" || !Number.isFinite(value) ? null : value;
}

type ColumnField =
  | "promptColumn"
  | "chosenColumn"
  | "rejectedColumn"
  | "completionColumn"
  | "labelColumn";

const COLUMN_LABEL_KEYS: Record<ColumnField, TranslationKey> = {
  promptColumn: "studio.params.preferencePromptColumn",
  chosenColumn: "studio.params.preferenceChosenColumn",
  rejectedColumn: "studio.params.preferenceRejectedColumn",
  completionColumn: "studio.params.preferenceCompletionColumn",
  labelColumn: "studio.params.preferenceLabelColumn",
};

/** DPO / ORPO / KTO settings and the dataset column mapping; shown while the preference method is selected. */
export function PreferenceSection(): ReactElement | null {
  const t = useT();
  const { isPreference, preference, setPreference } = useTrainingConfigStore(
    useShallow((state) => ({
      isPreference: state.trainingMethod === "preference",
      preference: state.preference,
      setPreference: state.setPreference,
    })),
  );
  if (!isPreference) {
    return null;
  }

  const isKto = preference.method === "kto";
  const lossTypes = preferenceLossTypes(preference.method);
  const columns: ColumnField[] = isKto
    ? ["promptColumn", "completionColumn", "labelColumn", "chosenColumn", "rejectedColumn"]
    : ["promptColumn", "chosenColumn", "rejectedColumn"];

  const setMethod = (method: PreferenceMethod) => {
    const patch: Partial<PreferenceConfig> = { method };
    // A loss type belongs to one method; switching drops it back to TRL's default.
    if (
      preference.lossType &&
      !preferenceLossTypes(method).includes(preference.lossType)
    ) {
      patch.lossType = null;
    }
    setPreference(patch);
  };

  return (
    <div className="flex flex-col gap-4" data-testid="preference-section">
      <span className="text-xs font-medium text-muted-foreground">
        {t("studio.params.preferenceSettings")}
      </span>
      <ParamsRow label={t("studio.params.preferenceMethod")}>
        <Select
          value={preference.method}
          onValueChange={(value) => setMethod(value as PreferenceMethod)}
        >
          <SelectTrigger className="w-40" data-testid="preference-method">
            <SelectValue />
          </SelectTrigger>
          <SelectContent>
            {PREFERENCE_METHODS.map((method) => (
              <SelectItem key={method} value={method}>
                {METHOD_LABELS[method]}
              </SelectItem>
            ))}
          </SelectContent>
        </Select>
      </ParamsRow>
      <span className="text-xs text-muted-foreground" data-testid="preference-method-hint">
        {t(METHOD_HINT_KEYS[preference.method])}
      </span>
      {columns.map((field) => (
        <ParamsRow
          key={field}
          label={t(COLUMN_LABEL_KEYS[field])}
          tooltip={t(
            isKto
              ? "studio.params.preferenceKtoColumnTooltip"
              : "studio.params.preferenceColumnTooltip",
          )}
        >
          <Input
            value={preference[field]}
            placeholder={t("studio.params.grpoColumnAuto")}
            onChange={(event) => setPreference({ [field]: event.target.value })}
            className="w-40 font-mono"
            data-testid={`preference-${field}`}
          />
        </ParamsRow>
      ))}
      <div className="flex flex-col gap-2">
        <span className="text-xs font-medium text-muted-foreground">
          {t("studio.params.grpoSystemPrompt")}
        </span>
        <Input
          value={preference.systemPrompt}
          placeholder={t("studio.params.grpoSystemPromptPlaceholder")}
          onChange={(event) => setPreference({ systemPrompt: event.target.value })}
          className="w-full"
        />
      </div>
      <ParamsRow
        label={t("studio.params.preferenceBeta")}
        tooltip={t("studio.params.preferenceBetaTooltip")}
      >
        <Input
          type="number"
          min="0.01"
          max="10"
          step="0.01"
          placeholder={t("studio.params.preferenceTrlDefault")}
          value={preference.beta ?? ""}
          onChange={(event) =>
            setPreference({ beta: nullableNumber(event.target.value) })
          }
          className="w-48 font-mono"
          data-testid="preference-beta"
        />
      </ParamsRow>
      {lossTypes.length > 0 && (
        <ParamsRow label={t("studio.params.grpoLossType")}>
          <Select
            value={preference.lossType ?? DEFAULT}
            onValueChange={(value) =>
              setPreference({
                lossType:
                  value === DEFAULT ? null : (value as PreferenceLossType),
              })
            }
          >
            <SelectTrigger
              className="w-fit min-w-48 max-w-full"
              data-testid="preference-loss-type"
            >
              <SelectValue />
            </SelectTrigger>
            <SelectContent>
              <SelectItem value={DEFAULT}>
                {t("studio.params.preferenceTrlDefault")}
              </SelectItem>
              {lossTypes.map((loss) => (
                <SelectItem key={loss} value={loss}>
                  {loss}
                </SelectItem>
              ))}
            </SelectContent>
          </Select>
        </ParamsRow>
      )}
      {isKto && (
        <>
          <ParamsRow label={t("studio.params.preferenceDesirableWeight")}>
            <Input
              type="number"
              min="0.01"
              max="100"
              step="0.05"
              placeholder={t("studio.params.preferenceTrlDefault")}
              value={preference.desirableWeight ?? ""}
              onChange={(event) =>
                setPreference({
                  desirableWeight: nullableNumber(event.target.value),
                })
              }
              className="w-48 font-mono"
            />
          </ParamsRow>
          <ParamsRow label={t("studio.params.preferenceUndesirableWeight")}>
            <Input
              type="number"
              min="0.01"
              max="100"
              step="0.05"
              placeholder={t("studio.params.preferenceTrlDefault")}
              value={preference.undesirableWeight ?? ""}
              onChange={(event) =>
                setPreference({
                  undesirableWeight: nullableNumber(event.target.value),
                })
              }
              className="w-48 font-mono"
            />
          </ParamsRow>
        </>
      )}
    </div>
  );
}
