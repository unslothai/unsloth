// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { Button } from "@/components/ui/button";
import { useDialogPortalContainer } from "@/components/ui/dialog";
import { useDropdownGlow } from "@/components/ui/dropdown-glow";
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuLabel,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu";
import { InfoHint } from "@/components/ui/info-hint";
import { Input } from "@/components/ui/input";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { kvCacheDtypeOptions } from "@/features/model-picker/model-config/per-model-config";
import { useSavedRunSettings } from "@/features/model-picker/model-config/saved-run-settings";
import { useLlamaCppBackend } from "@/hooks/use-llama-backend";
import { useT } from "@/i18n";
import { ChevronDownStandardIcon } from "@/lib/chevron-icons";
import { TrashIcon } from "@/lib/hugeicons-derived";
import { cn } from "@/lib/utils";
import {
  SPECULATIVE_TYPE_LABELS,
  SPECULATIVE_TYPES,
} from "@/lib/speculative-modes";
import {
  PlusSignIcon,
  Settings01Icon,
} from "@hugeicons/core-free-icons";
import { Autocomplete } from "@base-ui/react/autocomplete";
import { HugeiconsIcon } from "@hugeicons/react";
import { useEffect, useState } from "react";
import {
  type AliasLoadSettings,
  type ModelAlias,
  loadModelAliases,
  saveModelAliases,
} from "../api/model-aliases";
import {
  aliasLoadSettingsFromRunSettings,
  aliasRunSettingsModelId,
} from "../api/alias-run-settings";
import { aliasModelSuggestions } from "../api/openai-model-catalog";
import { type OpenAIModel, listOpenAIModels } from "../api/openai-models";
import { SettingsSection } from "./settings-section";

const SAVED_SETTING = "saved";
// One control height across the row, so the icons line up with the pill fields.
const ICON_BUTTON =
  "size-control shrink-0 rounded-full text-muted-foreground hover:text-foreground aria-expanded:bg-muted aria-expanded:text-foreground";

type Suggestion = { id: string; loaded: boolean };

/** Free text with your models offered under it as you type; anything typed is kept as is. */
function ModelField({
  value,
  suggestions,
  disabled,
  onOpen,
  onChange,
}: {
  value: string;
  suggestions: Suggestion[] | null;
  disabled: boolean;
  onOpen: () => void;
  onChange: (value: string) => void;
}) {
  const t = useT();
  const container = useDialogPortalContainer();
  const glow = useDropdownGlow();
  // A typed id that matches nothing closes the popup; only an empty library says so.
  const status =
    suggestions === null
      ? t("settings.general.modelAliases.loadingModels")
      : suggestions.length === 0
        ? t("settings.general.modelAliases.noModels")
        : null;
  return (
    <Autocomplete.Root
      items={suggestions ?? []}
      value={value}
      onValueChange={onChange}
      onOpenChange={(open) => open && onOpen()}
      itemToStringValue={(item: Suggestion) => item.id}
      openOnInputClick={true}
      disabled={disabled}
    >
      <Autocomplete.Input
        render={
          <Input
            placeholder={t("settings.general.modelAliases.modelPlaceholder")}
            aria-label={t("settings.general.modelAliases.modelAriaLabel")}
            className="h-control min-w-0 flex-1"
          />
        }
      />
      <Autocomplete.Portal container={container ?? undefined}>
        {/* The shared combobox slots, so this takes the app's menu radius, glow and glass. */}
        <Autocomplete.Positioner
          side="bottom"
          align="start"
          sideOffset={6}
          collisionPadding={8}
          className="isolate z-[120] modal-pe-live pointer-events-auto"
        >
          <Autocomplete.Popup
            data-slot="combobox-content"
            data-dropdown-glow={glow}
            className={cn(
              status === null && "data-empty:hidden",
              "pointer-events-auto flex max-h-[min(20rem,var(--available-height))] w-(--anchor-width) max-w-(--available-width) flex-col overflow-hidden bg-popover text-popover-foreground duration-100 data-closed:animate-out data-closed:fade-out-0 data-closed:zoom-out-95 data-open:animate-in data-open:fade-in-0 data-open:zoom-in-95",
            )}
          >
            <Autocomplete.Empty className="px-3.5 py-2.5 text-xs text-muted-foreground empty:hidden">
              {status}
            </Autocomplete.Empty>
            <Autocomplete.List
              data-slot="combobox-list"
              className="no-scrollbar min-h-0 overflow-y-auto overscroll-contain p-1 data-empty:p-0"
            >
              {(item: Suggestion) => (
                <Autocomplete.Item
                  key={item.id}
                  value={item}
                  data-slot="combobox-item"
                  className="relative flex min-h-menu-row w-full cursor-pointer items-center gap-2.5 rounded-full px-3 py-2 text-sm outline-hidden select-none hover:bg-accent hover:text-accent-foreground data-highlighted:bg-accent data-highlighted:text-accent-foreground"
                >
                  <span className="min-w-0 flex-1 truncate">{item.id}</span>
                  {item.loaded ? (
                    <span className="shrink-0 text-xs text-muted-foreground">
                      {t("settings.general.modelAliases.loadedModels")}
                    </span>
                  ) : null}
                </Autocomplete.Item>
              )}
            </Autocomplete.List>
          </Autocomplete.Popup>
        </Autocomplete.Positioner>
      </Autocomplete.Portal>
    </Autocomplete.Root>
  );
}

function sameAliases(a: ModelAlias[], b: ModelAlias[]): boolean {
  return (
    a.length === b.length &&
    a.every(
      (alias, i) =>
        alias.name === b[i].name &&
        alias.model === b[i].model &&
        alias.load_settings.max_seq_length ===
          b[i].load_settings.max_seq_length &&
        alias.load_settings.kv_cache_dtype ===
          b[i].load_settings.kv_cache_dtype &&
        alias.load_settings.speculative_type ===
          b[i].load_settings.speculative_type,
    )
  );
}

function loadSettingsSummary(settings: AliasLoadSettings): string {
  const speculative = settings.speculative_type;
  return [
    settings.max_seq_length,
    settings.kv_cache_dtype,
    speculative &&
      ((SPECULATIVE_TYPE_LABELS as Record<string, string>)[speculative] ??
        speculative),
  ]
    .filter(Boolean)
    .join(" · ");
}

/** A one-time copy: the alias keeps these values if the saved setting changes later. Saved
 * settings live in this browser, so the server could not follow a live link to one anyway. */
function FillFromSavedSettings({
  model,
  disabled,
  onFill,
}: {
  model: string;
  disabled: boolean;
  onFill: (settings: AliasLoadSettings) => void;
}) {
  const t = useT();
  const sets = useSavedRunSettings(aliasRunSettingsModelId(model));
  if (!model.trim() || sets.length === 0) {
    return null;
  }
  return (
    <DropdownMenu>
      <DropdownMenuTrigger asChild={true}>
        <Button
          variant="outline"
          size="sm"
          disabled={disabled}
          className="shrink-0 gap-1.5"
        >
          {t("settings.general.modelAliases.fillFromSaved")}
          <HugeiconsIcon icon={ChevronDownStandardIcon} className="size-3.5" />
        </Button>
      </DropdownMenuTrigger>
      <DropdownMenuContent align="end" className="w-auto min-w-48">
        <DropdownMenuLabel className="text-xs font-normal text-muted-foreground">
          {t("settings.general.modelAliases.fillFromSavedLabel")}
        </DropdownMenuLabel>
        {sets.map((set) => (
          <DropdownMenuItem
            key={set.name}
            onSelect={() => onFill(aliasLoadSettingsFromRunSettings(set.config))}
          >
            <span className="truncate">{set.name}</span>
          </DropdownMenuItem>
        ))}
      </DropdownMenuContent>
    </DropdownMenu>
  );
}

function FieldLabel({ label, hint }: { label: string; hint: string }) {
  return (
    <span className="flex items-center gap-1.5">
      {label}
      <InfoHint>{hint}</InfoHint>
    </span>
  );
}

function LoadSettingSelect({
  label,
  hint,
  value,
  options,
  disabled,
  onChange,
}: {
  label: string;
  hint: string;
  value: string | undefined;
  options: string[][];
  disabled: boolean;
  onChange: (value: string | undefined) => void;
}) {
  const t = useT();
  return (
    <div className="flex min-w-0 flex-col gap-1.5">
      <FieldLabel label={label} hint={hint} />
      <Select
        value={value ?? SAVED_SETTING}
        disabled={disabled}
        onValueChange={(next) =>
          onChange(next === SAVED_SETTING ? undefined : next)
        }
      >
        <SelectTrigger aria-label={label} size="sm" className="w-full">
          <SelectValue />
        </SelectTrigger>
        <SelectContent>
          <SelectItem value={SAVED_SETTING}>
            {t("settings.general.modelAliases.savedSetting")}
          </SelectItem>
          {options.map(([option, optionLabel]) => (
            <SelectItem key={option} value={option}>
              {optionLabel}
            </SelectItem>
          ))}
        </SelectContent>
      </Select>
    </div>
  );
}

export function ModelAliasesSection() {
  const t = useT();
  const llamaBackend = useLlamaCppBackend();
  const [saved, setSaved] = useState<ModelAlias[] | null>(null);
  const [draft, setDraft] = useState<ModelAlias[]>([]);
  // Null until the first listing answers: the first scan can take seconds.
  const [models, setModels] = useState<OpenAIModel[] | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [isSaving, setIsSaving] = useState(false);
  const [openRow, setOpenRow] = useState<number | null>(null);

  useEffect(() => {
    let cancelled = false;
    void loadModelAliases()
      .then((loaded) => {
        if (cancelled) {
          return;
        }
        setSaved(loaded);
        setDraft(loaded);
      })
      .catch((loadError) => {
        if (cancelled) {
          return;
        }
        setError(
          loadError instanceof Error
            ? loadError.message
            : t("settings.general.modelAliases.loadError"),
        );
      });
    void listOpenAIModels()
      .then((listed) => {
        if (!cancelled) {
          setModels(listed);
        }
      })
      .catch(() => {});
    return () => {
      cancelled = true;
    };
  }, [t]);

  // Suggestions only: a failed listing leaves the model field free text. Re-read on every
  // open, since a model loaded or downloaded after this page opened belongs there too.
  const refreshModels = () => {
    void listOpenAIModels()
      .then(setModels)
      .catch(() => {});
  };

  const aliasNames = new Set(draft.map((a) => a.name.trim().toLowerCase()));
  const suggestions =
    models === null ? null : aliasModelSuggestions(models, aliasNames);
  const dirty = saved !== null && !sameAliases(saved, draft);

  const update = (index: number, patch: Partial<ModelAlias>) => {
    setDraft((rows) =>
      rows.map((row, i) => (i === index ? { ...row, ...patch } : row)),
    );
  };

  const updateLoadSettings = (index: number, patch: AliasLoadSettings) => {
    setDraft((rows) =>
      rows.map((row, i) =>
        i === index
          ? { ...row, load_settings: { ...row.load_settings, ...patch } }
          : row,
      ),
    );
  };

  const handleSave = async () => {
    setIsSaving(true);
    setError(null);
    try {
      const stored = await saveModelAliases(
        draft.filter((row) => row.name.trim() || row.model.trim()),
      );
      setSaved(stored);
      setDraft(stored);
    } catch (saveError) {
      setError(
        saveError instanceof Error
          ? saveError.message
          : t("settings.general.modelAliases.saveError"),
      );
    } finally {
      setIsSaving(false);
    }
  };

  return (
    <SettingsSection
      title={t("settings.general.modelAliases.sectionTitle")}
      description={t("settings.general.modelAliases.description")}
    >
      <div className="flex flex-col gap-3 pt-3 pb-6">
        {draft.map((row, index) => (
          // biome-ignore lint/suspicious/noArrayIndexKey: rows have no id until saved
          <div key={index} className="flex flex-col gap-1.5">
            <div className="flex items-center gap-2">
              <Input
                value={row.name}
                placeholder={t("settings.general.modelAliases.namePlaceholder")}
                aria-label={t("settings.general.modelAliases.nameAriaLabel")}
                disabled={saved === null || isSaving}
                onChange={(event) => update(index, { name: event.target.value })}
                className="h-control w-32 shrink-0 sm:w-44"
              />
              <ModelField
                value={row.model}
                suggestions={suggestions}
                disabled={saved === null || isSaving}
                onOpen={refreshModels}
                onChange={(model) => update(index, { model })}
              />
              <Button
                variant="ghost"
                size="icon"
                className={ICON_BUTTON}
                aria-label={t("settings.general.modelAliases.loadSettings")}
                title={t("settings.general.modelAliases.loadSettings")}
                aria-expanded={openRow === index}
                disabled={saved === null}
                onClick={() => setOpenRow(openRow === index ? null : index)}
              >
                <HugeiconsIcon
                  icon={Settings01Icon}
                  className="size-4"
                />
              </Button>
              <Button
                variant="ghost"
                size="icon"
                className={ICON_BUTTON}
                aria-label={t("settings.general.modelAliases.removeAriaLabel")}
                disabled={saved === null || isSaving}
                onClick={() => {
                  setOpenRow(null);
                  setDraft((rows) => rows.filter((_, i) => i !== index));
                }}
              >
                <HugeiconsIcon icon={TrashIcon} className="size-4" />
              </Button>
            </div>
            {openRow === index ? null : (
              <span className="px-4 text-xs text-muted-foreground tabular-nums empty:hidden">
                {loadSettingsSummary(row.load_settings)}
              </span>
            )}
            {openRow === index ? (
              <div className="grid grid-cols-1 gap-3 rounded-2xl bg-muted/40 p-4 text-xs font-medium text-muted-foreground sm:grid-cols-3">
                <label className="flex min-w-0 flex-col gap-1.5">
                  <FieldLabel
                    label={t("settings.general.modelAliases.contextLength")}
                    hint={t("settings.general.modelAliases.contextLengthHint")}
                  />
                  <Input
                    type="number"
                    min={1}
                    value={row.load_settings.max_seq_length ?? ""}
                    placeholder={t("settings.general.modelAliases.savedSetting")}
                    disabled={saved === null || isSaving}
                    onChange={(event) =>
                      updateLoadSettings(index, {
                        max_seq_length: event.target.value
                          ? Number(event.target.value)
                          : undefined,
                      })
                    }
                    className="h-control"
                  />
                </label>
                <LoadSettingSelect
                  label={t("settings.general.modelAliases.kvCacheType")}
                  hint={t("settings.general.modelAliases.kvCacheTypeHint")}
                  value={row.load_settings.kv_cache_dtype}
                  options={[
                    "f16",
                    ...kvCacheDtypeOptions(
                      llamaBackend,
                      row.load_settings.kv_cache_dtype,
                    ),
                  ].map((dtype) => [dtype, dtype])}
                  disabled={saved === null || isSaving}
                  onChange={(kv_cache_dtype) =>
                    updateLoadSettings(index, { kv_cache_dtype })
                  }
                />
                <LoadSettingSelect
                  label={t("settings.general.modelAliases.speculativeDecoding")}
                  hint={t("settings.general.modelAliases.speculativeDecodingHint")}
                  value={row.load_settings.speculative_type}
                  options={SPECULATIVE_TYPES.map((type) => [
                    type,
                    SPECULATIVE_TYPE_LABELS[type],
                  ])}
                  disabled={saved === null || isSaving}
                  onChange={(speculative_type) =>
                    updateLoadSettings(index, { speculative_type })
                  }
                />
                <div className="flex justify-end empty:hidden sm:col-span-3">
                  <FillFromSavedSettings
                    model={row.model}
                    disabled={saved === null || isSaving}
                    onFill={(settings) => updateLoadSettings(index, settings)}
                  />
                </div>
              </div>
            ) : null}
          </div>
        ))}
        <div className="flex items-center justify-between gap-2">
          <Button
            variant="outline"
            size="sm"
            disabled={saved === null || isSaving}
            onClick={() =>
              setDraft((rows) => [
                ...rows,
                // The loaded model is the usual target.
                {
                  name: "",
                  model: suggestions?.find((s) => s.loaded)?.id ?? "",
                  load_settings: {},
                },
              ])
            }
          >
            <HugeiconsIcon icon={PlusSignIcon} className="mr-1.5 size-3.5" />
            {t("settings.general.modelAliases.add")}
          </Button>
          <Button
            variant="outline"
            size="sm"
            disabled={!dirty || isSaving}
            onClick={() => void handleSave()}
          >
            {isSaving ? t("common.saving") : t("common.save")}
          </Button>
        </div>
        {error ? (
          <span className="text-xs text-destructive">{error}</span>
        ) : null}
      </div>
    </SettingsSection>
  );
}
