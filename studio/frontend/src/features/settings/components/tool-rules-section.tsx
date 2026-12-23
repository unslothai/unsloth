// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { Button } from "@/components/ui/button";
import { InfoHint } from "@/components/ui/info-hint";
import { Input } from "@/components/ui/input";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { Switch } from "@/components/ui/switch";
import { useChatProjects } from "@/features/chat";
import { useT } from "@/i18n";
import { TrashIcon } from "@/lib/hugeicons-derived";
import { PlusSignIcon, Settings01Icon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { useEffect, useRef, useState } from "react";
import { isSettingsRouteAbsent } from "../api/settings-route-absent";
import {
  type ToolHookAction,
  type ToolHookRule,
  type ToolHookScope,
  loadToolHooks,
  newToolHookRule,
  sameToolHookRules,
  updateToolHooks,
} from "../api/tool-hooks";
import { SettingsSection } from "./settings-section";

const ICON_BUTTON =
  "size-control shrink-0 rounded-full text-muted-foreground hover:text-foreground aria-expanded:bg-muted aria-expanded:text-foreground";
const ACTIONS: ToolHookAction[] = ["ask", "deny", "allow"];
const SCOPES: ToolHookScope[] = ["global", "model", "project"];

function FieldLabel({ label, hint }: { label: string; hint?: string }) {
  return (
    <span className="flex items-center gap-1.5">
      {label}
      {hint ? <InfoHint>{hint}</InfoHint> : null}
    </span>
  );
}

function ScopeValueField({
  rule,
  disabled,
  onChange,
}: {
  rule: ToolHookRule;
  disabled: boolean;
  onChange: (value: string) => void;
}) {
  const t = useT();
  const { projects } = useChatProjects();
  if (rule.scope === "model") {
    return (
      <Input
        value={rule.scope_value}
        disabled={disabled}
        placeholder={t("settings.sandbox.toolRules.modelPlaceholder")}
        aria-label={t("settings.sandbox.toolRules.scopeModel")}
        onChange={(event) => onChange(event.target.value)}
        className="h-control font-mono text-xs md:text-xs"
      />
    );
  }
  return (
    <Select value={rule.scope_value || undefined} disabled={disabled} onValueChange={onChange}>
      <SelectTrigger size="sm" className="w-full" aria-label={t("settings.sandbox.toolRules.scopeProject")}>
        <SelectValue placeholder={t("settings.sandbox.toolRules.projectPlaceholder")} />
      </SelectTrigger>
      <SelectContent>
        {projects.map((project) => (
          <SelectItem key={project.id} value={project.id}>
            {project.name}
          </SelectItem>
        ))}
        {rule.scope_value && !projects.some((p) => p.id === rule.scope_value) ? (
          <SelectItem value={rule.scope_value}>{rule.scope_value}</SelectItem>
        ) : null}
      </SelectContent>
    </Select>
  );
}

function RuleSummary({ rule }: { rule: ToolHookRule }) {
  const t = useT();
  const parts = [
    rule.name.trim(),
    rule.field.trim() && t("settings.sandbox.toolRules.summaryField", { field: rule.field.trim() }),
    rule.scope === "model" && rule.scope_value
      ? t("settings.sandbox.toolRules.summaryModel", { model: rule.scope_value })
      : null,
    rule.scope === "project" ? t("settings.sandbox.toolRules.scopeProject") : null,
  ].filter(Boolean);
  return (
    <span className="px-4 text-xs text-muted-foreground empty:hidden">{parts.join(" · ")}</span>
  );
}

/** Owner rules checked before every tool call; Ask and Block hold under Full access. */
export function ToolRulesSection() {
  const t = useT();
  const [saved, setSaved] = useState<ToolHookRule[] | null>(null);
  const [draft, setDraft] = useState<ToolHookRule[]>([]);
  const [error, setError] = useState<string | null>(null);
  const [absent, setAbsent] = useState(false);
  const [saving, setSaving] = useState(false);
  const [openRow, setOpenRow] = useState<number | null>(null);
  const mounted = useRef(true);

  useEffect(() => {
    mounted.current = true;
    return () => {
      mounted.current = false;
    };
  }, []);

  useEffect(() => {
    let live = true;
    loadToolHooks(t("settings.sandbox.toolRules.loadError"))
      .then((rules) => {
        if (!live) return;
        setSaved(rules);
        setDraft(rules);
        setError(null);
      })
      .catch((loadError) => {
        if (!live) return;
        if (isSettingsRouteAbsent(loadError)) {
          setAbsent(true);
          return;
        }
        setError(loadError instanceof Error ? loadError.message : String(loadError));
      });
    return () => {
      live = false;
    };
  }, [t]);

  if (absent || (saved === null && error === null)) return null;
  // Not loaded means not known: saving then would replace the stored rules with the empty draft.
  const locked = saved === null || saving;
  const dirty = saved !== null && !sameToolHookRules(saved, draft);

  const update = (index: number, patch: Partial<ToolHookRule>) => {
    setDraft((rows) => rows.map((row, i) => (i === index ? { ...row, ...patch } : row)));
    if (error) setError(null);
  };

  const save = () => {
    if (locked || !dirty) return;
    setSaving(true);
    updateToolHooks(draft, t("settings.sandbox.toolRules.saveError"))
      .then((rules) => {
        if (!mounted.current) return;
        setSaved(rules);
        setDraft(rules);
        setOpenRow(null);
        setError(null);
      })
      .catch((saveError) => {
        if (!mounted.current) return;
        setError(saveError instanceof Error ? saveError.message : String(saveError));
      })
      .finally(() => {
        if (mounted.current) setSaving(false);
      });
  };

  return (
    <SettingsSection
      title={t("settings.sandbox.toolRules.title")}
      description={t("settings.sandbox.toolRules.description")}
    >
      <div className="flex flex-col gap-3 pt-3 pb-6" data-testid="tool-rules">
        {draft.map((rule, index) => (
          <div key={rule.id ?? `new-${index}`} className="flex flex-col gap-1.5">
            <div className="flex items-center gap-2">
              <Select
                value={rule.action}
                disabled={locked}
                onValueChange={(action) => update(index, { action: action as ToolHookAction })}
              >
                <SelectTrigger
                  size="sm"
                  className="w-24 shrink-0"
                  aria-label={t("settings.sandbox.toolRules.actionLabel")}
                >
                  <SelectValue />
                </SelectTrigger>
                <SelectContent>
                  {ACTIONS.map((action) => (
                    <SelectItem key={action} value={action}>
                      {t(`settings.sandbox.toolRules.actions.${action}`)}
                    </SelectItem>
                  ))}
                </SelectContent>
              </Select>
              <Input
                value={rule.tool}
                disabled={locked}
                placeholder={t("settings.sandbox.toolRules.toolPlaceholder")}
                aria-label={t("settings.sandbox.toolRules.toolLabel")}
                autoCapitalize="none"
                spellCheck={false}
                onChange={(event) => update(index, { tool: event.target.value })}
                className="h-control w-28 shrink-0 font-mono text-xs sm:w-36 md:text-xs"
              />
              <Input
                value={rule.pattern}
                disabled={locked}
                placeholder={t("settings.sandbox.toolRules.patternPlaceholder")}
                aria-label={t("settings.sandbox.toolRules.patternLabel")}
                autoCapitalize="none"
                spellCheck={false}
                onChange={(event) => update(index, { pattern: event.target.value })}
                className="h-control min-w-0 flex-1 font-mono text-xs md:text-xs"
              />
              <Switch
                checked={rule.enabled}
                disabled={locked}
                aria-label={t("settings.sandbox.toolRules.enabledLabel")}
                onCheckedChange={(enabled) => update(index, { enabled })}
              />
              <Button
                variant="ghost"
                size="icon"
                className={ICON_BUTTON}
                aria-label={t("settings.sandbox.toolRules.moreLabel")}
                title={t("settings.sandbox.toolRules.moreLabel")}
                aria-expanded={openRow === index}
                disabled={saved === null}
                onClick={() => setOpenRow(openRow === index ? null : index)}
              >
                <HugeiconsIcon icon={Settings01Icon} className="size-4" />
              </Button>
              <Button
                variant="ghost"
                size="icon"
                className={ICON_BUTTON}
                aria-label={t("settings.sandbox.toolRules.removeLabel")}
                disabled={locked}
                onClick={() => {
                  setOpenRow(null);
                  setDraft((rows) => rows.filter((_, i) => i !== index));
                }}
              >
                <HugeiconsIcon icon={TrashIcon} className="size-4" />
              </Button>
            </div>
            {openRow === index ? (
              <div className="grid grid-cols-1 gap-3 rounded-2xl bg-muted/40 p-4 text-xs font-medium text-muted-foreground sm:grid-cols-2">
                <label className="flex min-w-0 flex-col gap-1.5">
                  <FieldLabel label={t("settings.sandbox.toolRules.nameLabel")} />
                  <Input
                    value={rule.name}
                    disabled={locked}
                    placeholder={t("settings.sandbox.toolRules.namePlaceholder")}
                    onChange={(event) => update(index, { name: event.target.value })}
                    className="h-control"
                  />
                </label>
                <label className="flex min-w-0 flex-col gap-1.5">
                  <FieldLabel
                    label={t("settings.sandbox.toolRules.fieldLabel")}
                    hint={t("settings.sandbox.toolRules.fieldHint")}
                  />
                  <Input
                    value={rule.field}
                    disabled={locked}
                    placeholder={t("settings.sandbox.toolRules.fieldPlaceholder")}
                    autoCapitalize="none"
                    spellCheck={false}
                    onChange={(event) => update(index, { field: event.target.value })}
                    className="h-control font-mono text-xs md:text-xs"
                  />
                </label>
                <div className="flex min-w-0 flex-col gap-1.5">
                  <FieldLabel label={t("settings.sandbox.toolRules.scopeLabel")} />
                  <Select
                    value={rule.scope}
                    disabled={locked}
                    onValueChange={(scope) =>
                      update(index, { scope: scope as ToolHookScope, scope_value: "" })
                    }
                  >
                    <SelectTrigger size="sm" className="w-full" aria-label={t("settings.sandbox.toolRules.scopeLabel")}>
                      <SelectValue />
                    </SelectTrigger>
                    <SelectContent>
                      {SCOPES.map((scope) => (
                        <SelectItem key={scope} value={scope}>
                          {t(`settings.sandbox.toolRules.scopes.${scope}`)}
                        </SelectItem>
                      ))}
                    </SelectContent>
                  </Select>
                </div>
                {rule.scope === "global" ? null : (
                  <div className="flex min-w-0 flex-col gap-1.5">
                    <FieldLabel
                      label={
                        rule.scope === "model"
                          ? t("settings.sandbox.toolRules.scopeModel")
                          : t("settings.sandbox.toolRules.scopeProject")
                      }
                    />
                    <ScopeValueField
                      rule={rule}
                      disabled={locked}
                      onChange={(scope_value) => update(index, { scope_value })}
                    />
                  </div>
                )}
              </div>
            ) : (
              <RuleSummary rule={rule} />
            )}
          </div>
        ))}
        <div className="flex items-center justify-between gap-2">
          <Button
            variant="outline"
            size="sm"
            disabled={locked}
            onClick={() => {
              setDraft((rows) => [...rows, newToolHookRule()]);
              setOpenRow(draft.length);
            }}
            data-testid="tool-rules-add"
          >
            <HugeiconsIcon icon={PlusSignIcon} className="mr-1.5 size-3.5" />
            {t("settings.sandbox.toolRules.add")}
          </Button>
          <Button
            variant="outline"
            size="sm"
            disabled={locked || !dirty}
            onClick={save}
            data-testid="tool-rules-save"
          >
            {saving ? t("common.saving") : t("common.save")}
          </Button>
        </div>
        {error ? (
          <p role="alert" className="break-words text-xs text-destructive" data-testid="tool-rules-error">
            {error}
          </p>
        ) : null}
      </div>
    </SettingsSection>
  );
}
