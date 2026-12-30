// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// The setup column of Config sweeps: what to vary, which rows to run, and the Run button.

import { SegmentedTabsList } from "@/components/segmented-tabs";
import { Button } from "@/components/ui/button";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { Tabs } from "@/components/ui/tabs";
import { Textarea } from "@/components/ui/textarea";
import {
  type InferenceStatusResponse,
  useChatRuntimeStore,
} from "@/features/chat";
import { ChevronDownStandardIcon } from "@/lib/chevron-icons";
import { Tick02Icon } from "@/lib/tick-icon";
import { cn } from "@/lib/utils";
import {
  Cancel01Icon,
  MinusSignIcon,
  PlusSignIcon,
} from "@hugeicons/core-free-icons";
import { HugeiconsIcon, type IconSvgElement } from "@hugeicons/react";
import {
  type ReactElement,
  type ReactNode,
  useMemo,
  useState,
} from "react";
import {
  CUSTOM_PROMPT_ID,
  FAMILY_LABEL,
  type Family,
  type ModelShape,
  PROMPT_SETS,
  SWEEP_BLURB,
  SWEEP_KINDS,
  SWEEP_TITLE,
  type SweepKind,
  type Variant,
  familyOf,
} from "../lib/bench-math";
import { type BenchKind, useBenchmarksStore } from "../stores/benchmarks-store";
import { BenchModelPicker } from "./bench-model-picker";
import {
  CountInput,
  Field,
  MoreSettings,
  SettingLine,
  SetupCard,
  SwitchLine,
} from "./bench-parts";
import { useFamilyColors } from "./family-colors";

export function StatPill({
  icon,
  value,
  label,
  title,
}: {
  icon?: IconSvgElement;
  value: ReactNode;
  label?: string;
  title?: string;
}): ReactElement {
  return (
    <span
      title={title}
      className="inline-flex h-9 shrink-0 items-center gap-1.5 whitespace-nowrap rounded-full bg-wash-5 px-3.5 text-ui-12 leading-none text-muted-foreground"
    >
      {icon && (
        <HugeiconsIcon icon={icon} strokeWidth={1.75} className="size-3.5" />
      )}
      <span className="text-ui-14 font-medium tabular-nums text-foreground">
        {value}
      </span>
      {label && <span>{label}</span>}
    </span>
  );
}

/** A checkbox in the family's chart colour, so the list doubles as the chart's legend. */
function ColorCheck({
  color,
  state,
}: {
  color: string;
  state: "on" | "some" | "off";
}): ReactElement {
  return (
    <span
      className="grid size-4 shrink-0 place-items-center rounded-[5px] border-[1.5px] text-white transition-colors"
      style={{
        background: state === "off" ? "transparent" : color,
        borderColor:
          state === "off"
            ? `color-mix(in oklab, ${color} 55%, transparent)`
            : color,
      }}
      aria-hidden={true}
    >
      {state !== "off" && (
        <HugeiconsIcon
          icon={state === "on" ? Tick02Icon : MinusSignIcon}
          strokeWidth={3}
          className="size-2.5"
        />
      )}
    </span>
  );
}

const ROW =
  "group flex min-h-8 items-center rounded-lg pr-2 transition-colors hover:bg-wash-5";
const ROW_TOGGLE =
  "flex min-w-0 flex-1 items-center gap-2.5 self-stretch rounded-lg pl-2 text-left text-ui-12p5 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring";

function shortLabel(label: string, family: Family): string {
  const prefix = `${FAMILY_LABEL[family]} \u00b7 `;
  return label.startsWith(prefix) ? label.slice(prefix.length) : label;
}

function VariantRow({
  label,
  title,
  color,
  active,
  isBase,
  onToggle,
  onBaseline,
}: {
  label: string;
  title: string;
  color: string;
  active: boolean;
  isBase: boolean;
  onToggle: () => void;
  onBaseline: () => void;
}): ReactElement {
  return (
    <li className={ROW}>
      <button
        type="button"
        role="checkbox"
        aria-checked={active}
        onClick={onToggle}
        title={title}
        className={cn(
          ROW_TOGGLE,
          active ? "text-foreground" : "text-muted-foreground",
        )}
      >
        <ColorCheck color={color} state={active ? "on" : "off"} />
        <span className="min-w-0 truncate pointer-coarse:whitespace-normal">
          {label}
        </span>
      </button>
      <button
        type="button"
        disabled={!active}
        aria-pressed={isBase}
        onClick={onBaseline}
        title={
          isBase
            ? "The other rows are measured against this one"
            : "Measure the other rows against this one"
        }
        className={cn(
          "shrink-0 rounded-full px-2 py-0.5 text-ui-11 transition-[color,background-color]",
          isBase
            ? "bg-wash-6 text-muted-foreground hover:text-foreground"
            : // Takes no room until it shows, so a long name isn't cut short for it.
              "text-muted-foreground hover:text-foreground pointer-fine:not-group-hover:not-focus-visible:sr-only",
          !active && "hidden",
        )}
      >
        {isBase ? "Baseline" : "Set baseline"}
      </button>
    </li>
  );
}

const KIND_OPTIONS = [
  { value: "sweep", label: "Manual" },
  { value: "tune", label: "Auto-tune" },
] as const;

const COUNTS = [
  ["Measured runs", "repetitions", 1, 50, 1, "Generations per row that count towards its speed."],
  ["Warm-up runs", "warmup", 0, 10, 1, "Run first in each row and left out of the numbers."],
  ["Max tokens", "maxTokens", 16, 8192, 16, "Where each reply is cut off."],
] as const;

const PROMPT_SEP = "\n---\n";

/** Your own prompts, one field each. Stored as the --- separated text the runner reads. */
function PromptListEditor({
  value,
  onChange,
}: {
  value: string;
  onChange: (v: string) => void;
}): ReactElement {
  // [ \t] not \s: a newline typed at the end of a prompt must stay part of it.
  const list = value.split(/\r?\n[ \t]*---[ \t]*\r?\n/);
  const items = list.length ? list : [""];
  const write = (next: string[]) => onChange(next.join(PROMPT_SEP));
  return (
    <div className="flex flex-col gap-2">
      {items.map((text, i) => (
        // biome-ignore lint/suspicious/noArrayIndexKey: prompts have no identity beyond their slot
        <div key={i} className="group relative">
          <Textarea
            value={text}
            rows={2}
            placeholder={
              i === 0 ? "Explain how a hash map works." : "Another prompt"
            }
            onChange={(e) =>
              write(items.map((t, j) => (j === i ? e.target.value : t)))
            }
            className="min-h-0 resize-y pr-8 text-ui-12p5"
          />
          {items.length > 1 && (
            <button
              type="button"
              onClick={() => write(items.filter((_, j) => j !== i))}
              aria-label={`Remove prompt ${i + 1}`}
              className="absolute right-1.5 top-1.5 grid size-6 place-items-center rounded-full text-muted-foreground opacity-0 transition-opacity hover:bg-muted hover:text-foreground group-hover:opacity-100 focus-visible:opacity-100"
            >
              <HugeiconsIcon
                icon={Cancel01Icon}
                strokeWidth={1.75}
                className="size-3.5"
              />
            </button>
          )}
        </div>
      ))}
      <button
        type="button"
        onClick={() => write([...items, ""])}
        disabled={items.length >= 12}
        className="inline-flex h-8 items-center justify-center gap-1.5 rounded-full border border-dashed border-border text-ui-12 text-muted-foreground transition-colors hover:border-[color-mix(in_oklab,var(--foreground)_calc(30%*var(--contrast-edge-gain,1)),transparent)] hover:text-foreground disabled:opacity-50"
      >
        <HugeiconsIcon
          icon={PlusSignIcon}
          strokeWidth={1.75}
          className="size-3.5"
        />
        Add prompt
      </button>
      <p className="text-ui-11p5 text-muted-foreground">
        {items.filter((t) => t.trim()).length} prompt
        {items.filter((t) => t.trim()).length === 1 ? "" : "s"}, rotated across
        runs.
      </p>
    </div>
  );
}

/** Picking a model other than the loaded one makes the run load it first, with chat's Run Settings. */
export function SweepsModelPicker({
  status,
  locked,
  measuring,
}: {
  status: InferenceStatusResponse | null;
  locked: boolean;
  /** A llama-bench run's model: chat's own is unloaded meanwhile, so status has none to name. */
  measuring: { model: string; ggufVariant: string | null } | null;
}): ReactElement {
  const config = useBenchmarksStore((s) => s.config);
  const setConfig = useBenchmarksStore((s) => s.setConfig);
  const models = useChatRuntimeStore((s) => s.models);
  // Benchmarks load through llama-server, so only GGUFs are offered.
  const pickable = useMemo(
    () =>
      models
        .filter((m) => m.isGguf)
        .map((m) => ({
          id: m.id,
          name: m.name,
          description: m.description,
          isGguf: m.isGguf,
        })),
    [models],
  );
  return (
    <BenchModelPicker
      models={pickable}
      value={
        measuring?.model ?? config.tuneModel ?? status?.active_model ?? undefined
      }
      ggufVariant={
        measuring
          ? measuring.ggufVariant
          : config.tuneModel
            ? (config.tuneVariant ?? null)
            : (status?.gguf_variant ?? null)
      }
      loaded={
        measuring !== null ||
        (!config.tuneModel && Boolean(status?.active_model))
      }
      locked={locked || measuring !== null}
      variant="muted"
      className="max-w-full"
      placeholder="Pick a GGUF to benchmark"
      onPick={(value, meta) => {
        const same =
          value === status?.active_model &&
          (meta.ggufVariant ?? null) === (status?.gguf_variant ?? null);
        setConfig(
          same
            ? { tuneModel: null, tuneVariant: null }
            : { tuneModel: value, tuneVariant: meta.ggufVariant ?? null },
        );
      }}
    />
  );
}

export function SetupPanel({
  maxContext,
  shape,
  summary,
  footer,
}: {
  maxContext: number | null;
  shape: ModelShape | null;
  summary: ReactNode;
  footer: ReactNode;
}): ReactElement {
  const config = useBenchmarksStore((s) => s.config);
  const disabled = useBenchmarksStore((s) => s.disabled);
  const setConfig = useBenchmarksStore((s) => s.setConfig);
  const chooseKind = useBenchmarksStore((s) => s.chooseKind);
  const choosePreset = useBenchmarksStore((s) => s.choosePreset);
  const toggleVariant = useBenchmarksStore((s) => s.toggleVariant);
  const colors = useFamilyColors();
  const kind: BenchKind = config.sweep === "tune" ? "tune" : "sweep";
  const on = config.variants.filter((v) => !disabled.includes(v.label)).length;
  const allOn = on === config.variants.length;
  const groups = useMemo(() => {
    const out: { family: Family; rows: Variant[] }[] = [];
    for (const v of config.variants) {
      const family = familyOf(v.load);
      const group = out.find((g) => g.family === family);
      if (group) group.rows.push(v);
      else out.push({ family, rows: [v] });
    }
    return out;
  }, [config.variants]);
  const [opened, setOpened] = useState<Family[]>([]);
  const prompts = [
    ...PROMPT_SETS.map((p) => ({ id: p.id, name: p.name, hint: p.hint })),
    {
      id: CUSTOM_PROMPT_ID,
      name: "Your own",
      hint: "Put a --- line between prompts so runs can rotate.",
    },
  ];

  return (
    <SetupCard summary={summary} footer={footer}>
      <Tabs
        value={kind}
        onValueChange={(v) => chooseKind(v as BenchKind)}
        className="contents"
      >
        <SegmentedTabsList
          value={kind}
          options={KIND_OPTIONS}
          ariaLabel="Benchmark type"
          className="w-full"
        />
      </Tabs>

      {kind === "sweep" ? (
        <Field
          label="Sweep"
          hint={`Which load setting changes from row to row. Everything else comes from chat's settings. ${SWEEP_BLURB[config.sweep]}`}
        >
          <Select
            value={config.sweep}
            onValueChange={(v) => choosePreset(v as SweepKind, maxContext, shape)}
          >
            <SelectTrigger className="w-full">
              <SelectValue />
            </SelectTrigger>
            <SelectContent>
              {SWEEP_KINDS.map((k) => (
                <SelectItem key={k} value={k}>
                  {SWEEP_TITLE[k]}
                </SelectItem>
              ))}
            </SelectContent>
          </Select>
        </Field>
      ) : (
        <p className="text-ui-12 leading-relaxed text-muted-foreground">
          {SWEEP_BLURB.tune} A simpler setting that ties the fastest wins.
        </p>
      )}

      <Field
        label="Compare"
        hint="Each row is one model load. The others are measured against the baseline."
        aside={
          <span className="flex items-center gap-2 text-ui-11p5 tabular-nums text-muted-foreground">
            {on} of {config.variants.length}
            <button
              type="button"
              className="font-medium text-foreground/80 transition-colors hover:text-foreground"
              onClick={() => {
                for (const v of config.variants)
                  if (allOn || disabled.includes(v.label))
                    toggleVariant(v.label);
              }}
            >
              {allOn ? "Clear" : "Select all"}
            </button>
          </span>
        }
      >
        <ul className="-mx-2 flex flex-col">
          {groups.map((g) => {
            const rows = g.rows.map((v) => (
              <VariantRow
                key={v.label}
                label={
                  g.rows.length === 1 || groups.length === 1
                    ? v.label
                    : shortLabel(v.label, g.family)
                }
                title={v.label}
                color={colors[g.family]}
                active={!disabled.includes(v.label)}
                isBase={config.baseline === v.label}
                onToggle={() => toggleVariant(v.label)}
                onBaseline={() =>
                  setConfig({
                    baseline: config.baseline === v.label ? null : v.label,
                  })
                }
              />
            ));
            // One family (an offload or KV sweep) is just a list; a lone row keeps its full name.
            if (g.rows.length === 1 || groups.length === 1) return rows;
            const activeHere = g.rows.filter(
              (v) => !disabled.includes(v.label),
            ).length;
            const allHere = activeHere === g.rows.length;
            const expanded = opened.includes(g.family);
            return (
              <li key={g.family} className="flex flex-col">
                <div className={ROW}>
                  <button
                    type="button"
                    role="checkbox"
                    aria-checked={
                      allHere ? true : activeHere > 0 ? "mixed" : false
                    }
                    onClick={() => {
                      for (const v of g.rows)
                        if (allHere || disabled.includes(v.label))
                          toggleVariant(v.label);
                    }}
                    className={cn(
                      ROW_TOGGLE,
                      activeHere > 0
                        ? "text-foreground"
                        : "text-muted-foreground",
                    )}
                  >
                    <ColorCheck
                      color={colors[g.family]}
                      state={allHere ? "on" : activeHere > 0 ? "some" : "off"}
                    />
                    <span className="min-w-0 truncate">
                      {FAMILY_LABEL[g.family]}
                    </span>
                  </button>
                  <button
                    type="button"
                    onClick={() =>
                      setOpened((o) =>
                        o.includes(g.family)
                          ? o.filter((f) => f !== g.family)
                          : [...o, g.family],
                      )
                    }
                    aria-expanded={expanded}
                    aria-label={`${expanded ? "Collapse" : "Expand"} ${FAMILY_LABEL[g.family]}`}
                    className="flex shrink-0 items-center gap-1 self-stretch rounded-full pl-2 text-ui-11 tabular-nums text-muted-foreground transition-colors hover:text-foreground"
                  >
                    {activeHere} of {g.rows.length}
                    <HugeiconsIcon
                      icon={ChevronDownStandardIcon}
                      className={cn(
                        "size-3.5 transition-transform",
                        expanded && "rotate-180",
                      )}
                    />
                  </button>
                </div>
                {expanded && <ul className="flex flex-col pl-6">{rows}</ul>}
              </li>
            );
          })}
        </ul>
      </Field>

      <Field
        label="Prompt"
        hint={`Each measured run sends one of these. Rotating them keeps ngram drafting honest. ${prompts.find((p) => p.id === config.promptSet)?.hint ?? ""}`}
      >
        <Select
          value={config.promptSet}
          onValueChange={(promptSet) => setConfig({ promptSet })}
        >
          <SelectTrigger className="w-full">
            <SelectValue />
          </SelectTrigger>
          <SelectContent>
            {prompts.map((p) => (
              <SelectItem key={p.id} value={p.id}>
                {p.name}
              </SelectItem>
            ))}
          </SelectContent>
        </Select>
        {config.promptSet === CUSTOM_PROMPT_ID ? (
          <PromptListEditor
            value={config.customPrompt}
            onChange={(customPrompt) => setConfig({ customPrompt })}
          />
        ) : null}
      </Field>

      <MoreSettings
        summary={`${config.repetitions} run${config.repetitions === 1 ? "" : "s"}, ${config.maxTokens} tokens`}
      >
        {COUNTS.map(([label, key, min, max, step, hint]) => (
          <SettingLine key={key} label={label} hint={hint}>
            <CountInput
              label={label}
              value={config[key]}
              min={min}
              max={max}
              step={step}
              onCommit={(n) => setConfig({ [key]: n })}
            />
          </SettingLine>
        ))}
        <SwitchLine
          label="Rotate prompts"
          hint="Send a different prompt each run, so a cached reply can't look like speed."
          checked={config.rotatePrompts}
          onChange={(rotatePrompts) => setConfig({ rotatePrompts })}
        />
        <SwitchLine
          label="Restore chat's settings after"
          checked={config.restoreAfter}
          onChange={(restoreAfter) => setConfig({ restoreAfter })}
        />
      </MoreSettings>
    </SetupCard>
  );
}
