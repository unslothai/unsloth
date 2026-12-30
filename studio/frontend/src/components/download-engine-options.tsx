// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { type ReactNode, useId } from "react";

export function RadioOption({
  name,
  checked,
  onSelect,
  title,
  detail,
  children,
}: {
  name: string;
  checked: boolean;
  onSelect: () => void;
  title: string;
  detail: string;
  children: ReactNode;
}) {
  return (
    <label className="flex cursor-pointer items-start gap-3 rounded-2xl border border-border p-3.5 has-checked:border-primary has-checked:bg-primary/5 has-focus-visible:ring-2 has-focus-visible:ring-ring">
      <input
        type="radio"
        name={name}
        className="mt-0.5 size-4 shrink-0 cursor-pointer appearance-none rounded-full border border-muted-foreground/60 outline-none checked:border-[5px] checked:border-primary forced-colors:appearance-auto"
        checked={checked}
        onChange={onSelect}
      />
      <span className="grid min-w-0 flex-1 gap-1">
        <span className="flex flex-wrap items-baseline justify-between gap-x-2 gap-y-1 font-medium">
          {title}
          <span className="text-xs font-medium tabular-nums text-muted-foreground">
            {detail}
          </span>
        </span>
        <span className="text-sm text-muted-foreground">{children}</span>
      </span>
    </label>
  );
}

/** The engines a GGUF image model can be downloaded for, each with the size of its files. */
const ENGINES = [
  ["diffusers", "Diffusers", "Usually faster on a graphics card."],
  ["sd_cpp", "Native (sd.cpp)", "Usually needs less graphics memory."],
] as const;

export function DownloadEngineOptions({
  sizes,
  value,
  onChange,
}: {
  /** Formatted; null when a file does not tell its size. */
  sizes: Record<string, string | null>;
  value: string | null | undefined;
  onChange: (engine: "diffusers" | "sd_cpp") => void;
}) {
  const radioName = useId();
  return (
    <fieldset className="grid min-w-0 gap-2.5">
      <legend className="mb-2.5 text-sm font-medium">Engine</legend>
      {ENGINES.map(([engine, title, note]) => (
        <RadioOption
          key={engine}
          name={radioName}
          checked={value === engine}
          onSelect={() => onChange(engine)}
          title={title}
          detail={sizes[engine] ?? "Size unknown"}
        >
          {note}
        </RadioOption>
      ))}
    </fieldset>
  );
}
