// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { useLocale } from "@/i18n";
import { toast } from "@/lib/toast";
import { type FormEvent, type ReactElement, useId, useState } from "react";
import { saveModelPrice } from "./usage-api";
import {
  type UsageModel,
  chargedPart,
  formatPrice,
  parsePrice,
  priceText,
} from "./usage-report";

const FIELDS = [
  { key: "input", label: "Input" },
  { key: "cachedInput", label: "Cached input" },
  { key: "output", label: "Output" },
] as const;

export function UsageModelPrice({
  model,
  updatedAt,
  onSaved,
}: {
  model: UsageModel;
  updatedAt: number | null;
  onSaved: () => void;
}): ReactElement {
  const locale = useLocale();
  const formId = useId();
  const { price } = model;
  const [draft, setDraft] = useState<Record<
    (typeof FIELDS)[number]["key"],
    string
  > | null>(null);
  const [busy, setBusy] = useState(false);

  const save = async (next: Parameters<typeof saveModelPrice>[1]) => {
    setBusy(true);
    try {
      await saveModelPrice(model.id, next);
      setDraft(null);
      onSaved();
    } catch (error) {
      toast.error("Could not save the price", {
        description: error instanceof Error ? error.message : undefined,
      });
    } finally {
      setBusy(false);
    }
  };

  if (draft) {
    const input = parsePrice(draft.input);
    const output = parsePrice(draft.output);
    const cached = parsePrice(draft.cachedInput);
    const cachedOk = cached !== null || draft.cachedInput.trim() === "";
    const ready = input !== null && output !== null && cachedOk;
    const submit = (event: FormEvent): void => {
      event.preventDefault();
      if (ready) {
        void save({
          input,
          output,
          ...(cached === null ? {} : { cache_read: cached }),
        });
      }
    };
    return (
      <form
        aria-label="Price per 1M tokens"
        onSubmit={submit}
        className="flex flex-col gap-3 self-start rounded-2xl bg-muted/50 px-5 py-4"
      >
        <div className="grid grid-cols-3 gap-3">
          {FIELDS.map(({ key, label }) => (
            <div key={key} className="flex min-w-0 flex-col gap-1.5">
              <label
                htmlFor={`${formId}-${key}`}
                className="truncate text-ui-12 text-muted-foreground"
              >
                {label}
              </label>
              <Input
                id={`${formId}-${key}`}
                inputMode="decimal"
                autoComplete="off"
                autoFocus={key === "input"}
                value={draft[key]}
                placeholder={key === "cachedInput" ? "Same as input" : "0.00"}
                aria-invalid={
                  (draft[key].trim() !== "" &&
                    parsePrice(draft[key]) === null) ||
                  undefined
                }
                onChange={(event) =>
                  setDraft({ ...draft, [key]: event.target.value })
                }
              />
            </div>
          ))}
        </div>
        <div className="flex flex-wrap items-center gap-2">
          <p className="text-ui-12 text-muted-foreground">
            US dollars per 1M tokens. Also applies to past usage.
          </p>
          <div className="ml-auto flex items-center gap-2">
            <Button
              type="button"
              size="sm"
              variant="ghost"
              onClick={() => setDraft(null)}
            >
              Cancel
            </Button>
            <Button
              type="submit"
              size="sm"
              variant="dark"
              disabled={busy || !ready}
            >
              Save
            </Button>
          </div>
        </div>
      </form>
    );
  }

  const updated = updatedAt
    ? `, updated ${new Date(updatedAt).toLocaleDateString(locale, { month: "short", day: "numeric" })}`
    : "";
  const charged = chargedPart(model);
  const listed = price
    ? {
        custom: "Your price",
        catalog: `From models.dev${updated}`,
        builtin: "From Unsloth's own list",
      }[price.source]
    : "Not counted in the cost until you set one";
  const source = {
    all: `${price ? "Not used here, the" : "The"} provider reports what it charged`,
    some: price
      ? "Used only when the provider does not report its charge"
      : "Only what the provider reported is counted",
    none: listed,
  }[charged];
  return (
    <section
      aria-label="Price per 1M tokens"
      className="flex flex-wrap items-center gap-x-4 gap-y-2 self-start rounded-2xl bg-muted/50 px-5 py-4"
    >
      <div className="flex min-w-0 flex-1 basis-60 flex-col gap-0.5">
        <span className="text-ui-13 tabular-nums text-foreground">
          {price
            ? FIELDS.map(
                ({ key, label }) =>
                  `${label} ${formatPrice(price[key], locale)}`,
              ).join(" · ")
            : "No known price"}
        </span>
        <span className="text-ui-12 text-muted-foreground">
          {price ? `Per 1M tokens · ${source}` : source}
        </span>
      </div>
      {price?.source === "custom" ? (
        <Button
          type="button"
          size="sm"
          variant="ghost"
          disabled={busy}
          onClick={() => void save(null)}
        >
          Remove
        </Button>
      ) : null}
      {charged === "all" ? null : (
        <Button
          type="button"
          size="sm"
          variant="outline"
          disabled={busy}
          onClick={() =>
            setDraft({
              input: priceText(price?.input, locale),
              cachedInput: priceText(price?.cachedInput, locale),
              output: priceText(price?.output, locale),
            })
          }
        >
          {price ? "Change price" : "Set price"}
        </Button>
      )}
    </section>
  );
}
