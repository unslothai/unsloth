// SPDX-License-Identifier: AGPL-3.0-only

import { useT } from "@/i18n";
import { copyToClipboard } from "@/lib/copy-to-clipboard";
import { cn } from "@/lib/utils";
import { ChevronRightIcon } from "lucide-react";
import { type FC, type ReactNode, type Ref, useState } from "react";

const compactTokens = new Intl.NumberFormat("en", {
  notation: "compact",
  maximumFractionDigits: 1,
});

function tokenLabel(tokens: number): string {
  return compactTokens.format(tokens).replace(/K$/, "k");
}

/** Non-overlapping token counts, supplied by the consumer for one context window. */
export type ContextSummaryData = {
  used: number;
  capacity: number;
  segments: readonly {
    key: string;
    label: string;
    tokens: number;
    /** CSS color shared by the track and its legend marker. */
    color: string;
    detail?: ReactNode;
  }[];
  /** Unused capacity earmarked by the consumer, separate from prompt usage. */
  reserve?: { tokens: number; label: string; freeLabel?: string };
  /** Optional inventories outside the token allocation (e.g. deferred tools). */
  inventories?: readonly { key: string; label: string; items: readonly string[] }[];
  compactAt?: number | null;
  prompt?: string | null;
};

export function ContextSummary({
  data,
  status,
  action,
  children,
  className,
  ref,
}: {
  data?: ContextSummaryData;
  status?: ReactNode;
  action?: ReactNode;
  children?: ReactNode;
  className?: string;
  ref?: Ref<HTMLElement>;
}) {
  const t = useT();
  const heading = (
    <header className="flex items-center justify-between gap-3">
      <h2 className="text-sm font-medium leading-5">{t("context.title")}</h2>
      {action}
    </header>
  );
  return (
    <section
      ref={ref}
      aria-label={t("context.title")}
      className={cn("grid gap-3 text-ui-13 leading-5", className)}
    >
      {data && data.capacity > 0 ? (
        <Breakdown data={data} heading={heading} />
      ) : (
        <>
          {heading}
          {status && <p role="status" className="text-muted-foreground">{status}</p>}
        </>
      )}
      {children}
    </section>
  );
}

function trackBackground(rows: readonly { tokens: number; color: string }[]) {
  const visible = rows.filter((row) => row.tokens > 0);
  if (visible.length < 2) return visible[0]?.color;
  const total = visible.reduce((sum, row) => sum + row.tokens, 0);
  let consumed = 0;
  const stops = visible.map(({ tokens, color }, index) => {
    const start = (100 * consumed) / total;
    consumed += tokens;
    const end = (100 * consumed) / total;
    if (index === visible.length - 1) return `${color} ${start}% 100%`;
    // The divider occupies at most one pixel or a fifth of a narrow segment.
    const divider = `max(${end - (end - start) / 5}%, calc(${end}% - 1px))`;
    const edge = `color-mix(in srgb, ${color} 60%, var(--popover))`;
    return `${color} ${start}% ${divider}, ${edge} ${divider} ${end}%`;
  });
  return `linear-gradient(to right, ${stops.join(", ")})`;
}

function Breakdown({ data, heading }: { data: ContextSummaryData; heading: ReactNode }) {
  const t = useT();
  const { capacity, used, compactAt, prompt } = data;
  const unused = Math.max(0, capacity - used);
  const reserved = Math.min(unused, Math.max(0, data.reserve?.tokens ?? 0));
  const rows = [
    ...data.segments,
    {
      key: "free-space",
      label: data.reserve?.freeLabel ?? t("context.free"),
      tokens: unused - reserved,
      color: "color-mix(in oklab, var(--muted-foreground) 25%, transparent)",
    },
    ...(data.reserve ? [{
      key: "reserve",
      label: data.reserve.label,
      tokens: reserved,
      color: "color-mix(in oklab, var(--muted-foreground) 50%, transparent)",
    }] : []),
  ];
  const percent = Math.min(100, Math.round((100 * used) / capacity));
  return (
    <>
      <div className="grid gap-2">
        {heading}
        <div className="grid gap-1">
          <div aria-live="polite">
            <span className="sr-only">
              {t("context.summary", {
                used: used.toLocaleString(),
                window: capacity.toLocaleString(),
                percent,
              })}
            </span>
            <div
              aria-hidden="true"
              className="flex flex-wrap items-baseline justify-between gap-x-3 tabular-nums"
            >
              <span className="font-medium">{percent}%</span>
              <span className="text-muted-foreground">
                {tokenLabel(used)} / {tokenLabel(capacity)}
              </span>
            </div>
          </div>
          <div className="relative" aria-hidden="true">
            <div
              className="h-1 rounded-full rtl:-scale-x-100"
              style={{ background: trackBackground(rows) }}
            />
            {compactAt != null && compactAt > 0 && (
              <div
                className="absolute -inset-y-0.5 w-px bg-foreground/60"
                style={{ insetInlineStart: `${Math.min(100, (100 * compactAt) / capacity)}%` }}
              />
            )}
          </div>
        </div>
        <dl className="mt-0.5 grid grid-cols-[minmax(0,1fr)_auto_auto] items-baseline gap-x-3 gap-y-1">
          {rows.map(({ key, ...row }) => (
            <Row key={key} {...row} percent={(100 * row.tokens) / capacity} />
          ))}
        </dl>
      </div>
      {data.inventories?.filter((group) => group.items.length > 0).map((group) => (
        <details key={group.key}>
          <summary className="context-row-label cursor-pointer">
            {group.label} ({group.items.length})
          </summary>
          <ul className="mt-1 max-h-40 overflow-y-auto text-xs leading-5 text-muted-foreground">
            {group.items.map((item, index) => <li key={index} className="break-words">{item}</li>)}
          </ul>
        </details>
      ))}
      {((compactAt != null && compactAt > 0) || prompt) && (
        <div className="grid gap-1 text-xs leading-4 text-muted-foreground">
          {compactAt != null && compactAt > 0 && (
            <p title={compactAt.toLocaleString()}>
              {t("context.compactsAt", { tokens: tokenLabel(compactAt) })}
            </p>
          )}
          {prompt && <PromptToggle prompt={prompt} />}
        </div>
      )}
    </>
  );
}

const Row: FC<{
  label: string;
  tokens: number;
  percent: number;
  color: string;
  detail?: ReactNode;
}> = ({ label, tokens, percent, color, detail }) => {
  const [open, setOpen] = useState(false);
  return (
    <>
      <dt className="min-w-0">
        <span className="context-row-label">
          <span
            aria-hidden="true"
            className="context-row-marker rounded-full"
            style={{ backgroundColor: color }}
          />
          {detail ? (
            <button
              type="button"
              onClick={() => setOpen(!open)}
              aria-expanded={open}
              className="inline-flex items-center gap-1 outline-none focus-visible:underline"
            >
              {label}
              <ChevronRightIcon
                className={cn(
                  "size-3 text-muted-foreground transition-transform",
                  open && "rotate-90",
                )}
              />
            </button>
          ) : (
            label
          )}
        </span>
      </dt>
      <dd className="col-span-2 grid grid-cols-subgrid text-right tabular-nums">
        <span title={tokens.toLocaleString()}>
          <span aria-hidden="true">{tokenLabel(tokens)}</span>
          <span className="sr-only">{tokens.toLocaleString()}</span>
        </span>
        <span className="text-muted-foreground">{percent.toFixed(1)}%</span>
      </dd>
      {open && (
        <dd className="col-span-3 max-h-40 overflow-y-auto break-words text-xs leading-5 text-muted-foreground">
          {detail}
        </dd>
      )}
    </>
  );
};

const TEXT_BUTTON =
  "text-muted-foreground outline-none hover:text-foreground focus-visible:text-foreground";

const PromptToggle: FC<{ prompt: string }> = ({ prompt }) => {
  const t = useT();
  const [open, setOpen] = useState(false);
  return (
    <div className="grid gap-2 text-xs">
      <div className="flex gap-3">
        <button
          type="button"
          onClick={() => setOpen(!open)}
          aria-expanded={open}
          className={TEXT_BUTTON}
        >
          {open ? t("context.hidePrompt") : t("context.showPrompt")}
        </button>
        {open ? (
          <button
            type="button"
            onClick={() => void copyToClipboard(prompt)}
            className={TEXT_BUTTON}
          >
            {t("chatMenu.copy")}
          </button>
        ) : null}
      </div>
      {open ? (
        <pre className="max-h-96 overflow-auto whitespace-pre-wrap break-words rounded-[12px] bg-muted px-3 py-2 font-mono">
          {prompt}
        </pre>
      ) : null}
    </div>
  );
};
