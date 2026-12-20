// SPDX-License-Identifier: AGPL-3.0-only

import { useT } from "@/i18n";
import { ChevronRightStandardIcon } from "@/lib/chevron-icons";
import { copyToClipboard } from "@/lib/copy-to-clipboard";
import { cn } from "@/lib/utils";
import { HugeiconsIcon } from "@hugeicons/react";
import { type FC, Fragment, type ReactNode, type Ref, useState } from "react";

/** A `<details>` summary: label, a right chevron beside it that turns down while open, and an optional value at the end. */
export function DisclosureSummary({
  className,
  children,
  value,
}: {
  className?: string;
  children: ReactNode;
  value?: ReactNode;
}) {
  return (
    <summary
      className={cn(
        "group/disclosure flex cursor-pointer list-none items-center gap-1.5 rounded-sm text-foreground focus-visible:outline-ring [&::-webkit-details-marker]:hidden",
        className,
      )}
    >
      <span className="min-w-0 truncate">{children}</span>
      <HugeiconsIcon
        icon={ChevronRightStandardIcon}
        strokeWidth={1.75}
        className="size-3.5 shrink-0 text-muted-foreground transition-[transform,color] group-hover/disclosure:text-foreground [details[open]>summary>&]:rotate-90"
      />
      {value != null ? (
        <span className="ml-auto shrink-0 pl-3 tabular-nums text-muted-foreground">
          {value}
        </span>
      ) : null}
    </summary>
  );
}

const compactTokens = new Intl.NumberFormat("en", {
  notation: "compact",
  maximumFractionDigits: 1,
});

function tokenLabel(tokens: number): string {
  return compactTokens.format(tokens).replace(/K$/, "k");
}

function exactTokenLabel(tokens: number): string {
  return tokens.toLocaleString();
}

export type ContextSummaryData = {
  used: number;
  capacity: number;
  segments: readonly {
    key: string;
    label: string;
    tokens: number;
    color: string;
    detail?: ReactNode;
  }[];
  reserve?: { tokens: number; label: string; freeLabel?: string };
  inventories?: readonly {
    key: string;
    label: string;
    items: readonly string[];
  }[];
  compactAt?: number | null;
  prompt?: string | null;
};

export function ContextSummary({
  data,
  status,
  action,
  children,
  className,
  exactCounts = false,
  technicalDetails,
  beforeDetails,
  ref,
}: {
  data?: ContextSummaryData;
  status?: ReactNode;
  action?: ReactNode;
  children?: ReactNode;
  className?: string;
  exactCounts?: boolean;
  technicalDetails?: ReactNode;
  /** Rendered just above the Technical details disclosure (the chat's Auto-compact control). */
  beforeDetails?: ReactNode;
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
        <Breakdown
          data={data}
          heading={heading}
          exactCounts={exactCounts}
          technicalDetails={technicalDetails}
          beforeDetails={beforeDetails}
        />
      ) : (
        <>
          {heading}
          {status && (
            <p role="status" className="text-muted-foreground">
              {status}
            </p>
          )}
          {beforeDetails}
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

function Breakdown({
  data,
  heading,
  exactCounts,
  technicalDetails,
  beforeDetails,
}: {
  data: ContextSummaryData;
  heading: ReactNode;
  exactCounts: boolean;
  technicalDetails?: ReactNode;
  beforeDetails?: ReactNode;
}) {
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
    ...(data.reserve
      ? [
          {
            key: "reserve",
            label: data.reserve.label,
            tokens: reserved,
            color:
              "color-mix(in oklab, var(--muted-foreground) 50%, transparent)",
          },
        ]
      : []),
  ];
  const percent = Math.min(100, Math.round((100 * used) / capacity));
  const formatTokens = exactCounts ? exactTokenLabel : tokenLabel;
  const exactSummary = t("context.summary", {
    used: used.toLocaleString(),
    window: capacity.toLocaleString(),
    percent,
  });
  const compactionLabel = (format: (tokens: number) => string) =>
    compactAt != null && compactAt > 0
      ? t("context.compactsAt", { tokens: format(compactAt) })
      : null;
  return (
    <>
      <div className="grid gap-2">
        {heading}
        <div className="grid gap-1">
          <div aria-live="polite">
            <span className="sr-only">{exactSummary}</span>
            <div
              aria-hidden="true"
              className="flex flex-wrap items-baseline justify-between gap-x-3 tabular-nums"
            >
              <span className="font-medium">{percent}%</span>
              <span className="text-muted-foreground">
                {formatTokens(used)} / {formatTokens(capacity)}
              </span>
            </div>
          </div>
          <div
            aria-hidden="true"
            className="h-1 rounded-full rtl:-scale-x-100"
            style={{ background: trackBackground(rows) }}
          />
        </div>
        <dl className="mt-0.5 grid grid-cols-[minmax(0,1fr)_auto_auto] items-baseline gap-x-3 gap-y-1">
          {rows.map(({ key, ...row }) => (
            <Row
              key={key}
              {...row}
              percent={(100 * row.tokens) / capacity}
              formatTokens={formatTokens}
            />
          ))}
        </dl>
      </div>
      {data.inventories
        ?.filter((group) => group.items.length > 0)
        .map((group) => (
          <details key={group.key}>
            <DisclosureSummary value={group.items.length}>
              {group.label}
            </DisclosureSummary>
            <ul className="mt-1 max-h-40 overflow-y-auto text-xs leading-5 text-muted-foreground">
              {group.items.map((item, index) => (
                <li key={index} className="break-words">
                  {item}
                </li>
              ))}
            </ul>
          </details>
        ))}
      {((!beforeDetails && compactAt != null && compactAt > 0) || prompt) && (
        <div className="grid gap-1 text-xs leading-4 text-muted-foreground">
          {/* The chat popover names it in its Auto-compact section instead. */}
          {!beforeDetails && compactAt != null && compactAt > 0 && (
            <p title={compactAt.toLocaleString()}>
              {compactionLabel(formatTokens)}
            </p>
          )}
          {prompt && <PromptToggle prompt={prompt} />}
        </div>
      )}
      {beforeDetails}
      {technicalDetails && (
        <details className="border-t border-border/60 pt-2.5">
          <DisclosureSummary className="text-ui-13 font-normal leading-5">
            {t("common.technicalDetails")}
          </DisclosureSummary>
          <div className="mt-2 grid gap-2">
            <p>{exactSummary}</p>
            <dl className="grid grid-cols-[minmax(0,1fr)_auto] items-baseline gap-x-3 gap-y-1">
              {rows.map(({ key, label, tokens }) => (
                <Fragment key={key}>
                  <dt>{label}</dt>
                  <dd className="text-right tabular-nums">
                    {exactTokenLabel(tokens)}
                  </dd>
                </Fragment>
              ))}
            </dl>
            {compactAt != null && compactAt > 0 && (
              <p>{compactionLabel(exactTokenLabel)}</p>
            )}
            <div className="border-t border-border/60 pt-2">
              {technicalDetails}
            </div>
          </div>
        </details>
      )}
    </>
  );
}

const Row: FC<{
  label: string;
  tokens: number;
  percent: number;
  formatTokens: (tokens: number) => string;
  color: string;
  detail?: ReactNode;
}> = ({ label, tokens, percent, color, detail, formatTokens }) => {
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
              <HugeiconsIcon
                icon={ChevronRightStandardIcon}
                strokeWidth={1.75}
                className={cn(
                  "size-3.5 text-muted-foreground transition-transform",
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
          <span aria-hidden="true">{formatTokens(tokens)}</span>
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
          className={cn(TEXT_BUTTON, "group/prompt flex items-center gap-1")}
        >
          {open ? t("context.hidePrompt") : t("context.showPrompt")}
          <HugeiconsIcon
            icon={ChevronRightStandardIcon}
            strokeWidth={1.75}
            className={cn(
              "size-3.5 shrink-0 transition-transform",
              open && "rotate-90",
            )}
          />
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
        // The rounded box clips and the pre scrolls, so the scrollbar never squares the corners.
        <div className="overflow-hidden rounded-[12px] bg-muted">
          <pre className="max-h-96 overflow-auto whitespace-pre-wrap break-words px-3 py-2 font-mono text-ui-11 leading-4">
            {prompt}
          </pre>
        </div>
      ) : null}
    </div>
  );
};
