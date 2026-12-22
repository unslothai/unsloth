"use client";

import "@/i18n/en/surfaces";
import {
  Tooltip,
  TooltipContent,
  TooltipTrigger,
} from "@/components/ui/tooltip";
import { Popover, PopoverContent, PopoverTrigger } from "@/components/ui/popover";
import { type TranslationKey, useT } from "@/i18n";
import { cn } from "@/lib/utils";
import {
  type CSSProperties,
  type FC,
  type MouseEvent,
  type PointerEvent,
  type ReactNode,
  useEffect,
  useRef,
  useState,
} from "react";
import {
  type ContextUsageBarInput,
  deriveContextUsageBar,
  formatTokenCountFull,
  getSeverityColor,
} from "../lib/context-usage-bar-state";
import type { ContextView } from "../utils/context-command";

const RING_RADIUS = 6.25;
const RING_LENGTH = 2 * Math.PI * RING_RADIUS;

export const UsageRing: FC<{
  percent: number | null;
  stroke: string;
}> = ({ percent, stroke }) => (
  <svg viewBox="0 0 16 16" aria-hidden={true} className="size-icon shrink-0 -rotate-90">
    <circle cx={8} cy={8} r={RING_RADIUS} fill="none" strokeWidth={2} className="stroke-(--track)" />
    {percent ? (
      <circle
        cx={8}
        cy={8}
        r={RING_RADIUS}
        fill="none"
        strokeWidth={2}
        strokeLinecap="round"
        strokeDasharray={RING_LENGTH}
        strokeDashoffset={RING_LENGTH * (1 - percent / 100)}
        className={cn("transition-[stroke-dashoffset]", stroke)}
      />
    ) : null}
  </svg>
);

const DOT_TRIM_CH = 0.15;

// Gap each side of the slash minus glyph side bearing (JetBrains Mono, in ch).
const SLASH_GAP_CH = 0.55;
function slashMargins(before: string, after: string): [number, number] {
  const beforeBearing = before === "k" ? 0.03 : before === "—" ? 0 : 0.11;
  const afterBearing = after === "1" ? 0.17 : 0.11;
  return [SLASH_GAP_CH - beforeBearing - 0.08, SLASH_GAP_CH - 0.12 - afterBearing];
}

function faceWidthCh(face: string): number {
  const dots = face.split(".").length - 1;
  const at = face.indexOf(" / ");
  const [left, right] = at >= 0 ? slashMargins(face[at - 1] ?? "", face[at + 3] ?? "") : [1, 1];
  return face.length + left + right - 2 - dots * 2 * DOT_TRIM_CH;
}

const TokenCount: FC<{ text: string }> = ({ text }) => (
  <>
    {text.split(".").map((part, i) => (
      <span key={i}>
        {i > 0 ? <span className="-mx-[0.088ch] text-[0.85em]">.</span> : null}
        {part}
      </span>
    ))}
  </>
);

const Face: FC<{ face: string }> = ({ face }) => {
  const slash = face.indexOf(" / ");
  if (slash < 0) return <span><TokenCount text={face} /></span>;
  const [left, right] = slashMargins(face[slash - 1] ?? "", face[slash + 3] ?? "");
  return (
    <span>
      <TokenCount text={face.slice(0, slash)} />
      <span style={{ marginLeft: `${left}ch`, marginRight: `${right}ch` }}>/</span>
      <TokenCount text={face.slice(slash + 3)} />
    </span>
  );
};

// A mouse click pins it open (the shared Tooltip pins only on touch) until an outside press or Escape.
function useClickPin(enabled: boolean) {
  const [hovered, setHovered] = useState(false);
  const [pinned, setPinned] = useState(false);
  const triggerRef = useRef<HTMLButtonElement>(null);
  useEffect(() => {
    if (!pinned) return;
    const release = (event: Event) => {
      const target = event.target as Element | null;
      if (triggerRef.current?.contains(target) || target?.closest?.('[data-slot="tooltip-content"]')) {
        return;
      }
      setPinned(false);
    };
    const releaseOnEscape = (event: KeyboardEvent) => {
      if (event.key === "Escape") setPinned(false);
    };
    document.addEventListener("pointerdown", release, true);
    document.addEventListener("keydown", releaseOnEscape, true);
    return () => {
      document.removeEventListener("pointerdown", release, true);
      document.removeEventListener("keydown", releaseOnEscape, true);
    };
  }, [pinned]);
  if (!enabled) return null;
  return {
    root: { open: hovered || pinned, onOpenChange: setHovered },
    trigger: {
      ref: triggerRef,
      onClick: () => setPinned((was) => !was),
      "aria-expanded": pinned,
    },
  };
}

export type RenderContextUsage = (includeTotals?: boolean) => ReactNode;

const BOTTOM_FADE = "[mask-image:linear-gradient(to_bottom,#000_calc(100%-48px),transparent)]";

const FadingScroll: FC<{ children: ReactNode }> = ({ children }) => {
  const ref = useRef<HTMLDivElement>(null);
  const [more, setMore] = useState(false);
  useEffect(() => {
    const box = ref.current;
    if (!box) return;
    const measure = () => setMore(box.scrollTop + box.clientHeight < box.scrollHeight - 1);
    measure();
    const resizes = new ResizeObserver(measure);
    resizes.observe(box);
    for (const child of box.children) resizes.observe(child);
    const mutations = new MutationObserver(measure);
    mutations.observe(box, { childList: true, subtree: true, attributes: true });
    box.addEventListener("scroll", measure, { passive: true });
    return () => {
      resizes.disconnect();
      mutations.disconnect();
      box.removeEventListener("scroll", measure);
    };
  }, []);
  return (
    <div
      ref={ref}
      className={cn(
        // Important: a global rule sets scrollbar-width: thin, which Chromium prefers over ::-webkit-scrollbar.
        "flex min-h-0 flex-col gap-3 overflow-y-auto overscroll-contain p-4 [scrollbar-width:none]! [&::-webkit-scrollbar]:hidden",
        more && BOTTOM_FADE,
      )}
    >
      {children}
    </div>
  );
};
type RenderPanel = (renderUsage: RenderContextUsage) => ReactNode;

function ContextBreakdownPreview({ breakdown }: { breakdown: ContextView }) {
  const t = useT();
  const totals = { system: 0, tools: 0, messages: 0 };
  for (const { key, tokens } of breakdown.segments) {
    const group = key === "memory" ? "system" : key === "skills" || key === "mcp" ? "tools" : key;
    totals[group] += tokens;
  }
  const rows = [
    { label: t("context.system"), tokens: totals.system },
    { label: t("context.tools", { count: breakdown.toolNames.length }), tokens: totals.tools },
    { label: t("context.messages"), tokens: totals.messages },
    { label: t("context.free"), tokens: breakdown.free },
  ];
  return (
    <dl className="grid gap-2 border-t border-border/40 pt-2" data-slot="context-breakdown">
      {rows.map(({ label, tokens }) => (
        <div key={label} className="flex items-center justify-between gap-4">
          <dt className="text-muted-foreground">{label}</dt>
          <dd className="font-mono tabular-nums">{formatTokenCountFull(tokens)}</dd>
        </div>
      ))}
    </dl>
  );
}

export const ContextUsageBar: FC<
  ContextUsageBarInput & {
    className?: string;
    compactUnknownAsIcon?: boolean;
    pinOnClick?: boolean;
    renderPanel?: RenderPanel;
    /** Replaces the hover surface's shape and colour (the API page's pill). */
    hoverClassName?: string;
    /** Side padding of the face, in --spacing units; the widths below count it. */
    padX?: number;
    ringFirst?: boolean;
    /** Text width, never compacting: the ch widths assume the mono face. */
    fitContent?: boolean;
    breakdown?: ContextView | null;
    onOpen?: () => void;
    onClose?: () => void;
  }
> = ({
  className,
  compactUnknownAsIcon = false,
  pinOnClick = false,
  renderPanel,
  hoverClassName,
  padX = 2.5,
  ringFirst = false,
  fitContent = false,
  breakdown = null,
  onOpen,
  onClose,
  ...input
}) => {
  const t = useT();
  const [panelPinned, setPanelPinned] = useState(false);
  const [panelHovered, setPanelHovered] = useState(false);
  const panelOpen = panelPinned || panelHovered;
  const restoreTriggerFocus = useRef(false);
  const hoverTimer = useRef<ReturnType<typeof setTimeout>>(undefined);
  const hoverIntent = (open: boolean) => {
    clearTimeout(hoverTimer.current);
    hoverTimer.current = setTimeout(() => setPanelHovered(open), open ? 120 : 160);
  };
  useEffect(() => () => clearTimeout(hoverTimer.current), []);
  const pin = useClickPin(pinOnClick && !renderPanel);
  const state = deriveContextUsageBar(input, t);
  if (!state) return null;

  const { cached, cacheWrites, promptTokens, completionTokens } = input.estimated
    ? {}
    : input;
  const { percent, advice, face } = state;
  // A narrow chat header needs the icon fallback even when a provider has no known window.
  // The tooltip and accessible label still carry the full token count.
  const compactFace = compactUnknownAsIcon ? null : state.compactFace;
  const severity = getSeverityColor(percent ?? 0);
  // The ring shows whenever there is a window to fill, even before anything is counted.
  const showRing = state.compactFace === null;
  // Mono text, so widths are exact in ch. Full: padding, face, and the gap and ring. Compact: an icon button.
  const fullWidth = showRing
    ? `calc(${faceWidthCh(face)}ch + var(--icon-size) + ${2 * padX + 2} * var(--spacing))`
    : `calc(${faceWidthCh(face)}ch + ${2 * padX} * var(--spacing))`;
  const compactWidth =
    compactFace === null ? "calc(30px * var(--ui-space-scale, 1))" : `calc(${faceWidthCh(compactFace)}ch + ${2 * padX} * var(--spacing))`;
  const padStyle = { paddingInline: `calc(${padX} * var(--spacing))` };
  const hover = hoverClassName ?? "rounded-[10px] transition-colors group-hover:bg-chat-icon-bg-hover";

  const detailValueClass = renderPanel ? "font-normal" : "font-mono tabular-nums";
  const withSetting = (key: TranslationKey) => {
    const [before, after] = t(key).split("{setting}");
    return (
      <>
        {before}
        <span className="font-medium">
          {t("chatExtras.contextUsage.contextSetting")}
        </span>
        {after}
      </>
    );
  };
  const button = (
    <button
      type="button"
      {...pin?.trigger}
      {...(renderPanel
        ? {
            onClick: (event: MouseEvent<HTMLButtonElement>) => {
              event.preventDefault();
              clearTimeout(hoverTimer.current);
              if (panelPinned) {
                setPanelPinned(false);
                setPanelHovered(false);
              } else {
                restoreTriggerFocus.current = true;
                setPanelPinned(true);
                setPanelHovered(true);
              }
            },
            onPointerEnter: (event: PointerEvent<HTMLButtonElement>) => {
              if (event.pointerType === "mouse") hoverIntent(true);
            },
            onPointerLeave: (event: PointerEvent<HTMLButtonElement>) => {
              if (event.pointerType === "mouse") hoverIntent(false);
            },
          }
        : {})}
      aria-label={state.label}
      style={
        fitContent
          ? undefined
          : {
              width:
                "calc(clamp(0px, (100% - var(--full) + 1px) * 999, var(--full)) + clamp(0px, (var(--full) - 100% - 1px) * 999, var(--compact)))",
            }
      }
      className={cn(
        "group grid h-full items-center justify-self-end overflow-hidden rounded-[10px] text-chat-icon-fg tabular-nums whitespace-nowrap hover:text-chat-icon-fg-hover focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring",
        "[--track:rgb(0_0_0_/_calc(0.14*var(--contrast-wash-gain,1)))] dark:[--track:rgb(255_255_255_/_calc(0.2*var(--contrast-wash-gain,1)))]",
      )}
    >
      {fitContent ? null : (
      <span
        className="col-start-1 row-start-1 flex h-full items-center justify-center overflow-hidden"
        style={{ width: "clamp(0px, (var(--full) - 100% - 1px) * 999, 100%)" }}
      >
        {compactFace === null ? (
          <span className={cn("flex size-[calc(30px*var(--ui-space-scale,1))] shrink-0 items-center justify-center", hover)}>
            <UsageRing percent={percent} stroke={severity.stroke} />
          </span>
        ) : (
          <span className={cn("flex h-full shrink-0 items-center", hover)} style={padStyle}><Face face={compactFace} /></span>
        )}
      </span>
      )}
      <span
        className="col-start-1 row-start-1 h-full overflow-hidden"
        style={fitContent ? undefined : { width: "clamp(0px, (100% - var(--full) + 1px) * 999, var(--full))" }}
      >
        <span
          className={cn("flex h-full items-center", fitContent ? "gap-1.5" : "w-(--full) gap-2", hover)}
          style={padStyle}
        >
          {showRing && ringFirst ? <UsageRing percent={percent} stroke={severity.stroke} /> : null}
          <Face face={face} />
          {showRing && !ringFirst ? <UsageRing percent={percent} stroke={severity.stroke} /> : null}
        </span>
      </span>
    </button>
  );

  const trigger = (
    <div
      style={
        fitContent
          ? undefined
          : ({
              "--full": fullWidth,
              "--compact": compactWidth,
              gridTemplateColumns: "minmax(var(--compact), var(--full))",
            } as CSSProperties)
      }
      className={cn(
        fitContent ? "flex items-center" : "grid shrink! items-center",
        "font-mono text-ui-13",
        className,
      )}
    >
      <TooltipTrigger asChild disableClickToggle={!!renderPanel}>
        {renderPanel ? <PopoverTrigger asChild>{button}</PopoverTrigger> : button}
      </TooltipTrigger>
    </div>
  );

  const renderUsage = (includeTotals = true) => (
    <div className={cn(
      "grid min-w-48",
      renderPanel ? "gap-1 text-ui-13 leading-5 tabular-nums" : "gap-2 text-sm",
    )}>
      {percent !== null && includeTotals ? (
        <div className="flex items-center justify-between gap-4">
          <span className="text-muted-foreground">
            {t(
              input.estimated
                ? "chatExtras.contextUsage.estimatedUsage"
                : "chatExtras.contextUsage.usage",
            )}
          </span>
          <span className={cn(detailValueClass, !renderPanel && ["font-medium", severity.text])}>
            {input.estimated ? "~" : ""}
            {percent.toFixed(1)}%
          </span>
        </div>
      ) : null}
      {renderPanel && includeTotals && !input.cloud && percent !== null && (
        <div
          aria-hidden="true"
          data-slot="context-usage-track"
          className="relative mb-1 flex h-1 overflow-hidden rounded-full bg-muted-foreground/25"
        >
          <div className={severity.bar} style={{ flexBasis: `${percent}%` }} />
          {state.compactMarkPercent !== null && (
            <div className="absolute inset-y-0 w-px bg-foreground" style={{ insetInlineStart: `${state.compactMarkPercent}%` }} />
          )}
        </div>
      )}
      {promptTokens !== undefined && (
        <div className="flex items-center justify-between gap-4">
          <span className="text-muted-foreground">
            {t("chatExtras.contextUsage.promptTokens")}
          </span>
          <span className={detailValueClass}>
            {formatTokenCountFull(promptTokens)}
          </span>
        </div>
      )}
      {completionTokens !== undefined && (
        <div className="flex items-center justify-between gap-4">
          <span className="text-muted-foreground">
            {t("chatExtras.contextUsage.completion")}
          </span>
          <span className={detailValueClass}>
            {formatTokenCountFull(completionTokens)}
          </span>
        </div>
      )}
      {(input.compactionCount ?? 0) > 0 && (
        <div className="flex items-center justify-between gap-4">
          <span className="text-muted-foreground">
            {t("chatExtras.contextUsage.compactions")}
          </span>
          <span className={detailValueClass}>
            {input.compactionCount}
          </span>
        </div>
      )}
      {typeof input.compactAt === "number" && input.compactAt > 0 && (
        <div
          className="flex items-center justify-between gap-4"
          data-slot="compaction-trigger-row"
        >
          <span className="text-muted-foreground">
            {t("chatExtras.contextUsage.autoCompactsAt")}
          </span>
          <span className={detailValueClass}>
            {formatTokenCountFull(input.compactAt)}
          </span>
        </div>
      )}
      {cached !== undefined && cached > 0 && (
        <div className="flex items-center justify-between gap-4">
          <span className="text-muted-foreground">
            {t("chatExtras.contextUsage.cacheHits")}
          </span>
          <span className={detailValueClass}>
            {formatTokenCountFull(cached)}
          </span>
        </div>
      )}
      {cacheWrites !== undefined && cacheWrites > 0 && (
        <div className="flex items-center justify-between gap-4">
          <span className="text-muted-foreground">
            {t("chatExtras.contextUsage.cacheWrites")}
          </span>
          <span className={detailValueClass}>
            {formatTokenCountFull(cacheWrites)}
          </span>
        </div>
      )}
      {includeTotals && (
        <div
          className={cn(
            "flex items-center justify-between gap-4",
            (percent !== null || state.hasUsageDetails) &&
              "mt-0.5 border-t border-border/40 pt-2.5",
          )}
        >
          <span className="text-muted-foreground">{state.totalRowName}</span>
          <span className={detailValueClass}>{state.totalRowValue}</span>
        </div>
      )}
      {input.estimated ? (
        <div className="mt-1 max-w-64 text-ui-11 leading-snug text-muted-foreground/90">
          {t("chatExtras.contextUsage.estimatedNote")}
        </div>
      ) : null}
      {advice !== "none" ? (
        <div className="mt-1 max-w-64 text-ui-11 leading-snug text-muted-foreground/90">
          {withSetting(
            advice === "mlx-past-limit"
              ? "chatExtras.contextUsage.advice.mlxPastLimit"
              : advice === "mlx-near-limit"
                ? "chatExtras.contextUsage.advice.mlxNearLimit"
                : advice === "mlx-refuses-past-limit"
                  ? "chatExtras.contextUsage.advice.mlxRefusesPastLimit"
                  : advice === "unenforced-limit"
                    ? "chatExtras.contextUsage.advice.unenforcedLimit"
                    : "chatExtras.contextUsage.advice.stopsAtLimit",
          )}
        </div>
      ) : null}
    </div>
  );
  const control = (
    <Tooltip
      {...pin?.root}
      open={renderPanel ? false : pin?.root.open}
      onOpenChange={(open) => {
        pin?.root.onOpenChange(open);
        if (open && !renderPanel) onOpen?.();
        if (!open) onClose?.();
      }}
    >
      {trigger}
      {!renderPanel && (
        <TooltipContent
          side="bottom"
          sideOffset={8}
          variant="none"
          className="dropdown-surface grid gap-2 rounded-lg bg-popover px-4 py-3 font-sans text-popover-foreground shadow-[0_2px_8px_-2px_rgba(0,0,0,0.16)] [&_span>svg]:hidden!"
        >
          {renderUsage()}
          {breakdown && <ContextBreakdownPreview breakdown={breakdown} />}
        </TooltipContent>
      )}
    </Tooltip>
  );

  if (!renderPanel) return control;
  return (
    <Popover
      open={panelOpen}
      onOpenChange={(open) => {
        if (open) return;
        clearTimeout(hoverTimer.current);
        setPanelPinned(false);
        setPanelHovered(false);
      }}
    >
      {control}
      <PopoverContent
        side="bottom"
        align="end"
        sideOffset={8}
        aria-label={t("context.title")}
        className="dropdown-surface w-80 gap-0 overflow-hidden rounded-lg p-0"
        onPointerEnter={() => clearTimeout(hoverTimer.current)}
        onPointerLeave={() => hoverIntent(false)}
        onOpenAutoFocus={(event) => {
          if (!panelPinned) event.preventDefault();
        }}
        onCloseAutoFocus={(event) => {
          if (!restoreTriggerFocus.current) event.preventDefault();
          restoreTriggerFocus.current = false;
        }}
      >
        <FadingScroll>{renderPanel(renderUsage)}</FadingScroll>
      </PopoverContent>
    </Popover>
  );
};
