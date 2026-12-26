// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  ArrowDataTransferHorizontalIcon,
  HistoryIcon,
} from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { MinusIcon, PlusIcon, Shuffle } from "lucide-react";
import {
  type ReactNode,
  createContext,
  useContext,
  useId,
  useRef,
  useState,
} from "react";

import {
  CollapsibleSection,
  SECTION_LINE,
} from "@/components/collapsible-section";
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
import { ParamSlider } from "@/features/chat";
import { cn } from "@/lib/utils";
import { useCreateView } from "./create-store";
import { ResetValue } from "./model-settings";

/** Inside Advanced a group is a plain heading: nothing in there folds twice. */
const Folded = createContext(false);

const GROUP_BODY =
  "grid min-w-0 grid-cols-1 gap-4 [&>*]:min-w-0 [&_.panel-number-input]:-mr-3";

/** Settings that belong together: a section of the panel, as in Chat's run settings. Gone while nothing in it applies. */
export function PanelGroup({
  title,
  hint,
  action,
  children,
}: {
  title?: string;
  hint?: ReactNode;
  action?: ReactNode;
  children: ReactNode;
}) {
  const folded = useContext(Folded);
  if (!title)
    return (
      <div className={cn(GROUP_BODY, SECTION_LINE, "py-5 empty:hidden")}>
        {children}
      </div>
    );
  const extras = (hint || action) && (
    <>
      {action}
      {hint && <InfoHint>{hint}</InfoHint>}
    </>
  );
  if (folded)
    return (
      <section
        aria-label={title}
        className="grid min-w-0 grid-cols-1 gap-4 has-[>[data-section-body]:empty]:hidden"
      >
        <div className="flex items-center justify-between text-ui-12 font-medium leading-none tracking-[0.04em] text-nav-fg-muted">
          <h3>{title}</h3>
          <span className="flex items-center gap-1">{extras}</span>
        </div>
        <div data-section-body="" className={GROUP_BODY}>
          {children}
        </div>
      </section>
    );
  return (
    <CollapsibleSection
      label={title}
      stateKey={`media.${title}`}
      defaultOpen={true}
      keepMounted={true}
      headerAction={extras || undefined}
      bodyClassName={GROUP_BODY}
    >
      {children}
    </CollapsibleSection>
  );
}

/** The settings few people change, at the end of the list. Closed until asked for. */
export function AdvancedSettings({
  changed = false,
  children,
}: {
  /** Something in here is off its default, which a closed section would hide. */
  changed?: boolean;
  children: ReactNode;
}) {
  const open = useCreateView((s) => s.advancedOpen);
  const setOpen = useCreateView((s) => s.setAdvancedOpen);
  const ref = useRef<HTMLDivElement>(null);
  return (
    <div ref={ref} className="min-w-0">
      <CollapsibleSection
        label="Advanced"
        open={open}
        onOpenChange={(next) => {
          setOpen(next);
          // It opens below the fold.
          if (next)
            requestAnimationFrame(() =>
              ref.current?.scrollIntoView({ block: "start" }),
            );
        }}
        headerAction={
          changed && !open ? (
            <span className="-my-1 rounded-full bg-control-accent/15 px-2 py-1 leading-none text-foreground">
              Changed
            </span>
          ) : undefined
        }
        bodyClassName="grid min-w-0 grid-cols-1 gap-7"
      >
        <Folded.Provider value={true}>{children}</Folded.Provider>
      </CollapsibleSection>
    </div>
  );
}

const LABEL = "text-ui-13 font-medium leading-[1.25] tracking-nav text-nav-fg";

/** A name on the left, its control on the right. */
export function PanelRow({
  label,
  hint,
  badge,
  htmlFor,
  children,
}: {
  label: string;
  hint?: ReactNode;
  badge?: ReactNode;
  htmlFor?: string;
  children: ReactNode;
}) {
  return (
    <div className="flex min-h-8 min-w-0 items-center justify-between gap-3 pointer-coarse:min-h-10">
      <span className="flex min-w-0 flex-1 flex-wrap items-center gap-x-1.5 gap-y-0.5">
        <label htmlFor={htmlFor} className={LABEL}>
          {label}
        </label>
        {hint && <InfoHint>{hint}</InfoHint>}
        {badge}
      </span>
      {children}
    </div>
  );
}

/** A control too wide to share a line with its name. */
export function PanelField({
  label,
  hint,
  action,
  children,
}: {
  label: string;
  hint?: ReactNode;
  action?: ReactNode;
  children: ReactNode;
}) {
  return (
    <div className="flex min-w-0 flex-col gap-2">
      <div className="flex min-h-5 items-center gap-1.5">
        <span className={LABEL}>{label}</span>
        {hint && <InfoHint>{hint}</InfoHint>}
        {action && <span className="ml-auto">{action}</span>}
      </div>
      {children}
    </div>
  );
}

export function PanelSwitch({
  label,
  hint,
  badge,
  checked,
  onChange,
  disabled,
}: {
  label: string;
  hint?: ReactNode;
  badge?: ReactNode;
  checked: boolean;
  onChange: (on: boolean) => void;
  disabled?: boolean;
}) {
  const id = useId();
  return (
    <PanelRow label={label} hint={hint} badge={badge} htmlFor={id}>
      <Switch
        id={id}
        checked={checked}
        onCheckedChange={onChange}
        disabled={disabled}
        aria-label={label}
      />
    </PanelRow>
  );
}

export function PanelSlider({
  hint,
  initial,
  ...slider
}: {
  label: string;
  hint?: ReactNode;
  value: number;
  min: number;
  max: number;
  step: number;
  onChange: (value: number) => void;
  /** The model's own value: a reset button shows while `value` differs. */
  initial?: number;
  disabled?: boolean;
}) {
  return (
    <ParamSlider
      {...slider}
      info={hint}
      labelAction={
        initial !== undefined &&
        slider.value !== initial && (
          <ResetValue
            label={slider.label}
            value={initial}
            onReset={() => slider.onChange(initial)}
          />
        )
      }
    />
  );
}

/** Value and chevron only: a column of boxes says nothing the rows do not. */
export const PANEL_SELECT =
  "-mr-2.5 !h-8 pointer-coarse:!h-10 !w-auto min-w-0 max-w-[62%] shrink-0 gap-1 !border-0 !bg-transparent !px-2.5 !text-ui-13 text-muted-foreground shadow-none transition-colors hover:!bg-wash-8 hover:text-foreground aria-expanded:!bg-wash-8 aria-expanded:text-foreground";

/** [value, label, why it cannot be picked] */
export type PanelOption = readonly [string, ReactNode, (string | null)?];

export function PanelSelect({
  label,
  hint,
  badge,
  value,
  onChange,
  options,
  placeholder,
  disabled,
}: {
  label: string;
  hint?: ReactNode;
  badge?: ReactNode;
  value: string;
  onChange: (value: string) => void;
  options: readonly PanelOption[];
  placeholder?: string;
  disabled?: boolean;
}) {
  return (
    <PanelRow label={label} hint={hint} badge={badge}>
      <Select value={value} onValueChange={onChange} disabled={disabled}>
        <SelectTrigger aria-label={label} className={PANEL_SELECT}>
          <SelectValue placeholder={placeholder} />
        </SelectTrigger>
        <SelectContent align="end" className="create-menu">
          {options.map(([option, name, reason]) => (
            <SelectItem key={option} value={option} disabled={Boolean(reason)}>
              {reason ? (
                // Disabled items take no pointer events, so the reason is shown inline rather than as a tooltip.
                <span className="flex flex-col items-start gap-0.5">
                  <span>{name}</span>
                  <span className="max-w-[calc(16rem*var(--ui-space-scale,1))] whitespace-normal text-ui-11 leading-snug text-muted-foreground">
                    {reason}
                  </span>
                </span>
              ) : (
                name
              )}
            </SelectItem>
          ))}
        </SelectContent>
      </Select>
    </PanelRow>
  );
}

const STEP_BUTTON =
  "grid size-8 shrink-0 pointer-coarse:size-10 cursor-pointer place-items-center rounded-full text-muted-foreground outline-none transition-colors hover:bg-wash-10 hover:text-foreground focus-visible:ring-2 focus-visible:ring-ring disabled:pointer-events-none disabled:opacity-35";

/** How many of something. */
export function PanelCount({
  label,
  hint,
  value,
  max,
  onChange,
}: {
  label: string;
  hint?: ReactNode;
  value: number;
  max: number;
  onChange: (value: number) => void;
}) {
  // What is being typed, which may be empty for a moment.
  const [typed, setTyped] = useState<string | null>(null);
  return (
    <PanelRow label={label} hint={hint}>
      <div className="flex shrink-0 items-center rounded-full bg-wash-5">
        <button
          type="button"
          aria-label={`Fewer ${label.toLowerCase()}`}
          disabled={value <= 1}
          onClick={() => onChange(value - 1)}
          className={STEP_BUTTON}
        >
          <MinusIcon className="size-3.5" />
        </button>
        <input
          type="text"
          inputMode="numeric"
          aria-label={label}
          value={typed ?? value}
          onFocus={(event) => event.currentTarget.select()}
          onBlur={() => setTyped(null)}
          onChange={(event) => {
            const text = event.target.value.replace(/\D/g, "").slice(0, 6);
            const next = Math.min(Number(text), max);
            setTyped(next > 0 ? String(next) : "");
            if (next > 0) onChange(next);
          }}
          onKeyDown={(event) => {
            const step = { ArrowUp: 1, ArrowDown: -1 }[event.key];
            if (event.key === "Enter") event.currentTarget.blur();
            if (!step) return;
            event.preventDefault();
            setTyped(null);
            onChange(Math.min(max, Math.max(1, value + step)));
          }}
          className="h-6 w-9 rounded-md bg-transparent text-center text-ui-13 font-medium tabular-nums outline-none hover:bg-wash-8 focus:bg-wash-10"
        />
        <button
          type="button"
          aria-label={`More ${label.toLowerCase()}`}
          disabled={value >= max}
          onClick={() => onChange(value + 1)}
          className={STEP_BUTTON}
        >
          <PlusIcon className="size-3.5" />
        </button>
      </div>
    </PanelRow>
  );
}

/** Empty is random; the button inside goes back to random, or to the last seed used. */
export function PanelSeed({
  value,
  last,
  onChange,
}: {
  value: string;
  last: number | string | null;
  onChange: (value: string) => void;
}) {
  const id = useId();
  const random = value === "";
  const label = random ? `Reuse last seed (${last})` : "Random seed each run";
  return (
    <PanelRow
      label="Seed"
      hint="The same seed and settings give the same result again. Leave it empty for a new one each time."
      htmlFor={id}
    >
      <div className="relative w-[min(calc(168px*var(--ui-space-scale,1)),60%)] shrink-0">
        <Input
          id={id}
          inputMode="numeric"
          placeholder="Random"
          value={value}
          onChange={(event) => onChange(event.target.value)}
          className="h-8 pr-9 !text-ui-13 tabular-nums pointer-coarse:h-10 pointer-coarse:pr-11"
        />
        {!(random && last === null) && (
          <button
            type="button"
            aria-label={random ? "Reuse last seed" : "Random seed"}
            title={label}
            onClick={() => onChange(random ? String(last) : "")}
            className={cn(STEP_BUTTON, "absolute right-0 top-0")}
          >
            {random ? (
              <HugeiconsIcon
                icon={HistoryIcon}
                strokeWidth={1.75}
                className="size-4"
              />
            ) : (
              <Shuffle className="size-3.5" strokeWidth={1.75} />
            )}
          </button>
        )}
      </div>
    </PanelRow>
  );
}

/** Width and height, with the button that swaps them in between. */
export function SizeBoxes({
  width,
  height,
  onFlip,
}: {
  width: ReactNode;
  height: ReactNode;
  onFlip: () => void;
}) {
  return (
    <div className="flex min-w-0 items-center gap-0.5 pointer-coarse:[&>div]:h-10">
      {width}
      <button
        type="button"
        aria-label="Flip width and height"
        title="Flip width and height"
        onClick={onFlip}
        className={STEP_BUTTON}
      >
        <HugeiconsIcon
          icon={ArrowDataTransferHorizontalIcon}
          strokeWidth={1.75}
          className="size-4"
        />
      </button>
      {height}
    </div>
  );
}
