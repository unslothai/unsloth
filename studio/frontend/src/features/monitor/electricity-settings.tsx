// SPDX-License-Identifier: AGPL-3.0-only
import "./electricity.css";
import { DisclosureSummary } from "@/components/context-summary";
import { useT } from "@/i18n";
import { type ComponentProps, memo, useCallback, useMemo, useRef, useState } from "react";
import {
  type Plan,
  type Slot,
  addZone,
  canSplit,
  day,
  formatRanges,
  maskTime,
  normalizeRanges,
  parseRanges,
  preset,
  removeZone,
  splitSlot,
  valid,
} from "./electricity";
import { hhmm } from "./energy-state";
import { ArchiveCosts } from "./energy-archive-ui";
import { changePlan, removeDays, usePower } from "./energy-collector";
import { useMeterView } from "./energy-demand.ts";
import { energyButton as button, energyField as field, symbols } from "./energy-shares";

function Action(props: ComponentProps<"button">) {
  return <button type="button" className={button} {...props} />;
}

export function ElectricitySettings() {
  useMeterView();
  const t = useT();
  const source = usePower((s) => s.source);
  const awaitingView = usePower((s) => s.awaitingView);
  const error = usePower((s) => s.error);
  if (source === "checking" || awaitingView)
    return (
      <output className="block py-3 text-sm text-muted-foreground">
        {error === "import"
          ? t("electricity.importError")
          : error
            ? t("electricity.serverError")
            : t("common.loading")}
      </output>
    );
  return <ElectricityForm server={source === "server"} />;
}

function ElectricityForm({ server }: { server: boolean }) {
  const t = useT();
  const ownerOnly = usePower((s) => s.ownerOnly);
  const timezone = usePower((s) => s.timezone);
  const today = usePower((s) => s.today);
  const storageError = t(
    server ? "electricity.serverError" : "electricity.storage",
  );
  const schedule = server
    ? `${t("electricity.serverSchedule")} · ${timezone}`
    : t("electricity.schedule");
  const backupFailed = usePower((s) => s.backupFailed);
  const revision = usePower((s) => s.revision);
  const [expected, expect] = useState(revision);
  const [saving, savingNow] = useState(false);
  const current = usePower((s) => s.plan);
  const damagedPlan = usePower((s) => s.damagedPlan);
  const err = usePower((s) => s.error);
  const [p, setPlan] = useState<Plan>(current);
  // Keep the focused input mounted while editing a time or a price. These
  // identities belong to the editor only and never enter a saved plan.
  const [zoneIds, setZoneIds] = useState(() => current.rates.map((_, i) => i));
  const [slotIds, setSlotIds] = useState(() => current.slots.map((_, i) => i));
  const nextId = useRef(Math.max(current.rates.length, current.slots.length));
  function set(next: Plan, removedZone?: number) {
    if (removedZone !== undefined) {
      setZoneIds(zoneIds.filter((_, i) => i !== removedZone));
    } else if (p.rates.length !== next.rates.length) {
      setZoneIds(next.rates.map((_, i) => zoneIds[i] ?? nextId.current++));
    }
    if (p.slots.length !== next.slots.length) {
      // Splitting and deleting intervals preserve unaffected slot objects.
      const ids = new Map(p.slots.map((slot, i) => [slot, slotIds[i]]));
      setSlotIds(next.slots.map((slot) => ids.get(slot) ?? nextId.current++));
    }
    setPlan(next);
  }
  const [note, show] = useState("");
  const [range, setRange] = useState(() => {
    const date = today ?? day(Date.now());
    return { from: date, to: date };
  });
  const { from, to } = range;
  const [pending, ask] = useState<string | null>(null);
  const editSlot = useCallback((i: number, change: SlotChange) => {
    if (change === "split") {
      const id = nextId.current++;
      setSlotIds((ids) => [...ids.slice(0, i + 1), id, ...ids.slice(i + 1)]);
    } else if (change === "remove") {
      setSlotIds((ids) => ids.filter((_, j) => j !== i));
    }
    setPlan((plan) => {
      if (change === "split") return { ...plan, slots: splitSlot(plan, i, plan.slots[i].zone) };
      const slots = plan.slots.slice();
      if (change === "remove") slots.splice(i, 1);
      else slots[i] = { ...slots[i], ...change };
      return { ...plan, slots };
    });
    show("");
    ask(null);
  }, []);
  function patch(value: Partial<Plan>, removedZone?: number) {
    set({ ...p, ...value }, removedZone);
    show("");
    ask(null);
  }
  const beforeRanges = useRef<Plan>(current);
  const [ranges, setRanges] = useState<string[] | null>(null);
  const parsed = useMemo(() => ranges ? parseRanges(ranges) : null, [ranges]);
  const effective = parsed?.slots ? { ...p, slots: parsed.slots } : p;
  const ok = !parsed?.error && valid(effective);
  const rangeError =
    parsed?.error === "format"
      ? `${t("electricity.zone")} ${(parsed.zone ?? 0) + 1} · ${t("electricity.format")}`
      : parsed?.error
        ? `${t(
            parsed.error === "gap" ? "electricity.gap" : "electricity.overlap",
          )} · ${parsed.time}`
        : "";
  function editRange(i: number, value: string) {
    setRanges((old) => old?.map((row, j) => (j === i ? value : row)) ?? null);
    show("");
    ask(null);
  }
  const stale = expected !== revision;
  function refresh(keep: boolean) {
    if (!keep) {
      set(current);
      setRanges(null);
    }
    expect(revision);
    ask(null);
    show("");
  }
  async function save(remove = false) {
    savingNow(true);
    try {
      if (stale) throw Error("revision");
      if (remove) {
        await removeDays(
          pending === "all" ? "0000-01-01" : from,
          pending === "all" ? "9999-12-31" : to,
          expected,
        );
        ask(null);
      } else {
        await changePlan(effective, expected);
        set(effective);
        beforeRanges.current = effective;
      }
      expect(usePower.getState().revision);
      show(t(remove ? "electricity.deleted" : "electricity.saved"));
    } catch (e) {
      const error = e instanceof Error ? e.message : "";
      show(error === "revision" ? t("electricity.changed")
        : error === "currency" ? t("electricity.exchange")
        : error === "invalid" ? t("electricity.invalid") : storageError);
    } finally {
      savingNow(false);
    }
  }
  return (
    <fieldset
      disabled={saving}
      className="energy-form min-w-0 space-y-3 py-3 text-sm"
    >
      {damagedPlan && <p role="alert">{t("electricity.paused")} · {t("electricity.invalid")}</p>}
      {ownerOnly ? (
        <p>{t("electricity.ownerOnly")}</p>
      ) : (
        <>
          <label className="flex items-center gap-2">
            <input
              type="checkbox"
              checked={p.enabled}
              onChange={(e) => patch({ enabled: e.target.checked })}
            />
            {t(server ? "electricity.serverTrack" : "electricity.track")}
          </label>
          <p className="energy-track-hint text-xs text-muted-foreground">
            {t(server ? "electricity.serverHint" : "electricity.hint")}
          </p>
          <div className="energy-meter grid items-end gap-3">
            <label className="grid min-w-0 gap-1">
              {t("electricity.meter")}
              <select
                className={`${field} w-full`}
                value={p.mode}
                onChange={(e) =>
                  patch({ mode: e.target.value as Plan["mode"] })
                }
              >
                <option value="both">CPU + GPU</option>
                <option value="gpu">GPU</option>
                <option value="cpu">CPU</option>
              </select>
            </label>
            <label className="grid min-w-0 gap-1">
              {t("electricity.currency")}
              <input
                className={`${field} w-full`}
                value={p.currency}
                maxLength={3}
                list="currency-options"
                onChange={(e) =>
                  patch({ currency: e.target.value.toUpperCase() })
                }
              />
              <datalist id="currency-options">
                {Object.keys(symbols).map((c) => (
                  <option key={c}>{c}</option>
                ))}
              </datalist>
            </label>
            {(["extra", "efficiency"] as const).map((key) => (
              <label key={key} className="grid min-w-0 gap-1">
                {t(key === "extra" ? "electricity.extra" : "electricity.eff")}
                <input
                  type="number"
                  min={key === "extra" ? 0 : 1}
                  max={key === "extra" ? undefined : 100}
                  className={`${field} w-full`}
                  value={Number.isFinite(p[key]) ? p[key] : ""}
                  onChange={(e) => patch({ [key]: e.target.valueAsNumber })}
                />
              </label>
            ))}
          </div>
          <div className="energy-presets flex flex-wrap items-center gap-2">
            <strong>
              {t("electricity.zones")} ({p.rates.length})
            </strong>
            {[1, 2, 3].map((n) => (
              <button
                type="button"
                key={n}
                disabled={!!ranges}
                aria-label={`${t("electricity.zones")} · ${n}`}
                className={`${button} min-w-9`}
                onClick={() =>
                  patch({
                    rates: Array.from(
                      { length: n },
                      (_, i) => p.rates[i] ?? "",
                    ),
                    slots: preset(n),
                  })
                }
              >
                {n}
              </button>
            ))}
            <Action
              disabled={
                ranges ? ranges.length >= 1440 : p.slots.length >= 1440 || !ok
              }
              onClick={() => {
                if (!ranges) return patch(addZone(p));
                setRanges([...ranges, ""]);
                patch({ rates: [...p.rates, ""] });
              }}
            >
              + {t("electricity.zone")}
            </Action>
            <Action onClick={() => patch({ rates: p.rates.map(() => "") })}>{t("electricity.clear")}</Action>
          </div>
          <p className="text-xs text-muted-foreground">
            {t("electricity.prices")}
          </p>
          <div className="energy-prices grid gap-x-3 gap-y-2">
            {p.rates.map((r, i) => (
              <div key={zoneIds[i]} className="flex items-center gap-2">
                <label className="energy-rate flex min-w-0 flex-1 items-center gap-2">
                  <span className="min-w-[7ch] shrink-0 whitespace-nowrap tabular-nums">
                    {t("electricity.zone")} {i + 1}
                  </span>
                  <input
                    className={`${field} w-full`}
                    inputMode="decimal"
                    placeholder={`${p.currency} / kWh`}
                    value={r}
                    onChange={(e) =>
                      patch({
                        rates: p.rates.map((x, j) =>
                          i === j ? e.target.value : x,
                        ),
                      })
                    }
                  />
                </label>
                {p.rates.length > 1 && (
                  <button
                    type="button"
                    aria-label={`${t("electricity.remove")} · ${t("electricity.zone")} ${i + 1}`}
                    className={`${button} w-8 shrink-0`}
                    onClick={() => {
                      if (ranges) setRanges(ranges.filter((_, j) => j !== i));
                      patch(removeZone(p, i), i);
                    }}
                  >
                    ×
                  </button>
                )}
              </div>
            ))}
          </div>
          <strong className="mb-2 block [overflow-wrap:anywhere]">
            {schedule} (HH:MM)
          </strong>
          <div className="flex flex-wrap gap-2">
            <Action
              aria-pressed={!ranges}
              disabled={!!ranges && !parsed?.slots}
              onClick={() => {
                if (parsed?.slots) patch({ slots: parsed.slots });
                setRanges(null);
              }}
            >
              {t("electricity.timeline")}
            </Action>
            <Action
              aria-pressed={!!ranges}
              onClick={() => {
                if (!ranges) {
                  beforeRanges.current = p;
                  setRanges(formatRanges(p.slots, p.rates.length));
                }
              }}
            >
              {t("electricity.byZone")}
            </Action>
            {ranges && !parsed?.slots && (
              <Action
                onClick={() => {
                  const { rates, slots } = beforeRanges.current;
                  patch({ rates, slots });
                  setRanges(null);
                }}
              >
                {t("electricity.cancel")}
              </Action>
            )}
          </div>
          {ranges ? (
            <div className="energy-ranges grid min-w-0 gap-2">
              <p dir="ltr" className="text-xs text-muted-foreground">
                07:00–10:00; 17:00–21:00 · 23:00–07:00
              </p>
              {ranges.map((line, i) => (
                <label key={zoneIds[i]} className="grid min-w-0 gap-1">
                  {t("electricity.zone")} {i + 1}
                  <textarea
                    rows={2}
                    dir="ltr"
                    spellCheck={false}
                    aria-invalid={parsed?.zone === i}
                    placeholder="07:00–10:00; 17:00–21:00"
                    className={`${field} h-auto w-full resize-y py-2 tabular-nums`}
                    value={line}
                    onChange={(event) =>
                      editRange(i, event.currentTarget.value)
                    }
                    onBlur={() => {
                      const formatted = normalizeRanges(line);
                      if (line !== formatted) editRange(i, formatted);
                    }}
                  />
                </label>
              ))}
              {!rangeError && (
                <output className="block text-xs text-muted-foreground">
                  ✓ 00:00–24:00
                </output>
              )}
            </div>
          ) : (
            <>
              <p className="text-xs text-muted-foreground">
                {t("electricity.steps")}
              </p>
              <div className="energy-schedule">
                <div className="energy-grid grid items-center gap-x-2 gap-y-1.5 tabular-nums">
                  <div className="energy-head col-span-full grid grid-cols-subgrid text-xs text-muted-foreground">
                    <span>{t("electricity.from")}</span>
                    <span>{t("electricity.until")}</span>
                    <span>{t("electricity.zone")}</span>
                  </div>
                  {p.slots.map((slot, i) => (
                    <ScheduleRow
                      key={slotIds[i]}
                      i={i}
                      slot={slot}
                      previous={p.slots[i - 1]?.start}
                      until={p.slots[i + 1]?.start ?? "24:00"}
                      split={canSplit(p, i)}
                      schedule={schedule}
                      zones={zoneIds}
                      edit={editSlot}
                    />
                  ))}
                </div>
              </div>
            </>
          )}
          {!ok && <p role="alert">{rangeError || t("electricity.invalid")}</p>}
          {server && p.currency !== current.currency && (
            <output className="block text-xs text-muted-foreground">
              {t("electricity.archiveNotice")}
            </output>
          )}
          <button
            type="button"
            className="rounded-md bg-primary px-4 py-2 text-primary-foreground disabled:opacity-40"
            disabled={!ok || stale}
            onClick={() => save()}
          >
            {t("electricity.save")}
          </button>
        </>
      )}
      <ArchiveCosts onDeleted={() => show(t("electricity.deleted"))} />
      <details>
        <DisclosureSummary>{t("electricity.delete")}</DisclosureSummary>
        {server && (
          <p className="mt-2 text-xs text-muted-foreground">
            {t("electricity.archiveKeep")}
          </p>
        )}
        <div className="energy-delete mt-2 flex flex-wrap items-center gap-2">
          {(["from", "to"] as const).map((key) => (
            <label key={key}>
              {t(key === "from" ? "electricity.from" : "electricity.until")}{" "}
              <input
                type="date"
                className={field}
                value={range[key]}
                onChange={(e) => {
                  setRange({ ...range, [key]: e.target.value });
                  ask(null);
                }}
              />
            </label>
          ))}
          <Action
            disabled={damagedPlan || !from || !to || from > to}
            onClick={() => ask("dates")}
          >
            {t("electricity.range")}
          </Action>
          <Action disabled={damagedPlan} onClick={() => ask("all")}>
            {t("electricity.reset")}
          </Action>
        </div>
        {pending && (
          <div role="alert" className="mt-2 space-x-2">
            {t("electricity.confirm")}{" "}
            {pending === "all" ? t("electricity.all") : `${from} – ${to}`}{" "}
            <Action onClick={() => ask(null)}>{t("electricity.cancel")}</Action>
            <Action onClick={() => save(true)}>{t("electricity.delete")}</Action>
          </div>
        )}
      </details>
      {stale && (
        <div className="flex flex-wrap items-center gap-2" role="alert">
          <span>{t("electricity.changed")}</span>
          <Action onClick={() => refresh(false)}>{t("electricity.reload")}</Action>
          <Action onClick={() => refresh(true)}>{t("electricity.keep")}</Action>
        </div>
      )}
      <output className="block">
        {err ? storageError : backupFailed ? t("electricity.backup") : note}
      </output>
    </fieldset>
  );
}

type SlotChange = Partial<Slot> | "split" | "remove";

// Keep the input node and caret stable. Only the edited interval and its
// immediate neighbours depend on the changed time.
const ScheduleRow = memo(function ScheduleRow({
  i, slot, previous = "", until, split, schedule, zones, edit,
}: {
  i: number;
  slot: Slot;
  previous?: string;
  until: string;
  split: boolean;
  schedule: string;
  zones: number[];
  edit: (i: number, change: SlotChange) => void;
}) {
  const t = useT();
  const shortTime = useRef(false);
  const setTime = (start: string) => edit(i, { start });
  const inputClass = `${field} w-full`;
  const zoneField = {
    "aria-label": `${t("electricity.zone")} ${i + 1}`,
    className: inputClass,
  };
  return (
    <div className="energy-row col-span-full grid grid-cols-subgrid items-center">
      <input
        aria-label={`${t("electricity.from")} ${i + 1}`}
        type="text"
        dir="ltr"
        inputMode="numeric"
        autoComplete="off"
        placeholder="HH:MM"
        aria-invalid={i > 0 && (!hhmm.test(slot.start) || slot.start <= previous)}
        className={inputClass}
        disabled={!i}
        value={slot.start}
        onChange={({ currentTarget: input }) => {
          const raw = input.value;
          if (raw.replace(/\D/g, "").length > 4) return;
          shortTime.current = /^\d{3}$/.test(raw);
          const { value, caret } = maskTime(raw, input.selectionStart ?? raw.length);
          setTime(value);
          queueMicrotask(() => {
            if (input === document.activeElement && input.value === value)
              input.setSelectionRange(caret, caret);
          });
        }}
        onKeyDown={({ currentTarget: input, key }) => {
          const pos = input.selectionStart;
          if (pos !== input.selectionEnd || slot.start[2] !== ":") return;
          if (pos === 3 && key === "Backspace") input.setSelectionRange(1, 3);
          if (pos === 2 && key === "Delete") input.setSelectionRange(2, 4);
        }}
        onPaste={(e) => {
          const raw = e.clipboardData.getData("text").trim();
          const { selectionStart, selectionEnd } = e.currentTarget;
          if (selectionStart !== 0 || selectionEnd !== slot.start.length || !/^\d{1,2}:?\d{2}$/.test(raw)) return;
          e.preventDefault();
          shortTime.current = false;
          setTime(maskTime(raw, raw.length, true).value);
        }}
        onBlur={() => {
          const raw = shortTime.current ? slot.start.replace(":", "") : slot.start;
          shortTime.current = false;
          const { value } = maskTime(raw, raw.length, true);
          if (value !== slot.start) setTime(value);
        }}
      />
      <span>{until}</span>
      {zones.length > 32 ? (
        <input
          {...zoneField}
          type="number"
          min={1}
          max={zones.length}
          value={slot.zone >= 0 ? slot.zone + 1 : ""}
          onChange={(e) => edit(i, { zone: Number(e.target.value) - 1 })}
        />
      ) : (
        <select
          {...zoneField}
          value={slot.zone}
          onChange={(e) => edit(i, { zone: Number(e.target.value) })}
        >
          {zones.map((id, j) => (
            <option key={id} value={j}>
              {t("electricity.zone")} {j + 1}
            </option>
          ))}
        </select>
      )}
      <Action disabled={!split} onClick={() => edit(i, "split")}>
        {t("electricity.split")}
      </Action>
      {i > 0 && (
        <Action
          aria-label={`${t("electricity.remove")} · ${schedule} ${i + 1}`}
          onClick={() => edit(i, "remove")}
        >
          ×
        </Action>
      )}
    </div>
  );
});
