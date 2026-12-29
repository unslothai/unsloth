// SPDX-License-Identifier: AGPL-3.0-only
import "./electricity.css";
import { DisclosureSummary } from "@/components/context-summary";
import { useT } from "@/i18n";
import { useRef, useState } from "react";
import {
  type Plan,
  addZone,
  canSplit,
  day,
  formatRanges,
  maskTime,
  meterKey,
  normalizeRanges,
  parseRanges,
  preset,
  price,
  removeZone,
  report,
  sensorEnergy,
  splitSlot,
  total,
  valid,
  watts,
} from "./electricity";
import { ArchiveCosts } from "./energy-archive-ui";
import { changePlan, removeDays, usePower } from "./energy-collector";
import { useMeterView } from "./energy-demand.ts";
import { EnergyHealth } from "./energy-health-ui";
import { UserActivity, amount, energy, fmt, symbols } from "./energy-shares";

const field =
  "min-w-0 rounded-md border bg-background px-2 py-1.5 text-sm text-foreground";
const button = `${field} hover:bg-muted disabled:opacity-40`;
function Line({ label, value }: { label: string; value: string }) {
  return (
    <div className="flex items-baseline justify-between gap-2">
      <span className="text-muted-foreground">{label}</span>
      <strong className="max-w-1/2 min-w-0 shrink-0 text-right font-medium tabular-nums [overflow-wrap:anywhere]">
        {value}
      </strong>
    </div>
  );
}
export function EnergyCard({ compact = false }: { compact?: boolean }) {
  useMeterView();
  const t = useT();
  const s = usePower();
  const p = s.plan;
  const [selection, setPeriod] = useState<string>();
  const period =
    selection ?? (!p.enabled || s.ownerOnly ? "All time" : "Session");
  const open = async () => {
    const { useSettingsDialogStore } = await import("@/features/settings");
    useSettingsDialogStore.getState().openDialog("resources");
  };
  const [mountedAt] = useState(Date.now);
  const now = s.observedAt ?? mountedAt;
  const server = s.source === "server";
  if (s.awaitingView)
    return compact ? null : (
      <output className="block py-3 text-sm text-muted-foreground">
        {s.error ? t("electricity.serverError") : t("common.loading")}
      </output>
    );
  if (compact && (s.ownerOnly || !p.enabled)) return null;
  const history =
    !p.enabled &&
    (s.totals?.["All time"] ?? total(s.history, "All time", s.session, now));
  if (
    !p.enabled &&
    !(history && (history.seconds || history.missing || history.tokens))
  )
    return (
      <div className="flex h-full flex-wrap items-center justify-between gap-3 rounded-2xl bg-card p-5 text-sm @max-5xl/monitor:p-3 @max-5xl/monitor:text-ui-12">
        <div>
          <strong>{t("electricity.title")}</strong>
          <p className="text-muted-foreground">
            {s.error === "import"
              ? t("electricity.importError")
              : s.error
                ? t(
                    s.source === "legacy"
                      ? "electricity.storage"
                      : "electricity.serverError",
                  )
                : s.source === "checking"
                  ? t("common.loading")
                  : s.ownerOnly
                    ? t("electricity.ownerOnly")
                    : t(
                        server
                          ? "electricity.serverTrack"
                          : "electricity.track",
                      )}
          </p>
        </div>
        {(!s.ownerOnly || !!s.archives?.length) && (
          <button type="button" className={button} onClick={open}>
            {t(s.ownerOnly ? "electricity.archives" : "electricity.setup")}
          </button>
        )}
        {s.health &&
          (s.health.unclean || s.health.savedAt !== null ||
            !!s.totals?.["All time"].missing ||
            !!s.totals?.["All time"].seconds) && <EnergyHealth />}
        {s.host && <UserActivity host={s.host} />}
      </div>
    );
  const waiting = period === "Generation" && s.waiting;
  const { sum, genCost, tokenPrice, estimatedReply } = report(
    s.totals?.[period] ?? total(s.history, period, s.session, now),
    period,
    s.busy,
    s.history.pending,
    waiting,
  );
  const cpu = sensorEnergy(sum, "cpu");
  const gpu = sensorEnergy(sum, "gpu");
  const w =
    s.sample && (server || now - s.sample.t < 15000)
      ? watts(p, s.sample)
      : null;
  const rate = server ? (s.rate ?? null) : price(p, now);
  const money = (n: number | null) => amount(n, p.currency);
  const current = w == null ? "—" : `${w.toFixed(1)} W`;
  const cost = sum.seconds ? amount(sum.cost, p.currency, sum.estimated) : "—";
  const live = p.enabled && !s.ownerOnly;
  const warnings = [
    sum.missing > 0 && t("electricity.missing"),
    (sum.estimated || estimatedReply) && t("electricity.estimated"),
    sum.unpriced > 0 && t("electricity.unpriced"),
    (sum.partialTokens || sum.incomplete || s.history.legacy) &&
      t("electricity.tokenGap"),
  ]
    .filter(Boolean)
    .join(" · ");
  const partial = sum.unpriced > 0 || sum.missing > 0;
  const hourly = money(w != null && rate != null ? (w * rate) / 1000 : null);
  const message = s.error
    ? t(server ? "electricity.serverError" : "electricity.storage")
    : s.ownerOnly
      ? t("electricity.ownerOnly")
      : !p.enabled
        ? t("electricity.paused")
        : s.backupFailed
          ? t("electricity.backup")
          : s.tracking
            ? !s.sample || waiting
              ? t("electricity.waiting")
              : w == null
                ? t("electricity.sensor")
                : rate == null
                  ? t("electricity.setup")
                  : ""
            : t("electricity.other");
  const lines = (
    <>
      {live && <Line label={t("electricity.power")} value={current} />}
      <Line
        label={t("electricity.energy")}
        value={sum.seconds ? energy(sum.kwh) : "—"}
      />
      <Line
        label={t("electricity.cost") + (partial ? "*" : "")}
        value={sum.cost === 0 && sum.unpriced > 0 ? "—" : cost}
      />
      {live && <Line label={t("electricity.hour")} value={hourly} />}
    </>
  );
  if (compact)
    return (
      <section className="space-y-1 border-t pt-2 text-ui-12">
        <button
          className="font-semibold hover:underline"
          onClick={open}
          type="button"
        >
          {t("electricity.title")} · {t("electricity.session")}
        </button>
        {lines}
        {message && <p className="text-muted-foreground">{message}</p>}
        {warnings && (
          <p>
            {partial && "* "}
            {warnings}
          </p>
        )}
      </section>
    );
  return (
    <section
      className="h-full space-y-3 rounded-2xl bg-card p-5 text-sm text-foreground @max-5xl/monitor:p-3 @max-5xl/monitor:text-ui-12"
      aria-label={t("electricity.title")}
    >
      <div className="flex flex-wrap items-center justify-between gap-2">
        <button
          type="button"
          className="font-semibold hover:underline"
          onClick={open}
        >
          {t("electricity.title")} ↗
        </button>
        <select
          aria-label={t("electricity.period")}
          className={field}
          value={period}
          onChange={(e) => setPeriod(e.target.value)}
        >
          {["Session", "Generation", "Today", "Month", "All time"].map((k) => (
            <option key={k} value={k}>
              {t(
                (
                  {
                    Generation: "electricity.generation",
                    Month: "electricity.month",
                    Session: "electricity.session",
                    Today: "electricity.today",
                    "All time": "electricity.all",
                  } as const
                )[
                  k as "Session" | "Generation" | "Month" | "Today" | "All time"
                ],
              )}
            </option>
          ))}
        </select>
      </div>
      <div className="grid gap-5 @max-5xl/monitor:gap-3 @2xl/page:grid-cols-2 @5xl/page:grid-cols-3">
        <div className="space-y-1">{lines}</div>
        <div className="space-y-1">
          <Line
            label={`${t("electricity.energy")} · CPU`}
            value={cpu != null ? energy(cpu) : "—"}
          />
          <Line
            label={`${t("electricity.energy")} · GPU`}
            value={gpu != null ? energy(gpu) : "—"}
          />
          {live && (
            <Line
              label={`${t("electricity.rate")} / kWh`}
              value={money(rate)}
            />
          )}
          <Line
            label={t("electricity.time")}
            value={waiting ? "—" : `${fmt(sum.seconds / 3600)} h`}
          />
        </div>
        <div className="space-y-1">
          <Line
            label={t("electricity.tokens")}
            value={waiting ? "—" : sum.tokens.toLocaleString()}
          />
          <Line
            label={t("electricity.genCost")}
            value={amount(genCost, p.currency, estimatedReply)}
          />
          <Line
            label={`${t("electricity.cost")} / 1 000 · ${t("electricity.tokens")}`}
            value={amount(tokenPrice, p.currency, estimatedReply)}
          />
          <Line
            label={t("electricity.meter")}
            value={
              sum.meter && sum.meter !== meterKey(p)
                ? t("electricity.mixed")
                : p.mode === "both"
                  ? "CPU + GPU"
                  : p.mode.toUpperCase()
            }
          />
        </div>
      </div>
      <p className="text-xs text-muted-foreground">
        {message}{" "}
        {warnings && (
          <>
            {partial && "* "}
            {warnings} ·{" "}
          </>
        )}
        {server && !s.ownerOnly && <>{t("electricity.personal")} </>}
        {t("electricity.info")}
      </p>
      {s.health && <EnergyHealth />}
      {s.host && <UserActivity host={s.host} />}
    </section>
  );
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
  const [from, start] = useState(() => today ?? day(Date.now()));
  const [to, end] = useState(() => today ?? day(Date.now()));
  const [pending, ask] = useState<string | null>(null);
  function setTime(i: number, start: string) {
    patch({
      slots: p.slots.map((slot, j) => (i === j ? { ...slot, start } : slot)),
    });
  }
  function patch(value: Partial<Plan>, removedZone?: number) {
    set({ ...p, ...value }, removedZone);
    show("");
    ask(null);
  }
  const beforeRanges = useRef<Plan>(current);
  const shortTime = useRef<HTMLInputElement | null>(null);
  const [ranges, setRanges] = useState<string[] | null>(null);
  const parsed = ranges ? parseRanges(ranges) : null;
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
  async function apply() {
    savingNow(true);
    try {
      await changePlan(effective, expected);
      set(effective);
      beforeRanges.current = effective;
      expect(usePower.getState().revision);
      show(t("electricity.saved"));
    } catch (e) {
      show(
        e instanceof Error && e.message === "revision"
          ? t("electricity.changed")
          : e instanceof Error && e.message === "currency"
            ? t("electricity.exchange")
            : e instanceof Error && e.message === "invalid"
              ? t("electricity.invalid")
              : storageError,
      );
    } finally {
      savingNow(false);
    }
  }
  async function clear() {
    savingNow(true);
    try {
      if (stale) throw Error("revision");
      await removeDays(
        pending === "all" ? "0000-01-01" : from,
        pending === "all" ? "9999-12-31" : to,
        expected,
      );
      expect(usePower.getState().revision);
      ask(null);
      show(t("electricity.deleted"));
    } catch (e) {
      show(
        e instanceof Error && e.message === "revision"
          ? t("electricity.changed")
          : e instanceof Error && e.message === "currency"
            ? t("electricity.exchange")
            : e instanceof Error && e.message === "invalid"
              ? t("electricity.invalid")
              : storageError,
      );
    } finally {
      savingNow(false);
    }
  }
  return (
    <fieldset
      disabled={saving}
      className="energy-form min-w-0 space-y-3 py-3 text-sm"
    >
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
            <label className="grid min-w-0 gap-1">
              {t("electricity.extra")}
              <input
                type="number"
                min="0"
                className={`${field} w-full`}
                value={Number.isFinite(p.extra) ? p.extra : ""}
                onChange={(e) => patch({ extra: e.target.valueAsNumber })}
              />
            </label>
            <label className="grid min-w-0 gap-1">
              {t("electricity.eff")}
              <input
                type="number"
                min="1"
                max="100"
                className={`${field} w-full`}
                value={Number.isFinite(p.efficiency) ? p.efficiency : ""}
                onChange={(e) => patch({ efficiency: e.target.valueAsNumber })}
              />
            </label>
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
            <button
              type="button"
              className={button}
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
            </button>
            <button
              type="button"
              className={button}
              onClick={() => patch({ rates: p.rates.map(() => "") })}
            >
              {t("electricity.clear")}
            </button>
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
            <button
              type="button"
              className={button}
              aria-pressed={!ranges}
              disabled={!!ranges && !parsed?.slots}
              onClick={() => {
                if (parsed?.slots) patch({ slots: parsed.slots });
                setRanges(null);
              }}
            >
              {t("electricity.timeline")}
            </button>
            <button
              type="button"
              className={button}
              aria-pressed={!!ranges}
              onClick={() => {
                if (!ranges) {
                  beforeRanges.current = p;
                  setRanges(formatRanges(p.slots, p.rates.length));
                }
              }}
            >
              {t("electricity.byZone")}
            </button>
            {ranges && !parsed?.slots && (
              <button
                type="button"
                className={button}
                onClick={() => {
                  const { rates, slots } = beforeRanges.current;
                  patch({ rates, slots });
                  setRanges(null);
                }}
              >
                {t("electricity.cancel")}
              </button>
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
                    <div
                      key={slotIds[i]}
                      className="energy-row col-span-full grid grid-cols-subgrid items-center"
                    >
                      <input
                        aria-label={`${t("electricity.from")} ${i + 1}`}
                        type="text"
                        dir="ltr"
                        inputMode="numeric"
                        autoComplete="off"
                        placeholder="HH:MM"
                        aria-invalid={
                          i > 0 &&
                          (!/^([01]\d|2[0-3]):[0-5]\d$/.test(slot.start) ||
                            slot.start <= p.slots[i - 1].start)
                        }
                        className={`${field} w-full`}
                        disabled={!i}
                        value={slot.start}
                        onChange={(e) => {
                          const input = e.currentTarget;
                          const raw = input.value;
                          const pos = input.selectionStart ?? raw.length;
                          const result = maskTime(raw, pos);
                          if (raw.replace(/\D/g, "").length > 4) return;
                          shortTime.current = /^\d{3}$/.test(raw)
                            ? input
                            : null;
                          setTime(i, result.value);
                          queueMicrotask(() => {
                            if (
                              input === document.activeElement &&
                              input.value === result.value
                            )
                              input.setSelectionRange(
                                result.caret,
                                result.caret,
                              );
                          });
                        }}
                        onKeyDown={(e) => {
                          const input = e.currentTarget;
                          const pos = input.selectionStart;
                          if (
                            pos !== input.selectionEnd ||
                            slot.start[2] !== ":"
                          )
                            return;
                          if (pos === 3 && e.key === "Backspace")
                            input.setSelectionRange(1, 3);
                          if (pos === 2 && e.key === "Delete")
                            input.setSelectionRange(2, 4);
                        }}
                        onPaste={(e) => {
                          const raw = e.clipboardData.getData("text").trim();
                          if (
                            e.currentTarget.selectionStart === 0 &&
                            e.currentTarget.selectionEnd ===
                              slot.start.length &&
                            /^\d{1,2}:?\d{2}$/.test(raw)
                          ) {
                            e.preventDefault();
                            setTime(i, maskTime(raw, raw.length, true).value);
                          }
                        }}
                        onBlur={(e) => {
                          const raw =
                            shortTime.current === e.currentTarget
                              ? slot.start.replace(":", "")
                              : slot.start;
                          shortTime.current = null;
                          const { value } = maskTime(raw, raw.length, true);
                          if (value !== slot.start) setTime(i, value);
                        }}
                      />
                      <span>{p.slots[i + 1]?.start ?? "24:00"}</span>
                      {p.rates.length > 32 ? (
                        <input
                          aria-label={`${t("electricity.zone")} ${i + 1}`}
                          type="number"
                          min={1}
                          max={p.rates.length}
                          className={`${field} w-full`}
                          value={slot.zone >= 0 ? slot.zone + 1 : ""}
                          onChange={(e) =>
                            patch({
                              slots: p.slots.map((s, j) =>
                                j === i
                                  ? { ...s, zone: Number(e.target.value) - 1 }
                                  : s,
                              ),
                            })
                          }
                        />
                      ) : (
                        <select
                          aria-label={`${t("electricity.zone")} ${i + 1}`}
                          className={`${field} w-full`}
                          value={slot.zone}
                          onChange={(e) =>
                            patch({
                              slots: p.slots.map((s, j) =>
                                j === i
                                  ? { ...s, zone: Number(e.target.value) }
                                  : s,
                              ),
                            })
                          }
                        >
                          {zoneIds.map((id, j) => (
                            <option key={id} value={j}>
                              {t("electricity.zone")} {j + 1}
                            </option>
                          ))}
                        </select>
                      )}
                      <button
                        type="button"
                        className={button}
                        disabled={!canSplit(p, i)}
                        onClick={() =>
                          patch({ slots: splitSlot(p, i, slot.zone) })
                        }
                      >
                        {t("electricity.split")}
                      </button>
                      {i > 0 && (
                        <button
                          type="button"
                          className={button}
                          aria-label={`${t("electricity.remove")} · ${schedule} ${i + 1}`}
                          onClick={() =>
                            patch({ slots: p.slots.filter((_, j) => i !== j) })
                          }
                        >
                          ×
                        </button>
                      )}
                    </div>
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
            onClick={apply}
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
          <label>
            {t("electricity.from")}{" "}
            <input
              type="date"
              className={field}
              value={from}
              onChange={(e) => {
                start(e.target.value);
                ask(null);
              }}
            />
          </label>
          <label>
            {t("electricity.until")}{" "}
            <input
              type="date"
              className={field}
              value={to}
              onChange={(e) => {
                end(e.target.value);
                ask(null);
              }}
            />
          </label>
          <button
            type="button"
            className={button}
            disabled={!from || !to || from > to}
            onClick={() => ask("dates")}
          >
            {t("electricity.range")}
          </button>
          <button type="button" className={button} onClick={() => ask("all")}>
            {t("electricity.reset")}
          </button>
        </div>
        {pending && (
          <div role="alert" className="mt-2 space-x-2">
            {t("electricity.confirm")}{" "}
            {pending === "all" ? t("electricity.all") : `${from} – ${to}`}{" "}
            <button type="button" className={button} onClick={() => ask(null)}>
              {t("electricity.cancel")}
            </button>
            <button type="button" className={button} onClick={clear}>
              {t("electricity.delete")}
            </button>
          </div>
        )}
      </details>
      {stale && (
        <div className="flex flex-wrap items-center gap-2" role="alert">
          <span>{t("electricity.changed")}</span>
          <button
            type="button"
            className={button}
            onClick={() => refresh(false)}
          >
            {t("electricity.reload")}
          </button>
          <button
            type="button"
            className={button}
            onClick={() => refresh(true)}
          >
            {t("electricity.keep")}
          </button>
        </div>
      )}
      <output className="block">
        {err ? storageError : backupFailed ? t("electricity.backup") : note}
      </output>
    </fieldset>
  );
}
