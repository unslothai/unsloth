// SPDX-License-Identifier: AGPL-3.0-only
import "./electricity.css";
import { useT } from "@/i18n";
import { useState } from "react";
import { useSettingsDialogStore } from "@/features/settings/stores/settings-dialog-store";
import { usePower, changePlan, removeDays } from "./energy-collector";
import {
  type Plan,
  meterKey,
  total,
  day,
  watts,
  price,
  valid,
  preset,
  addZone,
  removeZone,
  splitSlot,
  canSplit,
  perThousand,
} from "./electricity";

const field =
  "min-w-0 rounded-md border bg-background px-2 py-1.5 text-sm text-foreground";
const button = field + " hover:bg-muted disabled:opacity-40";
const fmt = (x: number) =>
  x.toLocaleString(undefined, {
    maximumFractionDigits: 5,
    minimumFractionDigits: 2,
  });
const symbols: Record<string, string> = {
  RUB: "₽",
  USD: "$",
  EUR: "€",
  UAH: "₴",
  GBP: "£",
  CNY: "¥",
};
const amount = (n: number | null, c: string) =>
  n == null ? "—" : fmt(n) + " " + (symbols[c] ?? c);
const energy = (k: number) => (k < 1 ? fmt(k * 1000) + " Wh" : fmt(k) + " kWh");
function Line({ label, value }: { label: string; value: string }) {
  return (
    <div className="flex items-baseline justify-between gap-2">
      <span className="text-muted-foreground">{label}</span>
      <strong className="min-w-0 text-right font-medium tabular-nums [overflow-wrap:anywhere]">
        {value}
      </strong>
    </div>
  );
}
export function EnergyCard({ compact = false }: { compact?: boolean }) {
  const t = useT();
  const s = usePower(),
    p = s.plan;
  const [period, setPeriod] = useState("Session");
  const open = () => useSettingsDialogStore.getState().openDialog("resources");
  if (!p.enabled)
    return compact ? null : (
      <div className="flex h-full flex-wrap items-center justify-between gap-3 rounded-2xl bg-card p-5 text-sm">
        <div>
          <strong>{t("electricity.title")}</strong>
          <p className="text-muted-foreground">{t("electricity.track")}</p>
        </div>
        <button type="button" className={button} onClick={open}>
          {t("electricity.setup")}
        </button>
      </div>
    );
  const now = Date.now(),
    sum = total(s.history, period, s.session, now);
  const w = s.sample && now - s.sample.t < 15000 ? watts(p, s.sample) : null,
    rate = price(p, now);
  const money = (n: number | null) => amount(n, p.currency);
  const current = w == null ? "—" : w.toFixed(1) + " W";
  const cost = sum.seconds ? money(sum.cost) : "—";
  const partial = sum.partialTokens || sum.unpriced > 0 || sum.missing > 0 || sum.incomplete;
  const hourly = money(w != null && rate != null ? (w * rate) / 1000 : null);
  const message = s.error
    ? t("electricity.storage")
    : !s.tracking
      ? t("electricity.other")
      : !s.sample
        ? t("electricity.waiting")
        : w == null
          ? t("electricity.sensor")
          : rate == null
            ? t("electricity.setup")
            : "";
  const lines = (
    <>
      <Line label={t("electricity.power")} value={current} />
      <Line
        label={t("electricity.energy")}
        value={sum.seconds ? energy(sum.kwh) : "—"}
      />
      <Line
        label={t("electricity.cost") + (partial ? "*" : "")}
        value={sum.cost === 0 && sum.unpriced > 0 ? "—" : cost}
      />
      <Line label={t("electricity.hour")} value={hourly} />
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
        {partial && <p>* {t("electricity.missing")}</p>}
      </section>
    );
  return (
    <section
      className="h-full space-y-3 rounded-2xl bg-card p-5 text-sm text-foreground"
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
      <div className="grid gap-5 @2xl/page:grid-cols-2 @5xl/page:grid-cols-3">
        <div className="space-y-1">{lines}</div>
        <div className="space-y-1">
          <Line
            label={t("electricity.energy") + " · CPU"}
            value={sum.cpu ? energy(sum.cpu) : "—"}
          />
          <Line
            label={t("electricity.energy") + " · GPU"}
            value={sum.gpu ? energy(sum.gpu) : "—"}
          />
          <Line label={t("electricity.rate") + " / kWh"} value={money(rate)} />
          <Line
            label={t("electricity.time")}
            value={fmt(sum.seconds / 3600) + " h"}
          />
        </div>
        <div className="space-y-1">
          <Line
            label={t("electricity.tokens")}
            value={sum.tokens.toLocaleString()}
          />
          <Line
            label={t("electricity.genCost")}
            value={money(
              sum.genSeconds &&
                !(period === "Generation" && s.history.pending) &&
                !sum.incomplete
                ? sum.genCost
                : null,
            )}
          />
          <Line
            label={
              t("electricity.cost") + " / 1 000 · " + t("electricity.tokens")
            }
            value={money(
              period === "Generation" && (s.busy || s.history.pending)
                ? null
                : perThousand(sum),
            )}
          />
          <Line
            label={t("electricity.meter")}
            value={sum.meter && sum.meter !== meterKey(p)
              ? t("electricity.mixed")
              : p.mode === "both" ? "CPU + GPU" : p.mode.toUpperCase()}
          />
        </div>
      </div>
      <p className="text-xs text-muted-foreground">
        {message} {partial ? "* " + t("electricity.missing") + " · " : ""}
        {t("electricity.info")}
      </p>
    </section>
  );
}
export function ElectricitySettings() {
  const t = useT();
  const revision = usePower((s) => s.revision);
  const [expected, expect] = useState(revision);
  const [saving, savingNow] = useState(false);
  const current = usePower((s) => s.plan),
    err = usePower((s) => s.error);
  const [p, set] = useState<Plan>(current),
    [note, show] = useState(""),
    [from, start] = useState(day(Date.now())),
    [to, end] = useState(day(Date.now())),
    [pending, ask] = useState<string | null>(null);
  function patch(value: Partial<Plan>) {
    set({ ...p, ...value });
    show("");
    ask(null);
  }
  const ok = valid(p);
  const stale = expected !== revision;
  function refresh(keep: boolean) {
    if (!keep) set(current);
    expect(revision);
    ask(null);
    show("");
  }
  async function apply() {
    savingNow(true);
    try {
      await changePlan(p, expected);
      expect(usePower.getState().revision);
      show(t("electricity.saved"));
    } catch (e) {
      show(
        e instanceof Error && e.message === "revision"
          ? t("electricity.changed")
          : e instanceof Error && e.message === "currency"
            ? t("electricity.exchange")
            : t("electricity.storage"),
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
            : t("electricity.storage"),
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
      <label className="flex items-center gap-2">
        <input
          type="checkbox"
          checked={p.enabled}
          onChange={(e) => patch({ enabled: e.target.checked })}
        />
        {t("electricity.track")}
      </label>
      <p className="text-xs text-muted-foreground">{t("electricity.hint")}</p>
      <div className="energy-meter grid items-end gap-3">
        <label className="grid min-w-0 gap-1">
          {t("electricity.meter")}
          <select
            className={field + " w-full"}
            value={p.mode}
            onChange={(e) => patch({ mode: e.target.value as Plan["mode"] })}
          >
            <option value="both">CPU + GPU</option>
            <option value="gpu">GPU</option>
            <option value="cpu">CPU</option>
          </select>
        </label>
        <label className="grid min-w-0 gap-1">
          {t("electricity.currency")}
          <input
            className={field + " w-full"}
            value={p.currency}
            maxLength={3}
            list="currency-options"
            onChange={(e) => patch({ currency: e.target.value.toUpperCase() })}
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
            className={field + " w-full"}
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
            className={field + " w-full"}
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
            aria-label={t("electricity.zones") + " · " + n}
            className={button + " min-w-9"}
            onClick={() =>
              patch({
                rates: Array.from({ length: n }, (_, i) => p.rates[i] ?? ""),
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
          disabled={p.slots.length >= 1440 || !ok}
          onClick={() => patch(addZone(p))}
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
      <p className="text-xs text-muted-foreground">{t("electricity.prices")}</p>
      <div className="energy-prices grid gap-x-3 gap-y-2">
        {p.rates.map((r, i) => (
          <div key={i} className="flex items-center gap-2">
            <label className="energy-rate flex min-w-0 flex-1 items-center gap-2">
              <span className="min-w-[7ch] shrink-0 whitespace-nowrap tabular-nums">
                {t("electricity.zone")} {i + 1}
              </span>
              <input
                className={field + " w-full"}
                inputMode="decimal"
                placeholder={p.currency + " / kWh"}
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
                aria-label={
                  t("electricity.remove") +
                  " · " +
                  t("electricity.zone") +
                  " " +
                  (i + 1)
                }
                className={button + " w-8 shrink-0"}
                onClick={() => patch(removeZone(p, i))}
              >
                ×
              </button>
            )}
          </div>
        ))}
      </div>
      <strong>{t("electricity.schedule")} (HH:MM)</strong>
      <p className="text-xs text-muted-foreground">{t("electricity.steps")}</p>
      <div className="energy-schedule">
        <div className="energy-grid grid items-center gap-x-2 gap-y-1.5 tabular-nums">
          <div className="energy-head col-span-full grid grid-cols-subgrid text-xs text-muted-foreground">
            <span>{t("electricity.from")}</span>
            <span>{t("electricity.until")}</span>
            <span>{t("electricity.zone")}</span>
          </div>
          {p.slots.map((slot, i) => (
            <div
              key={i}
              className="energy-row col-span-full grid grid-cols-subgrid items-center"
            >
              <input
                aria-label={t("electricity.from") + " " + (i + 1)}
                type="text"
                dir="ltr"
                maxLength={5}
                placeholder="HH:MM"
                className={field + " w-full"}
                disabled={!i}
                value={slot.start}
                onChange={(e) =>
                  patch({
                    slots: p.slots.map((s, j) =>
                      j === i ? { ...s, start: e.target.value } : s,
                    ),
                  })
                }
              />
              <span>{p.slots[i + 1]?.start ?? "24:00"}</span>
              {p.rates.length > 32 ? (
                <input
                  aria-label={t("electricity.zone") + " " + (i + 1)}
                  type="number"
                  min={1}
                  max={p.rates.length}
                  className={field + " w-full"}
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
                  aria-label={t("electricity.zone") + " " + (i + 1)}
                  className={field + " w-full"}
                  value={slot.zone}
                  onChange={(e) =>
                    patch({
                      slots: p.slots.map((s, j) =>
                        j === i ? { ...s, zone: Number(e.target.value) } : s,
                      ),
                    })
                  }
                >
                  {p.rates.map((_, j) => (
                    <option key={j} value={j}>
                      {t("electricity.zone")} {j + 1}
                    </option>
                  ))}
                </select>
              )}
              <button
                type="button"
                className={button}
                disabled={!canSplit(p, i)}
                onClick={() => patch({ slots: splitSlot(p, i, slot.zone) })}
              >
                {t("electricity.split")}
              </button>
              {i > 0 && (
                <button
                  type="button"
                  className={button}
                  aria-label={
                    t("electricity.remove") +
                    " · " +
                    t("electricity.schedule") +
                    " " +
                    (i + 1)
                  }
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
      {!ok && <p role="alert">{t("electricity.invalid")}</p>}
      <button
        type="button"
        className="rounded-md bg-primary px-4 py-2 text-primary-foreground disabled:opacity-40"
        disabled={!ok || stale}
        onClick={apply}
      >
        {t("electricity.save")}
      </button>
      <details>
        <summary className="cursor-pointer">{t("electricity.delete")}</summary>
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
            {pending === "all" ? t("electricity.all") : from + " – " + to}{" "}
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
          <button type="button" className={button} onClick={() => refresh(false)}>
            {t("electricity.reload")}
          </button>
          <button type="button" className={button} onClick={() => refresh(true)}>
            {t("electricity.keep")}
          </button>
        </div>
      )}
      <p role="status">{err ? t("electricity.storage") : note}</p>
    </fieldset>
  );
}
