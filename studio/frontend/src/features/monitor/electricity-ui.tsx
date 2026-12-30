// SPDX-License-Identifier: AGPL-3.0-only
import "./electricity.css";
import { useT } from "@/i18n";
import { useState } from "react";
import { meterKey, price, report, sensorEnergy, total, watts } from "./electricity";
import { usePower } from "./energy-collector";
import { useMeterView } from "./energy-demand.ts";
import { EnergyHealth } from "./energy-health-ui";
import {
  UserActivity, amount, energy, fmt, energyButton as button, energyField as field,
} from "./energy-shares";

const periods = {
  Session: "electricity.session",
  Generation: "electricity.generation",
  Today: "electricity.today",
  Month: "electricity.month",
  "All time": "electricity.all",
} as const;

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
  const problem = s.damagedPlan ? t("electricity.invalid")
    : s.error === "import" ? t("electricity.importError")
    : s.error ? t(s.source === "legacy" ? "electricity.storage" : "electricity.serverError")
    : s.source === "checking" ? t("common.loading")
    : s.ownerOnly ? t("electricity.ownerOnly") : "";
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
            {problem || t(server ? "electricity.serverTrack" : "electricity.track")}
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
  const message = problem || (
    !p.enabled ? t("electricity.paused")
    : s.backupFailed ? t("electricity.backup")
    : !s.tracking ? t("electricity.other")
    : !s.sample || waiting ? t("electricity.waiting")
    : w == null ? t("electricity.sensor")
    : rate == null ? t("electricity.setup") : ""
  );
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
          {Object.entries(periods).map(([key, label]) => (
            <option key={key} value={key}>{t(label)}</option>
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
