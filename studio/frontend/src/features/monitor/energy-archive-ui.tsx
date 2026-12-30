// SPDX-License-Identifier: AGPL-3.0-only
import { DisclosureSummary } from "@/components/context-summary";
import { useT } from "@/i18n";
import { downloadBlobStreaming, isDownloadCancelled } from "@/lib/native-files";
import { useEffect, useRef, useState } from "react";
import {
  type Archive, type ArchivePage, allDates, archiveCsv, canReadArchiveDay, pageSize, validDates,
} from "./energy-archive.ts";
import { guardArchive, readArchive, removeArchiveDays, usePower } from "./energy-collector";
import { reportReader } from "./energy-reports.ts";
import { UserActivity } from "./energy-shares";

const button = "min-w-0 rounded-md border bg-background px-2 py-1 text-sm hover:bg-muted disabled:opacity-40";
const fmt = (n: number) => n.toLocaleString(undefined, { maximumFractionDigits: 6 });
const kwh = (n: number) => n < 1 ? fmt(n * 1000) + " Wh" : fmt(n) + " kWh";
function cost(row: Pick<Archive, "cost" | "unpriced" | "estimated">) {
  return row.unpriced && !row.cost ? "—" : (row.estimated ? "≈ " : "") + fmt(row.cost);
}

function ArchiveRows({ archive, onDeleted }: { archive: Archive; onDeleted: () => void }) {
  const t = useT();
  const [first, setFirst] = useState("");
  const [last, setLast] = useState("");
  const [range, setRange] = useState(allDates);
  const [offset, setOffset] = useState(0);
  const [page, setPage] = useState<ArchivePage>();
  const [unavailable, setUnavailable] = useState(false);
  const [error, setError] = useState("");
  const [confirm, setConfirm] = useState(false);
  const [busy, setBusy] = useState(false);
  const exporting = useRef<AbortController | null>(null);
  const list = useRef<HTMLDivElement>(null);
  const dates = { first:first || allDates.first, last:last || allDates.last };
  const changed = dates.first !== range.first || dates.last !== range.last;
  const valid = validDates(dates);
  const disabled = changed || !page?.count || busy;
  const all = range.first === allDates.first && range.last === allDates.last;

  useEffect(() => () => exporting.current?.abort(), []);
  useEffect(() => {
    setPage(undefined);
    setUnavailable(false);
    setError("");
    setConfirm(false);
    if (list.current) list.current.scrollTop = 0;
    // Closed totals follow the archive revision. Only an expanded day needs
    // periodic name refreshes.
    const reader = reportReader<number>(async (start, signal) => {
      const result = await readArchive(archive, range, start, signal, false).catch(() => undefined);
      if (signal.aborted) return;
      setPage(result);
      setUnavailable(!result);
      if (!result) setConfirm(false);
    });
    void reader.update(offset);
    return reader.dispose;
  }, [archive, range, offset]);

  async function saveCsv() {
    const controller = new AbortController();
    exporting.current = controller;
    setBusy(true);
    setError("");
    try {
      const file = await archiveCsv(archive, range, async (start, remaining) => {
        const page = await readArchive(archive, remaining, 0, controller.signal, false);
        return { ...page, count: start + page.count };
      });
      controller.signal.throwIfAborted();
      guardArchive(archive);
      await downloadBlobStreaming(file, "unsloth-energy-" + archive.currency + "-" + archive.id.slice(0, 8) + ".csv");
    } catch (e) {
      if (!controller.signal.aborted && !isDownloadCancelled(e)) setError(t("electricity.serverError"));
    } finally {
      exporting.current = null;
      setBusy(false);
    }
  }

  async function remove() {
    if (disabled || !confirm) return;
    setBusy(true);
    setError("");
    setConfirm(false);
    try {
      await removeArchiveDays(archive, range);
      onDeleted();
    } catch (e) {
      setError(e instanceof Error && e.message === "revision"
        ? t("electricity.changed") : t("electricity.serverError"));
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="mt-2 space-y-2 text-xs">
      <div className="grid grid-cols-[repeat(auto-fit,minmax(min(100%,9.5rem),1fr))] items-end gap-2">
        <label className="grid min-w-0 gap-1">{t("electricity.from")}
          <input type="date" disabled={busy} className={button} value={first}
            min={allDates.first} max={last || allDates.last}
            onChange={e => { setFirst(e.target.value); setConfirm(false); }} />
        </label>
        <label className="grid min-w-0 gap-1">{t("electricity.until")}
          <input type="date" disabled={busy} className={button} value={last}
            min={first || allDates.first} max={allDates.last}
            onChange={e => { setLast(e.target.value); setConfirm(false); }} />
        </label>
        <button type="button" className={button} disabled={!valid || busy}
          onClick={() => { setRange(dates); setOffset(0); }}>{t("common.search")}</button>
      </div>
      {error && <p role="alert">{error}</p>}
      {unavailable && <p role="alert">{t("electricity.serverError")}</p>}
      {!valid && <p role="alert">{t("electricity.from")} ≤ {t("electricity.until")}</p>}
      {(!page && !error && !unavailable || busy) && <p role="status">{t("common.loading")}</p>}
      {page?.count === 0 && <p role="status">{t("shell.commandPalette.noResults")}</p>}
      {page && page.count > 0 && !changed && (
        <>
          <div className="max-h-56 divide-y overflow-y-auto" ref={list} tabIndex={0}>
            {page.days.map(row => !canReadArchiveDay(row) ? (
              <div key={row.day} className="space-y-1 py-2">
                <time className="font-medium tabular-nums">{row.day}</time>
                <p>{t("electricity.archiveDamaged")}</p>
              </div>
            ) : (
              <div key={row.day} className="space-y-1 py-2 tabular-nums">
                <div className="flex flex-wrap justify-between gap-1 font-medium">
                  <time>{row.day}</time>
                  <span>{kwh(row.kwh)}</span>
                  <span>{cost(row)} {archive.currency}</span>
                </div>
                <p className="text-muted-foreground">
                  CPU {kwh(row.cpu)} · GPU {kwh(row.gpu)} · {t("electricity.tokens")} {fmt(row.tokens)}
                </p>
                {row.unpriced > 0 && <p>{t("electricity.unpriced")} · {kwh(row.unpriced)}</p>}
                {row.missing > 0 && <p>{t("electricity.missing")} · {fmt(row.missing)} s</p>}
                {row.damaged && <p>{t("electricity.archiveDamaged")}</p>}
                <UserActivity archived archive={archive} day={row.day} />
              </div>
            ))}
          </div>
          {page.count > pageSize && (
            <div className="flex flex-wrap items-center gap-2">
              <button type="button" className={button} disabled={busy || offset === 0}
                aria-label={t("shell.find.previous")} onClick={() => setOffset(offset - pageSize)}>←</button>
              <span>{offset + 1}–{offset + page.days.length} / {page.count}</span>
              <button type="button" className={button} disabled={busy || offset + pageSize >= page.count}
                aria-label={t("shell.find.next")} onClick={() => setOffset(offset + pageSize)}>→</button>
            </div>
          )}
          <div className="flex flex-wrap gap-2">
            <button type="button" className={button} disabled={disabled}
              onClick={saveCsv}>{t("common.export")} CSV</button>
            <button type="button" className={button} disabled={disabled}
              onClick={() => setConfirm(true)}>
              {all ? t("common.delete") + " · " + t("electricity.all") : t("electricity.range")}
            </button>
          </div>
          {confirm && (
            <div role="alert" className="flex flex-wrap items-center gap-2">
              {t("electricity.confirm")} {archive.currency} · {all ? t("electricity.all") : range.first + " – " + range.last}
              <button type="button" className={button} onClick={() => setConfirm(false)}>{t("common.cancel")}</button>
              <button type="button" className={button} disabled={disabled} onClick={remove}>{t("common.delete")}</button>
            </div>
          )}
        </>
      )}
    </div>
  );
}

export function ArchiveCosts({ onDeleted }: { onDeleted: () => void }) {
  const t = useT();
  const archives = usePower(s => s.archives);
  const [open, setOpen] = useState(false);
  const [selected, select] = useState("");
  if (!archives?.length) return null;
  return (
    <details className="energy-archives" onToggle={e => setOpen(e.currentTarget.open)}>
      <DisclosureSummary>{t("electricity.archives")} ({archives.length})</DisclosureSummary>
      {open && archives.map((archive, i) => !("currency" in archive) ? (
        <p key={archive.id} className="mt-2 border-t pt-2 text-xs">
          #{i + 1} · {t("electricity.archiveUnavailable")}
        </p>
      ) : (
        <div key={archive.id} className="mt-2 space-y-1 border-t pt-2 text-xs">
          <button type="button" className={button + " w-full text-left tabular-nums"}
            aria-expanded={archive.id === selected}
            onClick={() => select(selected === archive.id ? "" : archive.id)}>
            <span className="flex flex-wrap items-center justify-between gap-x-3 gap-y-1">
              <span>{selected === archive.id ? "▾ " : "▸ "}
                {archive.label && <bdi>{archive.label} · </bdi>}
                {archive.first && archive.last
                  ? <bdi>{archive.first} – {archive.last}</bdi>
                  : "#" + (i + 1)}
              </span>
              <span className="font-semibold">{cost(archive)} {archive.currency}</span>
            </span>
            <span className="mt-1 flex flex-wrap justify-between gap-x-2 text-xs text-muted-foreground">
              <bdi>{archive.timezone}</bdi>
              <span>{kwh(archive.kwh)}</span>
            </span>
          </button>
          {archive.damaged && <p role="status">{t("electricity.archiveDamaged")}</p>}
          <p className="text-muted-foreground">
            {t("electricity.tokens")} {fmt(archive.tokens)}
            {archive.unpriced > 0 && " · " + t("electricity.unpriced") + " " + kwh(archive.unpriced)}
            {archive.missing > 0 && " · " + t("electricity.missing") + " " + fmt(archive.missing) + " s"}
          </p>
          {archive.id === selected && <ArchiveRows key={archive.revision} archive={archive} onDeleted={onDeleted} />}
        </div>
      ))}
    </details>
  );
}
