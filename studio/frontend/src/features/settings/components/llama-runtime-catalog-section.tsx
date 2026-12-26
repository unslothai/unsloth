// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog";
import {
  AUTH_SESSION_CLEARED_EVENT,
  AUTH_SESSION_STORED_EVENT,
  getAuthSessionEpoch,
  useIsAccountOwner,
} from "@/features/auth";
import { formatBytes } from "@/features/hub";
import { FolderBrowser } from "@/features/model-picker";
import { useT, type TranslationKey } from "@/i18n";
import { toast } from "@/lib/toast";
import { useCallback, useEffect, useId, useRef, useState } from "react";
import {
  approveRuntimeJob,
  cancelRuntimeJob,
  catalogRowCanInstall,
  confirmLocalRuntime,
  loadRuntimeCatalog,
  loadRuntimeJob,
  loadRuntimeProfiles,
  notifyRuntimeProfilesChanged,
  previewLocalRuntime,
  previewManagedRuntime,
  renameRuntime,
  runtimeJobCanApprove,
  runtimeJobIsTerminal,
  startManagedRuntime,
  unregisterRuntime,
  RUNTIME_PROFILES_CHANGED,
  type LocalRuntimePreview,
  type ManagedRuntimeCommand,
  type ManagedRuntimePreview,
  type RuntimeCatalog,
  type RuntimeInstallJob,
  type RuntimeProfile,
  type RuntimeProfiles,
} from "../api/llama-runtime-profiles";
import { isSettingsRouteAbsent } from "../api/settings-route-absent";
import { SettingsRow } from "./settings-row";

const strings = "settings.resources.llamaBackend.runtimes";
const key = (leaf: string) => `${strings}.${leaf}` as TranslationKey;
type View = { registry: RuntimeProfiles; catalog: RuntimeCatalog };
type Editor =
  | { kind: "addLocal" }
  | { kind: "rename" | "revalidate" | "remove"; profile: RuntimeProfile }
  | { kind: "managed"; command: ManagedRuntimeCommand; title: string };

/** Owner-only: the stock backend section is untouched when these routes are absent. */
export function LlamaRuntimeCatalogSection() {
  const owner = useIsAccountOwner();
  return owner ? <OwnerRuntimeCatalog /> : null;
}

function OwnerRuntimeCatalog() {
  const t = useT();
  const [view, setView] = useState<View | null>(null);
  const [absent, setAbsent] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [pollError, setPollError] = useState<string | null>(null);
  const [jobs, setJobs] = useState<RuntimeInstallJob[]>([]);
  const [editor, setEditor] = useState<Editor | null>(null);
  const [label, setLabel] = useState("");
  const [path, setPath] = useState("");
  const [browserOpen, setBrowserOpen] = useState(false);
  const [preview, setPreview] = useState<LocalRuntimePreview | null>(null);
  const [managedPreview, setManagedPreview] =
    useState<ManagedRuntimePreview | null>(null);
  const [busy, setBusy] = useState(false);
  const [editorError, setEditorError] = useState<string | null>(null);
  const fetchGeneration = useRef(0);
  const mounted = useRef(false);
  const session = useRef(getAuthSessionEpoch());
  const operation = useRef(0);
  const translate = useRef(t);
  translate.current = t;
  const folderId = useId();
  const nameId = useId();
  const trigger = useRef<HTMLElement | null>(null);

  const closeEditor = useCallback(() => {
    setEditor(null);
    setPreview(null);
    setManagedPreview(null);
    setBrowserOpen(false);
    setEditorError(null);
    const target = trigger.current;
    trigger.current = null;
    if (target?.isConnected) {
      window.setTimeout(() => target.focus(), 0);
    }
  }, []);
  function accept(epoch: number, generation: number) {
    return (
      mounted.current &&
      epoch === getAuthSessionEpoch() &&
      generation === operation.current
    );
  }
  const refresh = useCallback(async () => {
    const generation = ++fetchGeneration.current;
    const epoch = getAuthSessionEpoch();
    try {
      const [registry, catalog] = await Promise.all([
        loadRuntimeProfiles(),
        loadRuntimeCatalog(),
      ]);
      if (
        !mounted.current ||
        generation !== fetchGeneration.current ||
        epoch !== getAuthSessionEpoch()
      ) {
        return;
      }
      if (registry.revision !== catalog.revision) {
        throw new Error(translate.current(key("revisionChanged")));
      }
      setView({ registry, catalog });
      setAbsent(false);
      setError(null);
      setPollError(null);
      setJobs((old) =>
        catalog.jobs.map((job) => {
          const prior = old.find((item) => item.job_id === job.job_id);
          return prior && prior.sequence >= job.sequence ? prior : job;
        }),
      );
    } catch (reason) {
      if (
        !mounted.current ||
        generation !== fetchGeneration.current ||
        epoch !== getAuthSessionEpoch()
      ) {
        return;
      }
      if (isSettingsRouteAbsent(reason)) {
        setAbsent(true);
        setView(null);
        setJobs([]);
        return;
      }
      setError(reason instanceof Error ? reason.message : String(reason));
    }
  }, []);

  useEffect(() => {
    mounted.current = true;
    session.current = getAuthSessionEpoch();
    void refresh();
    const changed = () => void refresh();
    const sessionChanged = () => {
      if (session.current === getAuthSessionEpoch()) {
        return;
      }
      session.current = getAuthSessionEpoch();
      operation.current++;
      fetchGeneration.current++;
      setView(null);
      setJobs([]);
      setError(null);
      setPollError(null);
      setBusy(false);
      closeEditor();
      void refresh();
    };
    window.addEventListener(RUNTIME_PROFILES_CHANGED, changed);
    window.addEventListener(AUTH_SESSION_STORED_EVENT, sessionChanged);
    window.addEventListener(AUTH_SESSION_CLEARED_EVENT, sessionChanged);
    window.addEventListener("storage", sessionChanged);
    return () => {
      mounted.current = false;
      operation.current++;
      fetchGeneration.current++;
      window.removeEventListener(RUNTIME_PROFILES_CHANGED, changed);
      window.removeEventListener(AUTH_SESSION_STORED_EVENT, sessionChanged);
      window.removeEventListener(AUTH_SESSION_CLEARED_EVENT, sessionChanged);
      window.removeEventListener("storage", sessionChanged);
    };
  }, [refresh, closeEditor]);

  const activeJobIds = jobs
    .filter((job) => !runtimeJobIsTerminal(job))
    .map((job) => job.job_id)
    .sort()
    .join(",");
  useEffect(() => {
    if (!activeJobIds) {
      setPollError(null);
      return;
    }
    let active = true;
    let polling = false;
    const epoch = getAuthSessionEpoch();
    async function poll() {
      if (polling || !active) {
        return;
      }
      polling = true;
      const generation = operation.current;
      try {
        const results = await Promise.all(
          activeJobIds.split(",").map(loadRuntimeJob),
        );
        if (
          !active ||
          epoch !== getAuthSessionEpoch() ||
          generation !== operation.current
        ) {
          return;
        }
        setPollError(null);
        setJobs((old) =>
          old.map((job) => {
            const found = results.find(
              (result) => result.job_id === job.job_id,
            );
            return found && found.sequence >= job.sequence ? found : job;
          }),
        );
        if (results.some(runtimeJobIsTerminal)) {
          notifyRuntimeProfilesChanged();
          void refresh();
        }
      } catch (reason) {
        if (
          active &&
          epoch === getAuthSessionEpoch() &&
          generation === operation.current
        ) {
          setPollError(reason instanceof Error ? reason.message : String(reason));
        }
      } finally {
        polling = false;
      }
    }
    void poll();
    const timer = window.setInterval(() => void poll(), 2000);
    return () => {
      active = false;
      window.clearInterval(timer);
    };
  }, [activeJobIds, refresh]);

  function open(next: Editor) {
    trigger.current =
      document.activeElement instanceof HTMLElement
        ? document.activeElement
        : null;
    operation.current++;
    setEditor(next);
    setPreview(null);
    setManagedPreview(null);
    setEditorError(null);
    setLabel(
      "profile" in next
        ? next.profile.label
        : next.kind === "managed"
          ? (next.command.label ?? "")
          : "",
    );
    setPath("profile" in next ? next.profile.path : "");
  }
  async function run(fn: (epoch: number, generation: number) => Promise<void>) {
    if (busy) {
      return;
    }
    const epoch = getAuthSessionEpoch();
    const generation = ++operation.current;
    setBusy(true);
    setEditorError(null);
    try {
      await fn(epoch, generation);
    } catch (reason) {
      if (accept(epoch, generation)) {
        const message =
          reason instanceof Error ? reason.message : String(reason);
        setEditorError(message);
        toast.error(t(key("actionFailed")), { description: message });
      }
    } finally {
      if (accept(epoch, generation)) {
        setBusy(false);
      }
    }
  }
  function mergeJob(next: RuntimeInstallJob) {
    setJobs((old) => [
      ...old.filter((job) => job.job_id !== next.job_id),
      next,
    ]);
  }
  async function submit() {
    if (!view || !editor) {
      return;
    }
    await run(async (epoch, generation) => {
      if (editor.kind === "remove") {
        await unregisterRuntime(editor.profile.id, view.registry.revision);
      } else if (editor.kind === "rename") {
        await renameRuntime(
          editor.profile.id,
          label.trim(),
          view.registry.revision,
        );
      } else if (editor.kind === "managed") {
        if (!managedPreview) {
          const next = await previewManagedRuntime({
            ...editor.command,
            ...(editor.command.action === "add" ? { label: label.trim() } : {}),
          });
          if (accept(epoch, generation)) {
            setManagedPreview(next);
          }
          return;
        }
        const next = await startManagedRuntime(managedPreview.reference);
        if (accept(epoch, generation)) {
          mergeJob(next);
        }
      } else {
        if (!preview) {
          const next = await previewLocalRuntime(
            path.trim(),
            label.trim(),
            view.registry.revision,
            editor.kind === "revalidate" ? editor.profile.id : undefined,
          );
          if (accept(epoch, generation)) {
            setPreview(next);
          }
          return;
        }
        await confirmLocalRuntime(preview);
      }
      if (accept(epoch, generation)) {
        closeEditor();
        void refresh();
      }
    });
  }
  if (absent) {
    return null;
  }
  if (!view && !error) {
    return null;
  }
  const locked = busy || activeJobIds.length > 0;
  const title =
    editor?.kind === "managed"
      ? editor.title
      : editor
        ? t(key(editor.kind))
        : "";
  const needLabel =
    editor?.kind === "addLocal" ||
    editor?.kind === "rename" ||
    (editor?.kind === "managed" && editor.command.action === "add");
  const formLocal =
    editor?.kind === "addLocal" || editor?.kind === "revalidate";
  const canSubmit =
    !!editor &&
    !busy &&
    (!needLabel || !!label.trim()) &&
    (!formLocal || !!path.trim());
  return (
    <div
      data-testid="llama-runtime-catalog"
      className="mt-3 border-t border-border/60 pt-3"
    >
      <SettingsRow label={t(key("title"))} description={t(key("description"))}>
        <div className="flex flex-wrap gap-2">
          <Button
            variant="outline"
            size="sm"
            disabled={busy}
            onClick={() => void refresh()}
          >
            {t(key("refresh"))}
          </Button>
          <Button
            variant="outline"
            size="sm"
            disabled={!view || locked}
            onClick={() => open({ kind: "addLocal" })}
          >
            {t(key("addLocal"))}
          </Button>
        </div>
      </SettingsRow>
      {error || pollError ? (
        <p role="alert" className="pb-2 text-xs text-destructive">
          {error ?? pollError}
        </p>
      ) : null}
      {view ? (
        <>
          {view.registry.profiles.map((profile) => {
            const managed = view.catalog.profiles.find(
              (row) => row.profile_id === profile.id,
            );
            const rowLocked = locked || profile.availability === "blocked";
            const updateRows = managed
              ? view.catalog.rows.filter(
                  (row) =>
                    row.distribution_id === managed.active.distribution_id &&
                    row.release_key !== managed.active.release_key &&
                    catalogRowCanInstall(row),
                )
              : [];
            const managedAction = (
              action: ManagedRuntimeCommand["action"],
              releaseKey?: string,
              retainedId?: string,
            ) => {
              if (!managed) {
                return;
              }
              open({
                kind: "managed",
                title: t(key(action)),
                command: {
                  action,
                  distribution_id: managed.active.distribution_id,
                  release_key: releaseKey,
                  target_id: managed.profile_id,
                  expected_revision: view.registry.revision,
                  expected_generation: managed.generation,
                  retained_id: retainedId,
                },
              });
            };
            return (
              <SettingsRow
                key={profile.id}
                label={profile.label}
                description={
                  <div className="min-w-0 space-y-1">
                    <p>
                      {profile.availability === "blocked"
                        ? t(key("blocked"))
                        : t(key("registered"))}
                      {profile.build ? ` · b${profile.build}` : ""}
                    </p>
                    <p
                      className="break-all font-mono text-xs"
                      title={profile.path}
                    >
                      {profile.path}
                    </p>
                    <p className="break-all text-xs">
                      {profile.relativeExecutable}
                    </p>
                    <p className="text-xs">
                      {t(key("lastValidated"), { time: profile.validatedAt })}
                    </p>
                  </div>
                }
              >
                <div className="flex max-w-[calc(392px*var(--ui-space-scale,1))] flex-wrap justify-end gap-2">
                  <Button
                    size="sm"
                    variant="outline"
                    disabled={locked}
                    onClick={() => open({ kind: "rename", profile })}
                  >
                    {t(key("rename"))}
                  </Button>
                  {profile.kind === "local" ? (
                    <Button
                      size="sm"
                      variant="outline"
                      disabled={rowLocked}
                      onClick={() => open({ kind: "revalidate", profile })}
                    >
                      {t(key("revalidate"))}
                    </Button>
                  ) : null}
                  {managed?.active.available ? (
                    <Button
                      size="sm"
                      variant="outline"
                      disabled={rowLocked}
                      onClick={() =>
                        managedAction("repair", managed.active.release_key)
                      }
                    >
                      {t(key("repair"))}
                    </Button>
                  ) : null}
                  {updateRows.map((row) => (
                    <Button
                      key={row.release_key}
                      size="sm"
                      variant="outline"
                      disabled={rowLocked}
                      onClick={() => managedAction("update", row.release_key)}
                    >
                      {t(key("updateTo"), {
                        version: row.tag ?? row.release_key ?? "",
                      })}
                    </Button>
                  ))}
                  {managed?.history
                    .filter((instance) => instance.available)
                    .map((instance) => (
                      <Button
                        key={instance.instance_id}
                        size="sm"
                        variant="outline"
                        disabled={rowLocked}
                        onClick={() =>
                          managedAction(
                            "rollback",
                            instance.release_key,
                            instance.instance_id,
                          )
                        }
                      >
                        {t(key("rollbackTo"), {
                          version:
                            view.catalog.rows.find(
                              (row) => row.release_key === instance.release_key,
                            )?.tag ?? instance.release_key,
                        })}
                      </Button>
                    ))}
                  <Button
                    size="sm"
                    variant="outline"
                    disabled={locked}
                    onClick={() => open({ kind: "remove", profile })}
                  >
                    {t(key("remove"))}
                  </Button>
                </div>
              </SettingsRow>
            );
          })}
          <h3 className="mt-3 text-sm font-medium">{t(key("catalog"))}</h3>
          {view.catalog.rows.map((row) => (
            <SettingsRow
              key={`${row.distribution_id}:${row.release_key ?? "source"}`}
              label={row.name}
              description={
                <div className="space-y-1">
                  <p>
                    {row.publisher} · {row.license}
                    {row.tag ? ` · ${row.tag}` : ""}
                    {row.accelerator ? ` · ${row.accelerator}` : ""}
                  </p>
                  {row.format_notes.map((note) => (
                    <p key={note}>{note}</p>
                  ))}
                  <p>{row.reason}</p>
                </div>
              }
            >
              <Button
                variant="outline"
                size="sm"
                disabled={locked || !catalogRowCanInstall(row)}
                onClick={() =>
                  open({
                    kind: "managed",
                    title: t(key("add")),
                    command: {
                      action: "add",
                      distribution_id: row.distribution_id,
                      release_key: row.release_key,
                      expected_revision: view.registry.revision,
                      label: `${row.name}${row.accelerator ? ` ${row.accelerator}` : ""}`,
                    },
                  })
                }
              >
                {catalogRowCanInstall(row)
                  ? t(key("install"))
                  : t(key("unavailable"))}
              </Button>
            </SettingsRow>
          ))}
          {jobs.map((job) => (
            <div
              key={job.job_id}
              className="my-2 rounded-md border border-border/60 p-3"
              data-testid="llama-runtime-job"
            >
              <div className="flex flex-wrap items-center justify-between gap-2">
                <output className="text-sm font-medium">
                  {job.label ?? t(key(job.action))}:{" "}
                  {t(key(`phase.${job.phase}`))}
                </output>
                {!runtimeJobIsTerminal(job) ? (
                  <Button
                    variant="outline"
                    size="sm"
                    disabled={
                      busy || job.cancel_requested || job.phase === "committing"
                    }
                    onClick={() =>
                      void run(async (epoch, generation) => {
                        const next = await cancelRuntimeJob(job.job_id);
                        if (accept(epoch, generation)) {
                          mergeJob(next);
                        }
                      })
                    }
                  >
                    {t(key("cancel"))}
                  </Button>
                ) : null}
              </div>
              {job.review && runtimeJobCanApprove(job) ? (
                <div className="mt-2 space-y-2 text-xs">
                  <p>{t(key("trustStaged"))}</p>
                  <p className="break-all font-mono">
                    {job.review.canonical_root}/{job.review.relative_executable}
                  </p>
                  <p className="break-all font-mono">
                    SHA-256: {job.review.bundle_digest}
                  </p>
                  <Button
                    variant="default"
                    size="sm"
                    disabled={busy}
                    onClick={() =>
                      void run(async (epoch, generation) => {
                        if (!job.approval_reference) {
                          return;
                        }
                        const next = await approveRuntimeJob(
                          job.job_id,
                          job.approval_reference,
                        );
                        if (accept(epoch, generation)) {
                          mergeJob(next);
                        }
                      })
                    }
                  >
                    {t(key("approveStaged"))}
                  </Button>
                </div>
              ) : null}
              {typeof job.result?.message === "string" ? (
                <p className="text-xs text-muted-foreground">
                  {job.result.message}
                </p>
              ) : null}
            </div>
          ))}
        </>
      ) : null}
      <Dialog
        open={!!editor}
        onOpenChange={(next) => {
          if (!next && !busy) {
            closeEditor();
          }
        }}
      >
        <DialogContent
          className="max-h-[85vh] overflow-y-auto"
          showCloseButton={!busy}
        >
          <DialogHeader>
            <DialogTitle>{title}</DialogTitle>
            <DialogDescription>
              {editor?.kind === "remove"
                ? t(key("removeWarning"))
                : t(key("reviewDescription"))}
            </DialogDescription>
          </DialogHeader>
          {needLabel ? (
            <div className="space-y-1 text-sm">
              <label htmlFor={nameId}>{t(key("name"))}</label>
              <Input
                id={nameId}
                value={label}
                maxLength={64}
                disabled={busy || !!preview || !!managedPreview}
                onChange={(event) => setLabel(event.target.value)}
              />
            </div>
          ) : null}
          {formLocal ? (
            <div className="space-y-1 text-sm">
              <label htmlFor={folderId}>{t(key("folder"))}</label>
              <div className="flex gap-2">
                <Input
                  id={folderId}
                  value={path}
                  disabled={busy || !!preview || editor?.kind === "revalidate"}
                  onChange={(event) => setPath(event.target.value)}
                />
                <Button
                  variant="outline"
                  disabled={busy || !!preview || editor?.kind === "revalidate"}
                  onClick={() => setBrowserOpen(true)}
                >
                  {t(key("browse"))}
                </Button>
              </div>
            </div>
          ) : null}
          {preview ? (
            <div className="space-y-2 rounded-md border p-3 text-sm">
              <p>{t(key("trustLocal"))}</p>
              <p className="break-all font-mono text-xs">
                {preview.path}/{preview.relative_executable}
              </p>
            </div>
          ) : null}
          {managedPreview ? (
            <div className="space-y-2 rounded-md border p-3 text-xs">
              <p>
                {managedPreview.publisher} · {managedPreview.license} ·{" "}
                {managedPreview.tag} · {managedPreview.accelerator}
              </p>
              <p>
                {managedPreview.platform} / {managedPreview.architecture} ·{" "}
                {formatBytes(managedPreview.download_bytes)} /{" "}
                {formatBytes(managedPreview.expanded_bytes)}
              </p>
              <p className="break-all">{managedPreview.source_revision}</p>
              {managedPreview.assets.map((asset) => (
                <div key={asset.filename}>
                  <p className="break-all">
                    {asset.repository}/{asset.filename}
                  </p>
                  <p className="break-all font-mono">SHA-256: {asset.sha256}</p>
                </div>
              ))}
              <p>{managedPreview.shared_model_impact}</p>
              <p className="break-all">{managedPreview.executable}</p>
              <p>{t(key("stageWarning"))}</p>
            </div>
          ) : null}
          {editorError ? (
            <p role="alert" className="text-xs text-destructive">
              {editorError}
            </p>
          ) : null}
          <DialogFooter>
            <Button variant="outline" disabled={busy} onClick={closeEditor}>
              {t(key("cancel"))}
            </Button>
            <Button disabled={!canSubmit} onClick={() => void submit()}>
              {busy
                ? t("common.loading")
                : editor?.kind === "remove"
                  ? t(key("remove"))
                  : editor?.kind === "rename"
                    ? t(key("save"))
                    : preview
                      ? t(key("trustAndValidate"))
                      : managedPreview
                        ? t(key("stage"))
                        : t(key("review"))}
            </Button>
          </DialogFooter>
        </DialogContent>
      </Dialog>
      <FolderBrowser
        open={browserOpen}
        onOpenChange={setBrowserOpen}
        onSelect={(next) => {
          setPath(next);
          setBrowserOpen(false);
        }}
        initialPath={path || undefined}
        title={t(key("folder"))}
        description={t(key("reviewDescription"))}
      />
    </div>
  );
}
