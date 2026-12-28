// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import "@/i18n/en/surfaces";
import { FlowActions, FlowDetails, FlowHead, FlowHero, FlowStep, focusesFields, useInFlow } from "@/components/flow-dialog";
import { Button } from "@/components/ui/button";
import { Checkbox } from "@/components/ui/checkbox";
import { Input } from "@/components/ui/input";
import type { McpPasteServer } from "@/features/chat/api/mcp-servers-api";
import { useT } from "@/i18n";
import { Folder02Icon } from "@/lib/folder-icons";
import { openExternalLink } from "@/lib/open-link";
import { cn } from "@/lib/utils";
import {
  Alert02Icon, ArrowUpRight01Icon, Download04Icon, GithubIcon, Globe02Icon, LaptopIcon, SecurityCheckIcon,
} from "@hugeicons/core-free-icons";
import { HugeiconsIcon, type IconSvgElement } from "@hugeicons/react";
import { type ReactNode, Suspense, lazy, useEffect, useId, useLayoutEffect, useRef, useState } from "react";
import { fillBlanks, filledHeaders, suggestedConfig, tokenHeader } from "./add-box-model";
import { type Added, connectDraft, errorText } from "./connect-draft";
import { ConnectSteps } from "./connect-steps";
import { SecretInput } from "./connector-connect";
import { AppIcon, ConnectorError, FieldRow, serverLogoId } from "./connector-layout";
import { type ServerPick, namedForFolder } from "./server-picks";

const FolderBrowser = lazy(() =>
  import("@/features/model-picker/components/model-selector/folder-browser").then((module) => ({ default: module.FolderBrowser })),
);

const CARD =
  "rounded-2xl border border-border/80 p-4 dark:border-transparent dark:bg-[rgb(255_255_255_/_calc(0.05*var(--contrast-wash-gain,1)))]";

export function Command({ children }: { children: string }) {
  return (
    <code dir="ltr" className="mt-1 block max-h-32 overflow-auto rounded-lg bg-muted px-3 py-2 text-start text-xs whitespace-pre-wrap [overflow-wrap:anywhere]" data-draft-command="">
      {children}
    </code>
  );
}

function Fact({ icon, title, tone, children }: { icon: IconSvgElement; title: string; tone?: "warn"; children?: ReactNode }) {
  return (
    <li className="flex min-w-0 items-start gap-3">
      <HugeiconsIcon icon={icon} aria-hidden={true} className={cn("mt-0.5 size-4.5 shrink-0", tone ? "text-amber-600 dark:text-amber-500" : "text-muted-foreground")} />
      <div className="flex min-w-0 flex-1 flex-col gap-0.5">
        <span className="text-sm font-medium">{title}</span>
        {children && <div className="text-sm text-pretty text-muted-foreground [overflow-wrap:anywhere]">{children}</div>}
      </div>
    </li>
  );
}

function FolderField({ id, hint, focus, value, onChange }: {
  id: string;
  hint?: string;
  focus: boolean;
  value: string;
  onChange: (path: string) => void;
}) {
  const t = useT();
  const [browsing, setBrowsing] = useState(false);
  const input = useRef<HTMLInputElement>(null);
  const choose = (path: string) => {
    onChange(path);
    window.requestAnimationFrame(() => input.current?.scrollTo({ left: input.current.scrollWidth }));
  };
  return (
    <FieldRow stacked id={id} label={t("settings.connectors.folderAsk")} description={hint}>
      <div className="flex min-w-0 flex-wrap gap-2">
        <Input
          ref={input} id={id} dir="ltr" spellCheck={false} autoComplete="off" autoFocus={focus && focusesFields()}
          value={value} placeholder="/Users/you/Documents" onChange={(event) => onChange(event.target.value)}
          className="min-w-44 flex-1 max-sm:basis-full"
        />
        <Button type="button" variant="outline" onClick={() => setBrowsing(true)} data-draft-browse="">
          <HugeiconsIcon icon={Folder02Icon} data-icon="inline-start" />
          {t(value ? "desktopStartup.changeLocation" : "projectDialog.workingFolder.choose")}
        </Button>
      </div>
      {browsing && (
        <Suspense fallback={null}>
          <FolderBrowser
            open={true} onOpenChange={setBrowsing} onSelect={choose} initialPath={value || undefined} showModelHints={false}
            title={t("settings.connectors.folderAsk")} description={t("projectDialog.workingFolder.browserDescription")}
            confirmLabel={t("projectDialog.workingFolder.browserConfirm")}
          />
        </Suspense>
      )}
    </FieldRow>
  );
}

export function DraftCard({ draft, suggested, pick, app, project, skipped = [], onFill, onRecheck, onTyped, onAdded, onSignIn, onDismiss }: {
  draft: McpPasteServer;
  suggested?: boolean;
  pick?: ServerPick | null;
  app?: { name: string; id: string; open: () => void } | null;
  project?: string | null;
  skipped?: readonly string[];
  onFill?: (values: Record<string, string>) => Promise<McpPasteServer>;
  onRecheck?: () => void;
  onTyped?: (typed: boolean) => void;
  onAdded: (added: Added) => void;
  onSignIn: (draft: McpPasteServer) => void;
  onDismiss: () => void;
}) {
  const t = useT();
  const inFlow = useInFlow();
  const formId = useId();
  const [name, setName] = useState(draft.name);
  const [fill, setFill] = useState<Record<string, string>>({});
  const [trusted, setTrusted] = useState(!project);
  const [insists, setInsists] = useState(false);
  const [values, setValues] = useState<Record<string, string>>({});
  const [asked, setAsked] = useState<string[]>([]);
  const [wants, setWants] = useState<"sign-in" | "token" | null>(draft.use_oauth ? "sign-in" : null);
  const [token, setToken] = useState("");
  const [secret, setSecret] = useState(draft.client_secret ?? "");
  const [step, setStep] = useState<number | null>(null);
  const [failure, setFailure] = useState<{ reason: string | null; log: string | null } | null>(null);
  const [askedWhy, setAskedWhy] = useState<{ reason: string | null; log: string | null } | null>(null);
  const run = useRef(0);
  useEffect(() => () => { run.current += 1; }, []);
  const typed = [token, ...Object.values(fill), ...Object.values(values)].some((text) => text.trim());
  useLayoutEffect(() => {
    onTyped?.(typed);
    return () => onTyped?.(false);
  }, [typed, onTyped]);
  const busy = step !== null;
  const shownName = name.trim() || draft.name;
  const keys = [...draft.missing, ...asked.filter((key) => !draft.missing.includes(key))];
  const blanks = onFill ? (draft.blanks ?? []) : [];
  const elsewhere = app && !insists ? app : null;
  const complete = trusted && !draft.cannot_start && draft.missing.every((key) => values[key]?.trim())
    && (asked.length === 0 || asked.some((key) => values[key]?.trim())) && blanks.every(({ text }) => fill[text]?.trim())
    && (wants !== "token" || token.trim()) && (!draft.needs_secret || secret.trim());

  const withBlanks = async () => (blanks.length && onFill ? onFill(fill) : draft);

  async function signIn() {
    try {
      const filled = await withBlanks();
      onSignIn({ ...filled, name: shownName, headers: filledHeaders(draft, values), client_secret: secret.trim() || null });
    } catch (cause) {
      setFailure({ reason: errorText(cause), log: null });
    }
  }

  async function add(untested = false) {
    const mine = ++run.current;
    const wanted = () => run.current === mine;
    setStep(untested || draft.turned_off ? 1 : 0);
    setFailure(null);
    try {
      const filled = await withBlanks();
      if (!wanted()) return;
      const folder = pick && blanks.find(({ kind }) => kind === "folder");
      const outcome = await connectDraft(filled, {
        name: folder && name === draft.name ? namedForFolder(name, fill[folder.text] ?? "") : shownName,
        headers: { ...filledHeaders({ ...draft, missing: keys }, values), ...(wants === "token" ? tokenHeader(token) : {}) },
        untested, wanted, onSaving: () => setStep(1),
      });
      if (!outcome) return;
      if (outcome.kind === "added") return onAdded(outcome);
      if (outcome.kind !== "failed") return setWants(outcome.kind);
      if (outcome.keys.length) {
        setAsked((keys) => [...new Set([...keys, ...outcome.keys])]);
        setAskedWhy(outcome);
      } else setFailure(outcome);
    } catch (cause) {
      if (wanted()) setFailure({ reason: errorText(cause), log: null });
    } finally {
      if (wanted()) setStep(null);
    }
  }

  function cancel() {
    if (!busy) return onDismiss();
    run.current += 1;
    setStep(null);
  }

  const logo = pick?.id ?? app?.id ?? serverLogoId(draft.url);
  const title = t(failure && !busy ? "settings.connectors.couldNot" : "settings.connectors.connectNamed", { name: elsewhere?.name ?? shownName });
  const shownCommand = suggested ? suggestedConfig(draft) : draft.local && !pick ? draft.url : null;
  const inPlace = (command: string) =>
    fillBlanks(command, Object.fromEntries(blanks.filter(({ kind }) => kind !== "value").map(({ text }) => [text, fill[text]?.trim() ?? ""])));
  const facts = (
    <ul className={cn(CARD, "flex flex-col gap-4")} data-draft-facts="">
      <Fact icon={draft.local ? LaptopIcon : Globe02Icon} title={draft.local ? t("settings.connectors.runsLocal") : t("settings.connectors.connectsTo", { host: draft.program })}>
        {shownCommand ? <Command>{inPlace(shownCommand)}</Command>
          : t(draft.local ? "settings.connectors.runsLocalHint" : "settings.connectors.connectsToHint")}
      </Fact>
      {draft.local && !pick && !project && (
        <Fact icon={Alert02Icon} tone="warn" title={t("settings.connectors.trust")}>{t("settings.connectors.trustHint")}</Fact>
      )}
      {draft.package && (
        <Fact icon={Download04Icon} title={t("settings.connectors.downloads", { registry: draft.registry ?? "" })}>
          <span dir="ltr" data-draft-package="">{draft.package}</span>
        </Fact>
      )}
      {project && (
        <Fact icon={GithubIcon} tone="warn" title={t("settings.connectors.fromGuide")}>
          <button
            type="button" dir="ltr" className="block rounded text-start underline-offset-4 outline-none hover:underline focus-visible:ring-1 focus-visible:ring-ring"
            onClick={() => openExternalLink(`https://github.com/${project}`)} data-draft-project=""
          >
            {project}
          </button>
          {t("settings.connectors.guideHint")}
          {draft.local && ` ${t("settings.connectors.trustHint")}`}
        </Fact>
      )}
      <Fact icon={SecurityCheckIcon} title={t("settings.connectors.asks")}>
        {t("settings.connectors.asksHint", { mode: t("shell.commandPalette.permissionOff") })}
      </Fact>
    </ul>
  );

  const body = busy ? (
    <ConnectSteps
      current={step}
      steps={[
        t(draft.local ? "settings.connectors.stepStart" : "settings.connectors.stepReach", { name: draft.local ? shownName : draft.program }),
        t("settings.connectors.stepAdd"),
        t("settings.connectors.stepTools"),
      ]}
      hint={step === 0 && draft.package ? t("settings.connectors.firstTime") : undefined}
    />
  ) : elsewhere ? (
    <p className="text-center text-sm text-pretty text-muted-foreground" data-listed-app={elsewhere.id}>
      {t("settings.connectors.inApps", { name: elsewhere.name })}
    </p>
  ) : (
    <>
      {draft.cannot_start && (
        <div role="alert" className={cn(CARD, "flex items-start gap-3 text-sm")} data-draft-blocked="">
          <HugeiconsIcon icon={Alert02Icon} aria-hidden={true} className="mt-0.5 size-4.5 shrink-0 text-amber-600 dark:text-amber-500" />
          <div className="flex min-w-0 flex-1 flex-col gap-3">
            <span className="text-pretty">{draft.cannot_start}</span>
            {(draft.install_url || onRecheck) && (
              <div className="flex flex-wrap gap-2">
                {draft.install_url && (
                  <Button type="button" size="sm" variant="outline" onClick={() => draft.install_url && openExternalLink(draft.install_url)}>
                    {t("claudeAgent.install")}
                    <HugeiconsIcon icon={ArrowUpRight01Icon} data-icon="inline-end" />
                  </Button>
                )}
                {onRecheck && <Button type="button" size="sm" variant={draft.install_url ? "ghost" : "outline"} onClick={onRecheck}>{t("settings.about.update.checkAgain")}</Button>}
              </div>
            )}
          </div>
        </div>
      )}
      {failure && (
        <ConnectorError>
          <span className="flex min-w-0 flex-col gap-0.5">
            <span>{failure.reason ?? t("settings.connectors.failed")}</span>
            <span className="text-muted-foreground">{t("settings.connectors.nothingAdded")}</span>
          </span>
        </ConnectorError>
      )}
      {draft.exists && keys.length > 0 && <p className="text-sm text-muted-foreground">{t("settings.connectors.alreadyAdded")}</p>}
      {wants === "sign-in" && !draft.use_oauth && <p className="text-sm text-muted-foreground">{t("settings.connectors.signInNeeded")}</p>}
      {blanks.map(({ text, kind }, index) => {
        const id = `draft-blank-${index}`;
        const change = (value: string) => setFill((current) => ({ ...current, [text]: value }));
        if (kind === "folder") {
          return <FolderField key={text} id={id} hint={blanks.filter((blank) => blank.kind === "folder").length > 1 ? text : undefined} focus={index === 0} value={fill[text] ?? ""} onChange={change} />;
        }
        return (
          <FieldRow key={text} stacked id={id} label={text.replace(/^[<{$]+|[>}]+$/g, "")}>
            {kind === "value" ? <SecretInput id={id} value={fill[text] ?? ""} onChange={change} /> : (
              <Input id={id} dir="ltr" spellCheck={false} autoComplete="off" value={fill[text] ?? ""} onChange={(event) => change(event.target.value)} />
            )}
          </FieldRow>
        );
      })}
      {askedWhy && !failure && <p role="status" className="text-center text-sm text-muted-foreground" data-draft-asks="">{askedWhy.reason}</p>}
      {keys.map((key, index) => (
        <FieldRow key={key} stacked id={`${formId}-${index}`} label={key} description={t("settings.connectors.keyHint")}>
          <SecretInput
            id={`${formId}-${index}`}
            value={values[key] ?? ""}
            onChange={(value) => setValues((current) => ({ ...current, [key]: value }))}
          />
        </FieldRow>
      ))}
      {wants === "token" && (
        <FieldRow stacked id="draft-token" label={t("settings.connectors.token")} description={t("settings.connectors.tokenNeeded")}>
          <SecretInput id="draft-token" token value={token} onChange={setToken} />
        </FieldRow>
      )}
      {draft.needs_secret && (
        <FieldRow stacked id="draft-secret" label={t("settings.connectors.secret")}>
          <SecretInput id="draft-secret" value={secret} onChange={setSecret} />
        </FieldRow>
      )}
      {!failure && !askedWhy && facts}
      {skipped.length > 0 && <p className="text-xs whitespace-pre-line text-muted-foreground" data-draft-skipped="">{skipped.join("\n")}</p>}
      <FlowDetails label={t("common.technicalDetails")}>
        {(failure ?? askedWhy)?.log && <Command>{(failure ?? askedWhy)?.log ?? ""}</Command>}
        <FieldRow stacked id={`${formId}-name`} label={t("settings.apiKeys.columnName")}>
          <Input id={`${formId}-name`} value={name} disabled={draft.exists} onChange={(event) => setName(event.target.value)} />
        </FieldRow>
        {(!shownCommand || failure || askedWhy) && <Command>{inPlace(draft.url)}</Command>}
      </FlowDetails>
    </>
  );

  return (
    <form
      id={formId}
      data-add-draft={draft.name}
      className={cn("flex min-w-0 flex-col", inFlow && "flex-1")}
      onSubmit={(event) => {
        event.preventDefault();
        if (busy || elsewhere || !complete) return;
        if (wants === "sign-in") void signIn();
        else void add();
      }}
    >
      {inFlow ? (
        <FlowStep>
          <FlowHead quiet={true} title={title} onBack={busy ? undefined : onDismiss} />
          <FlowHero icon={<AppIcon large={true} connectorId={logo} name={elsewhere?.name ?? shownName} />} title={title} detail={pick?.description} />
          <div className="flex min-w-0 flex-col gap-4">{body}</div>
        </FlowStep>
      ) : (
        <div className="flex min-w-0 flex-col gap-3 pb-3">
          <div className="flex min-w-0 items-center gap-3">
            <AppIcon connectorId={logo} name={shownName} />
            <span className="min-w-0 flex-1 truncate text-sm font-medium">{shownName}</span>
          </div>
          {body}
        </div>
      )}
      <FlowActions
        start={!busy && (failure || askedWhy) ? (
          <Button type="button" variant="ghost" className="-ms-3 text-muted-foreground" onClick={() => void add(true)}>
            {t("settings.connectors.addAnyway")}
          </Button>
        ) : elsewhere ? (
          <Button type="button" variant="ghost" className="-ms-3 text-muted-foreground" onClick={() => setInsists(true)} data-use-server="">
            {t("settings.connectors.useServer")}
          </Button>
        ) : project && !busy ? (
          <label className="flex min-w-0 cursor-pointer items-center gap-2.5 text-sm [overflow-wrap:anywhere]">
            <Checkbox checked={trusted} onCheckedChange={(on) => setTrusted(on === true)} data-draft-trust="" />
            {t("settings.connectors.trustProject", { project })}
          </label>
        ) : undefined}
      >
        {(busy || !inFlow) && <Button type="button" variant="ghost" disabled={step === 1} onClick={cancel}>{t("common.cancel")}</Button>}
        {elsewhere ? (
          <Button key="elsewhere" type="button" variant="primary" onClick={elsewhere.open} data-open-app="">{t("settings.connectors.next")}</Button>
        ) : !busy && (
          <Button type="submit" form={formId} variant="primary" disabled={!complete} data-add-submit="">
            {wants === "sign-in" ? t("settings.connectors.signIn")
              : failure ? t("settings.about.update.retryCheck")
                : draft.exists && keys.length > 0 ? t("settings.connectors.replaceKey")
                  : t(draft.turned_off ? "settings.connectors.add" : "settings.connectors.connect")}
          </Button>
        )}
      </FlowActions>
    </form>
  );
}
