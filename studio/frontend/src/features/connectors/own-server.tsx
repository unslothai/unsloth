// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import "@/i18n/en/surfaces";
import { FlowActions, FlowHead, focusesFields } from "@/components/flow-dialog";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Spinner } from "@/components/ui/spinner";
import { createOwnMcpServer } from "@/features/chat/api/mcp-servers-api";
import { useT } from "@/i18n";
import { type ReactNode, useId, useState } from "react";
import { errorText } from "./connect-draft";
import { ConnectorError } from "./connector-layout";
import { CARD, FolderField } from "./draft-card";

const EXAMPLE = `@mcp.tool
def count_words(text: str) -> int:
    """Count the words in a text."""
    return len(text.split())`;

function Way({ title, hint, error, children, onSubmit }: { title: string; hint: string; error: string | null; children: ReactNode; onSubmit: () => void }) {
  return (
    <form
      className={`${CARD} flex min-w-0 flex-col gap-3`}
      onSubmit={(event) => {
        event.preventDefault();
        onSubmit();
      }}
    >
      <div className="flex flex-col gap-0.5">
        <h3 className="text-sm font-medium">{title}</h3>
        <p className="text-sm text-pretty text-muted-foreground">{hint}</p>
      </div>
      {error && <ConnectorError>{error}</ConnectorError>}
      {children}
    </form>
  );
}

export function OwnServer({ busy, error, onRead, onByHand, onBack }: {
  busy: boolean;
  error: string | null;
  onRead: (text: string) => void;
  onByHand: () => void;
  onBack: () => void;
}) {
  const t = useT();
  const id = useId();
  const [name, setName] = useState("");
  const [place, setPlace] = useState("");
  const [creating, setCreating] = useState(false);
  const [failed, setFailed] = useState<string | null>(null);
  const waiting = busy || creating;

  async function create() {
    if (waiting) return;
    setCreating(true);
    setFailed(null);
    try {
      const { text } = await createOwnMcpServer(name.trim() || t("settings.connectors.ownName"));
      if (text) onRead(text);
    } catch (cause) {
      setFailed(errorText(cause));
    } finally {
      setCreating(false);
    }
  }

  return (
    <div className="flex min-w-0 flex-col gap-4" data-own-server="">
      <FlowHead title={t("settings.connectors.ownServer")} description={t("settings.connectors.ownAbout")} onBack={waiting ? undefined : onBack} />
      <Way title={t("settings.connectors.ownNew")} hint={t("settings.connectors.ownNewHint")} error={failed} onSubmit={() => void create()}>
        <pre dir="ltr" className="overflow-x-auto rounded-xl bg-muted px-3.5 py-3 text-start font-mono text-xs leading-relaxed">{EXAMPLE}</pre>
        <div className="flex min-w-0 flex-wrap gap-2">
          <Input
            autoFocus={focusesFields()} value={name} maxLength={100} disabled={waiting}
            aria-label={t("settings.apiKeys.columnName")} placeholder={t("settings.connectors.ownName")}
            onChange={(event) => setName(event.target.value)} className="min-w-40 flex-1" data-own-name=""
          />
          <Button type="submit" variant="primary" disabled={waiting} data-own-create="">
            {creating && <Spinner className="size-3.5" data-icon="inline-start" />}
            {t("settings.connectors.ownCreate")}
          </Button>
        </div>
      </Way>
      <Way title={t("settings.connectors.ownHave")} hint={t("settings.connectors.ownHaveHint")} error={error} onSubmit={() => place.trim() && !waiting && onRead(place.trim())}>
        <FolderField id={`${id}-place`} label={null} name={t("settings.connectors.ownHave")} focus={false} placeholder="/Users/you/my-server/server.py" value={place} onChange={setPlace} />
        <Button type="submit" variant="outline" className="self-end" disabled={waiting || !place.trim()} data-own-connect="">{t("settings.connectors.next")}</Button>
      </Way>
      <FlowActions
        start={<Button type="button" variant="ghost" size="sm" className="-ms-2 text-muted-foreground" onClick={onByHand} data-add-by-hand="">{t("settings.connectors.byHand")}</Button>}
      />
    </div>
  );
}
