// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import "@/i18n/en/surfaces";
import { FlowActions, FlowHead, focusesFields } from "@/components/flow-dialog";
import { SegmentedControl } from "@/components/segmented-control";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Spinner } from "@/components/ui/spinner";
import { createOwnMcpServer } from "@/features/chat/api/mcp-servers-api";
import { useT } from "@/i18n";
import { useId, useState } from "react";
import { errorText } from "./connect-draft";
import { ConnectorError, FieldRow } from "./connector-layout";
import { FolderField } from "./draft-card";

const EXAMPLE = `@mcp.tool
def count_words(text: str) -> int:
    """Count the words in a text."""
    return len(text.split())`;

export function OwnServer({ busy, error, onRead, onByHand, onBack }: {
  busy: boolean;
  error: string | null;
  onRead: (text: string) => void;
  onByHand: () => void;
  onBack: () => void;
}) {
  const t = useT();
  const id = useId();
  const [way, setWay] = useState<"new" | "have">("new");
  const [asked, setAsked] = useState(way);
  const [name, setName] = useState("");
  const [place, setPlace] = useState("");
  const [creating, setCreating] = useState(false);
  const [failed, setFailed] = useState<string | null>(null);
  const waiting = busy || creating;
  const starting = way === "new";
  const problem = asked === way ? failed ?? error : null;

  function submit() {
    if (waiting || !starting && !place.trim()) return;
    setAsked(way);
    setFailed(null);
    if (starting) void create();
    else onRead(place.trim());
  }

  async function create() {
    setCreating(true);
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
    <div className="flex min-w-0 flex-col gap-6" data-own-server="">
      <FlowHead title={t("settings.connectors.ownServer")} description={t("settings.connectors.ownAbout")} onBack={waiting ? undefined : onBack} />
      <SegmentedControl
        ariaLabel={t("settings.connectors.ownServer")} value={way} onValueChange={setWay}
        options={[
          { value: "new", label: t("settings.connectors.ownNew"), disabled: waiting },
          { value: "have", label: t("settings.connectors.ownHave"), disabled: waiting },
        ]}
      />
      <form
        id={`${id}-form`}
        className="flex min-w-0 flex-col gap-5"
        onSubmit={(event) => {
          event.preventDefault();
          submit();
        }}
      >
        {starting ? (
          <>
            <FieldRow stacked={true} id={`${id}-name`} label={t("settings.apiKeys.columnName")}>
              <Input
                id={`${id}-name`} autoFocus={focusesFields()} value={name} maxLength={100} disabled={waiting} autoComplete="off"
                placeholder={t("settings.connectors.ownName")} onChange={(event) => setName(event.target.value)} data-own-name=""
              />
            </FieldRow>
            <div className="flex min-w-0 flex-col gap-2">
              <pre dir="ltr" className="overflow-x-auto rounded-2xl border border-border/70 px-4.5 py-4 text-start font-mono text-xs leading-relaxed">{EXAMPLE}</pre>
              <p className="text-xs text-pretty text-muted-foreground">{t("settings.connectors.ownNewHint")}</p>
            </div>
          </>
        ) : (
          <FolderField id={`${id}-place`} label={null} name={t("settings.connectors.ownHave")} hint={t("settings.connectors.ownHaveHint")} focus={true} placeholder="/Users/you/my-server/server.py" value={place} onChange={setPlace} />
        )}
        {problem && <ConnectorError>{problem}</ConnectorError>}
      </form>
      <FlowActions
        start={<Button type="button" variant="ghost" size="sm" className="-ms-2 text-muted-foreground" onClick={onByHand} data-add-by-hand="">{t("settings.connectors.byHand")}</Button>}
      >
        <Button type="submit" form={`${id}-form`} variant="primary" disabled={waiting || !starting && !place.trim()} data-own-submit={way}>
          {waiting && <Spinner className="size-3.5" data-icon="inline-start" />}
          {t(starting ? "settings.connectors.ownCreate" : "settings.connectors.next")}
        </Button>
      </FlowActions>
    </div>
  );
}
