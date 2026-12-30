// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { Button } from "@/components/ui/button";
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu";
import { Spinner } from "@/components/ui/spinner";
import { useEffect, useRef, useState } from "react";
import { toast } from "sonner";
import { changeServerModel, listServerModels } from "./api/providers-api";
import {
  type ServerModels,
  serverModelGroups,
  withLeaving,
} from "./server-models";

const MOVING_POLL_MS = 3000;

export function ConnectionServerModels({
  providerId,
  providerName,
  checkedAt,
}: {
  providerId: string;
  providerName: string;
  checkedAt: number | undefined;
}) {
  const [data, setData] = useState<ServerModels | null>(null);
  const [pending, setPending] = useState<string | null>(null);
  const [leaving, setLeaving] = useState<string | null>(null);
  const [polls, setPolls] = useState(0);
  const latest = useRef(0);
  const { resident, loadable, moving } = serverModelGroups(
    withLeaving(data, leaving),
  );

  // biome-ignore lint/correctness/useExhaustiveDependencies: checkedAt and polls ask again.
  useEffect(() => {
    const request = ++latest.current;
    listServerModels(providerId)
      .catch(() => null)
      .then((next) => {
        if (request === latest.current) setData(next);
      });
  }, [providerId, checkedAt, polls]);

  // Gone, or a new check says what the server lists now.
  // biome-ignore lint/correctness/useExhaustiveDependencies: checkedAt starts afresh.
  useEffect(() => setLeaving(null), [providerId, checkedAt]);
  useEffect(() => {
    if (
      !data?.models.some(
        ({ id, state }) => id === leaving && state !== "unloaded",
      )
    ) {
      setLeaving(null);
    }
  }, [data, leaving]);

  // biome-ignore lint/correctness/useExhaustiveDependencies: every answer arms the next poll.
  useEffect(() => {
    if (!moving || pending !== null) return;
    const timer = window.setTimeout(
      () => setPolls((count) => count + 1),
      MOVING_POLL_MS,
    );
    return () => window.clearTimeout(timer);
  }, [moving, pending, data]);

  async function change(action: "load" | "unload", model: string) {
    setPending(model);
    try {
      const next = await changeServerModel(providerId, action, model);
      // Also drops a list asked for during the action, which may show the state before it.
      latest.current++;
      setData(next);
      const row = next.models.find(({ id }) => id === model);
      setLeaving(row?.state === "unloading" ? model : null);
    } catch (error) {
      toast.error(`Failed to ${action} ${model}`, {
        description: error instanceof Error ? error.message : undefined,
      });
      setPolls((count) => count + 1);
    } finally {
      setPending(null);
    }
  }

  if (!data?.server) return null;
  const loadingFromMenu =
    pending !== null && loadable.some(({ id }) => id === pending);
  return (
    <div
      data-server-models={data.server}
      className="col-span-full flex min-w-0 flex-wrap items-center gap-x-2 gap-y-1.5 pl-7.5 text-xs text-muted-foreground"
    >
      <span className="shrink-0">
        {resident.length > 0 ? "In memory" : "No model in memory"}
      </span>
      {resident.map(({ id, state }) => (
        <span
          key={id}
          className="flex min-w-0 max-w-full items-center gap-1 rounded-full border border-border/70 py-0.5 pr-0.5 pl-2"
        >
          <span className="truncate text-foreground/80" title={id}>
            {id}
          </span>
          {state === "loaded" && pending !== id ? (
            <Button
              type="button"
              size="sm"
              variant="ghost"
              className="h-5 shrink-0 px-1.5 text-ui-11 hover:text-foreground"
              disabled={pending !== null}
              onClick={() => void change("unload", id)}
              aria-label={`Unload ${id} from ${providerName}`}
            >
              Unload
            </Button>
          ) : (
            <span className="flex shrink-0 items-center gap-1 px-1.5 text-ui-11">
              <Spinner className="size-3" />
              {state === "loading" ? "Loading" : "Unloading"}
            </span>
          )}
        </span>
      ))}
      {loadable.length > 0 ? (
        <DropdownMenu>
          <DropdownMenuTrigger asChild={true}>
            <Button
              type="button"
              size="sm"
              variant="ghost"
              className="h-6 min-w-0 max-w-full px-2 text-ui-11 hover:text-foreground"
              disabled={pending !== null}
              aria-label={`Load a model on ${providerName}`}
            >
              {loadingFromMenu ? (
                <>
                  <Spinner className="size-3" />
                  <span className="truncate">Loading {pending}</span>
                </>
              ) : (
                "Load a model"
              )}
            </Button>
          </DropdownMenuTrigger>
          <DropdownMenuContent
            align="start"
            className="max-h-[min(--spacing(80),var(--radix-dropdown-menu-content-available-height))] w-80"
          >
            {loadable.map(({ id, state }) => (
              <DropdownMenuItem
                key={id}
                title={id}
                onSelect={() => void change("load", id)}
              >
                <span className="truncate">{id}</span>
                {state === "failed" ? (
                  <span className="ml-auto shrink-0 text-ui-11 text-destructive">
                    Failed last time
                  </span>
                ) : null}
              </DropdownMenuItem>
            ))}
          </DropdownMenuContent>
        </DropdownMenu>
      ) : null}
    </div>
  );
}
