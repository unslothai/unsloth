// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { Button } from "@/components/ui/button";
import { Dialog, DialogContent, DialogDescription, DialogHeader, DialogTitle } from "@/components/ui/dialog";
import { Input } from "@/components/ui/input";
import { useScrollFades } from "@/hooks/use-scroll-fades";
import { useT } from "@/i18n";
import { errorMessage } from "@/lib/error-message";
import { toast } from "@/lib/toast";
import { cn } from "@/lib/utils";
import { Search01Icon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { useEffect, useMemo, useState } from "react";
import { useOpenCharacterChat } from "../actions";
import { addAssistantTemplate, listAssistantTemplates } from "../api";
import { useCharactersStore } from "../store";
import type { AssistantTemplate } from "../types";
import { LoadFailed } from "./load-failed";
import { Portrait } from "./portrait";

/** Bundled assistants by category; adding one copies it into the library, where it can be edited like any other. */
export function AssistantTemplatesDialog({ open, onClose }: { open: boolean; onClose: () => void }) {
  const t = useT();
  const [templates, setTemplates] = useState<AssistantTemplate[] | null>(null);
  const [failed, setFailed] = useState(false);
  const [query, setQuery] = useState("");
  const [category, setCategory] = useState<string | null>(null);
  // Template id to the character it was added as, so its button can open a chat instead.
  const [added, setAdded] = useState<Record<string, string>>({});
  const [adding, setAdding] = useState<string | null>(null);
  const { open: openChat, starting } = useOpenCharacterChat();
  const fades = useScrollFades();

  function load() {
    setFailed(false);
    listAssistantTemplates().then(setTemplates, () => setFailed(true));
  }
  useEffect(() => {
    if (open && templates === null) load();
  }, [open, templates]);
  useEffect(() => {
    if (!open) return;
    setQuery("");
    setCategory(null);
  }, [open]);

  const categories = useMemo(() => [...new Set((templates ?? []).map((tpl) => tpl.category).filter(Boolean))], [templates]);
  const shown = useMemo(() => {
    const needle = query.trim().toLowerCase();
    return (templates ?? []).filter(
      (tpl) =>
        (!category || tpl.category === category) &&
        (!needle || tpl.name.toLowerCase().includes(needle) || tpl.summary.toLowerCase().includes(needle) || tpl.category.toLowerCase().includes(needle)),
    );
  }, [templates, query, category]);
  const { refresh } = fades;
  useEffect(() => refresh(), [shown.length, refresh]);

  async function add(template: AssistantTemplate) {
    setAdding(template.id);
    try {
      const character = await addAssistantTemplate(template.id);
      useCharactersStore.getState().upsert(character);
      setAdded((current) => ({ ...current, [template.id]: character.id }));
      toast.success(t("characters.assistants.added", { name: character.name }));
    } catch (error) {
      toast.error(t("characters.assistants.addFailed"), { description: errorMessage(error) });
    } finally {
      setAdding(null);
    }
  }

  return (
    <Dialog open={open} onOpenChange={(next) => !next && onClose()}>
      <DialogContent className="flex max-h-[min(760px,88dvh)] flex-col gap-4 sm:max-w-2xl" data-testid="assistant-templates">
        <DialogHeader>
          <DialogTitle>{t("characters.assistants.templatesTitle")}</DialogTitle>
          <DialogDescription>{t("characters.assistants.templatesBody")}</DialogDescription>
        </DialogHeader>
        <div className="relative">
          <span className="pointer-events-none absolute left-3.5 top-1/2 -translate-y-1/2 text-muted-foreground">
            <HugeiconsIcon icon={Search01Icon} strokeWidth={1.75} className="size-4" />
          </span>
          <Input
            value={query}
            onChange={(event) => setQuery(event.target.value)}
            placeholder={t("characters.assistants.search")}
            aria-label={t("characters.assistants.search")}
            className="h-control rounded-full border-none bg-muted pl-10 shadow-none dark:bg-card"
          />
        </div>
        {categories.length > 1 ? (
          <div className="flex flex-wrap gap-1.5">
            {[null, ...categories].map((value) => (
              <button
                key={value ?? "all"}
                type="button"
                aria-pressed={category === value}
                onClick={() => setCategory(value)}
                className={cn(
                  "inline-flex h-7 cursor-pointer items-center rounded-full px-3 text-ui-13 font-medium transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring",
                  category === value ? "bg-foreground text-background" : "bg-muted text-muted-foreground hover:text-foreground dark:bg-card",
                )}
              >
                {value ?? t("characters.allTags")}
              </button>
            ))}
          </div>
        ) : null}
        <ul
          ref={fades.attach}
          onScroll={fades.onScroll}
          className={cn("panel-scroll-fade-action -mx-2 grid min-h-0 flex-1 gap-1 overflow-y-auto px-2 sm:grid-cols-2", fades.className)}
        >
          {failed ? (
            <li className="sm:col-span-2">
              <LoadFailed compact={true} onRetry={load} />
            </li>
          ) : templates === null ? null : shown.length === 0 ? (
            <li className="py-6 text-center text-ui-14 text-muted-foreground sm:col-span-2">{t("characters.noMatches")}</li>
          ) : (
            shown.map((template) => {
              const characterId = added[template.id];
              return (
                <li key={template.id} className="flex items-start gap-3 rounded-2xl p-2.5 hover:bg-muted/70 dark:hover:bg-card" data-template={template.id}>
                  <Portrait
                    subject={{ id: null, name: template.name, hasAvatar: false, avatarRev: 0, assistant: template }}
                    className="size-11 rounded-[14px] text-[1.15rem]"
                  />
                  <span className="flex min-w-0 flex-1 flex-col gap-0.5">
                    <span className="flex items-baseline gap-2">
                      <span className="truncate text-ui-15 font-semibold text-foreground">{template.name}</span>
                      <span className="shrink-0 text-ui-12 text-muted-foreground">{template.category}</span>
                    </span>
                    <span className="line-clamp-2 text-ui-13 leading-snug text-muted-foreground">{template.summary}</span>
                  </span>
                  <Button
                    size="sm"
                    variant={characterId ? "primary" : "outline"}
                    className="shrink-0 rounded-full"
                    disabled={adding === template.id || (Boolean(characterId) && starting)}
                    onClick={() => {
                      if (!characterId) return void add(template);
                      onClose();
                      void openChat([characterId]);
                    }}
                  >
                    {characterId ? t("characters.chatAction") : t("characters.assistants.add")}
                  </Button>
                </li>
              );
            })
          )}
        </ul>
      </DialogContent>
    </Dialog>
  );
}
