// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import "@/i18n/en/surfaces";
import { Button } from "@/components/ui/button";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog";
import { Input } from "@/components/ui/input";
import { SegmentedTabsList } from "@/components/segmented-tabs";
import { Tabs } from "@/components/ui/tabs";
import { Switch } from "@/components/ui/switch";
import { useScrollFades } from "@/hooks/use-scroll-fades";
import { useT } from "@/i18n";
import { cn } from "@/lib/utils";
import { PlusSignIcon, Search01Icon, Tick02Icon, Upload01Icon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { useNavigate } from "@tanstack/react-router";
import { useEffect, useMemo, useState } from "react";
import { errorMessage } from "@/lib/error-message";
import { toast } from "@/lib/toast";
import { pickCardFiles } from "../actions";
import { addAssistantTemplate, listAssistantTemplates } from "../api";
import { LoadFailed } from "../components/load-failed";
import { Portrait } from "../components/portrait";
import { useCharactersStore } from "../store";
import type { AssistantTemplate } from "../types";

type PickerProps = {
  open: boolean;
  /** start: open a new chat with the pick; add: add the pick to this chat's cast. */
  mode: "start" | "add";
  exclude?: string[];
  /** Only characters or only assistants, with that kind's title and actions. */
  only?: "character" | "assistant";
  onClose: () => void;
  onPick: (ids: string[]) => void;
};

export function CharacterPickerDialog({ open, mode, exclude = [], only, onClose, onPick }: PickerProps) {
  const t = useT();
  const navigate = useNavigate();
  const characters = useCharactersStore((s) => s.characters);
  const order = useCharactersStore((s) => s.order);
  const status = useCharactersStore((s) => s.status);
  const [query, setQuery] = useState("");
  const [multiSelect, setMultiSelect] = useState(mode === "add");
  const [picked, setPicked] = useState<string[]>([]);
  const [kind, setKind] = useState<"all" | "character" | "assistant">(only ?? "all");
  const assistantsOnly = only === "assistant";
  const [templates, setTemplates] = useState<AssistantTemplate[]>([]);
  const [adding, setAdding] = useState<string | null>(null);
  useEffect(() => {
    if (open && templates.length === 0) listAssistantTemplates().then(setTemplates, () => undefined);
  }, [open, templates.length]);

  useEffect(() => {
    if (!open) return;
    setQuery("");
    setKind(only ?? "all");
    setPicked([]);
    setMultiSelect(mode === "add");
    if (useCharactersStore.getState().status !== "ready") void useCharactersStore.getState().refresh().catch(() => undefined);
  }, [open, mode, only]);

  // By content: callers pass a fresh array each render.
  const excludeKey = exclude.join("\u0000");
  const list = useMemo(() => {
    const needle = query.trim().toLowerCase();
    const excluded = new Set(excludeKey ? excludeKey.split("\u0000") : []);
    return order
      .map((id) => characters[id])
      .filter((c) => c && !excluded.has(c.id))
      .filter((c) => kind === "all" || Boolean(c.assistant) === (kind === "assistant"))
      .filter((c) => !needle || c.name.toLowerCase().includes(needle) || c.tags.some((tag) => tag.toLowerCase().includes(needle)));
  }, [order, characters, excludeKey, query, kind]);
  const shownTemplates = useMemo(() => {
    if (kind === "character") return [];
    const needle = query.trim().toLowerCase();
    const owned = new Set(order.map((id) => characters[id]?.name.toLowerCase()));
    return templates.filter(
      (tpl) =>
        !owned.has(tpl.name.toLowerCase()) &&
        (!needle || tpl.name.toLowerCase().includes(needle) || tpl.category.toLowerCase().includes(needle)),
    );
  }, [templates, order, characters, query, kind]);

  async function addTemplate(template: AssistantTemplate) {
    setAdding(template.id);
    try {
      const character = await addAssistantTemplate(template.id);
      useCharactersStore.getState().upsert(character);
      choose(character.id);
    } catch (error) {
      toast.error(t("characters.assistants.addFailed"), { description: errorMessage(error) });
    } finally {
      setAdding(null);
    }
  }

  const hasBoth = useMemo(() => {
    const all = order.map((id) => characters[id]).filter(Boolean);
    return all.some((c) => c.assistant) && all.some((c) => !c.assistant);
  }, [order, characters]);
  const fades = useScrollFades();
  const { refresh } = fades;
  useEffect(() => refresh(), [list.length, refresh]);

  function choose(id: string) {
    if (!multiSelect) {
      onPick([id]);
      return;
    }
    setPicked((current) => (current.includes(id) ? current.filter((x) => x !== id) : [...current, id]));
  }

  // Assistants always have templates to offer.
  const empty = status === "ready" && order.length === 0 && !assistantsOnly;
  return (
    <Dialog open={open} onOpenChange={(next) => !next && onClose()}>
      <DialogContent className="flex max-h-[min(720px,88dvh)] flex-col gap-4 sm:max-w-xl">
        <DialogHeader>
          <DialogTitle>
            {mode === "add"
              ? t("characters.picker.add")
              : assistantsOnly
                ? t("characters.picker.assistantTitle")
                : t("characters.picker.title")}
          </DialogTitle>
          {mode === "start" ? (
            <DialogDescription>
              {assistantsOnly ? t("characters.assistants.description") : t("characters.description")}
            </DialogDescription>
          ) : null}
        </DialogHeader>
        {empty ? (
          <p className="py-6 text-center text-ui-15 text-muted-foreground">{t("characters.picker.empty")}</p>
        ) : (
          <>
            <div className="relative">
              <span className="pointer-events-none absolute left-3.5 top-1/2 -translate-y-1/2 text-muted-foreground">
                <HugeiconsIcon icon={Search01Icon} strokeWidth={1.75} className="size-4" />
              </span>
              <Input
                value={query}
                autoFocus={true}
                onChange={(event) => setQuery(event.target.value)}
                placeholder={assistantsOnly ? t("characters.assistants.search") : t("characters.search")}
                aria-label={assistantsOnly ? t("characters.assistants.search") : t("characters.search")}
                className="h-control rounded-full border-none bg-muted pl-10 shadow-none dark:bg-card"
              />
            </div>
            {hasBoth && !only ? (
              <Tabs value={kind} onValueChange={(value) => setKind(value as typeof kind)}>
                <SegmentedTabsList
                  value={kind}
                  ariaLabel={t("characters.picker.kind")}
                  className="w-auto self-start [&>*]:px-3"
                  options={[
                    { value: "all", label: t("characters.allTags") },
                    { value: "character", label: t("characters.tabs.characters") },
                    { value: "assistant", label: t("characters.tabs.assistants") },
                  ]}
                />
              </Tabs>
            ) : null}
            {mode === "start" && !assistantsOnly ? (
              <label className="flex items-center justify-between gap-3 px-1 text-ui-13 text-muted-foreground">
                {t("characters.picker.group")}
                <Switch checked={multiSelect} onCheckedChange={(next) => { setMultiSelect(next); setPicked([]); }} />
              </label>
            ) : null}
            <ul
              ref={fades.attach}
              onScroll={fades.onScroll}
              className={cn("panel-scroll-fade-action -mx-2 min-h-0 flex-1 overflow-y-auto px-2", fades.className)}
              data-testid="character-picker-list"
            >
              {status === "error" && order.length === 0 ? (
                <li>
                  <LoadFailed compact={true} onRetry={() => void useCharactersStore.getState().refresh().catch(() => undefined)} />
                </li>
              ) : list.length === 0 && shownTemplates.length === 0 ? (
                <li className="py-6 text-center text-ui-14 text-muted-foreground">{t("characters.noMatches")}</li>
              ) : (
                list.map((character) => {
                  const selected = picked.includes(character.id);
                  return (
                    <li key={character.id}>
                      <button
                        type="button"
                        onClick={() => choose(character.id)}
                        aria-pressed={multiSelect ? selected : undefined}
                        className={cn(
                          "flex w-full cursor-pointer items-center gap-3 rounded-xl px-2 py-2 text-left transition-colors hover:bg-muted dark:hover:bg-card",
                          selected && "bg-primary/10 hover:bg-primary/15",
                        )}
                      >
                        <Portrait
                          subject={character}
                          className="size-11 rounded-[14px] text-[0.9rem]"
                        />
                        <span className="min-w-0 flex-1">
                          <span className="block truncate text-ui-15 font-semibold text-foreground">{character.name}</span>
                          <span className="block truncate text-ui-13 text-muted-foreground">
                            {character.tags.slice(0, 4).join(" · ") || character.creator}
                          </span>
                        </span>
                        {multiSelect ? (
                          <span
                            className={cn(
                              "flex size-5 shrink-0 items-center justify-center rounded-full border-2 border-border",
                              selected && "border-primary bg-primary text-primary-foreground",
                            )}
                          >
                            {selected ? <HugeiconsIcon icon={Tick02Icon} strokeWidth={2.4} className="size-3" /> : null}
                          </span>
                        ) : null}
                      </button>
                    </li>
                  );
                })
              )}
              {shownTemplates.length > 0 ? (
                <li className="px-2 pb-1 pt-3 text-ui-12 font-medium text-muted-foreground">{t("characters.assistants.templates")}</li>
              ) : null}
              {shownTemplates.map((template) => (
                <li key={template.id}>
                  <button
                    type="button"
                    disabled={adding !== null}
                    onClick={() => void addTemplate(template)}
                    className="flex w-full cursor-pointer items-center gap-3 rounded-xl px-2 py-2 text-left transition-colors hover:bg-muted disabled:cursor-default disabled:opacity-60 dark:hover:bg-card"
                    data-picker-template={template.id}
                  >
                    <Portrait
                      subject={{ id: null, name: template.name, hasAvatar: false, avatarRev: 0, assistant: template }}
                      className="size-11 rounded-[14px] text-[0.9rem]"
                    />
                    <span className="min-w-0 flex-1">
                      <span className="block truncate text-ui-15 font-semibold text-foreground">{template.name}</span>
                      <span className="block truncate text-ui-13 text-muted-foreground">{template.summary}</span>
                    </span>
                    <HugeiconsIcon icon={PlusSignIcon} strokeWidth={1.75} className="size-4 shrink-0 text-muted-foreground" />
                  </button>
                </li>
              ))}
            </ul>
          </>
        )}
        <DialogFooter className="flex-row flex-wrap items-center gap-2 sm:justify-between">
          <div className="flex gap-1">
            {assistantsOnly ? null : (
              <Button
                variant="ghost"
                size="sm"
                onClick={() => {
                  // The chooser opens inside the click: browsers refuse it after a navigation.
                  pickCardFiles(t);
                  onClose();
                }}
              >
                <HugeiconsIcon icon={Upload01Icon} strokeWidth={1.75} className="size-icon" />
                {t("characters.picker.import")}
              </Button>
            )}
            <Button
              variant="ghost"
              size="sm"
              onClick={() => {
                onClose();
                void navigate({
                  to: "/characters/$characterId/edit",
                  params: { characterId: "new" },
                  search: assistantsOnly ? { assistant: true } : {},
                });
              }}
            >
              <HugeiconsIcon icon={PlusSignIcon} strokeWidth={1.75} className="size-icon" />
              {assistantsOnly ? t("characters.assistants.new") : t("characters.newCharacter")}
            </Button>
          </div>
          {multiSelect ? (
            <Button
              variant="dark"
              disabled={picked.length < (mode === "add" ? 1 : 2)}
              onClick={() => onPick(picked)}
            >
              {mode === "add" ? t("characters.picker.add") : t("characters.picker.startGroup", { count: picked.length })}
            </Button>
          ) : null}
        </DialogFooter>
      </DialogContent>
    </Dialog>
  );
}
