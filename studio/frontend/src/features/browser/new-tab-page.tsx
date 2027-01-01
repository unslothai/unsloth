// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { displayDay, useTimeFormat, useTimeZone, withTimeFormat } from "@/lib/time-format";
import { ChevronDownStandardIcon, ChevronUpStandardIcon } from "@/lib/chevron-icons";
import { useLocale, useT } from "@/i18n";
import { cn } from "@/lib/utils";
import { TrashIcon } from "@/lib/hugeicons-derived";
import {
  Cancel01Icon,
  MoreHorizontalIcon,
  Telescope02Icon,
  ViewOffSlashIcon,
} from "@hugeicons/core-free-icons";
import { HugeiconsIcon, type IconSvgElement } from "@hugeicons/react";
import { Fragment, type ReactNode, useContext, useEffect, useId, useMemo, useState } from "react";
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuSeparator,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu";
import { Switch } from "@/components/ui/switch";
import { CursorInWindowIcon } from "@/lib/browser-use-icon";
import { displayAddress, hostOf } from "./address";
import { useBrowserAgentStore } from "./agent/agent-store";
import { useBrowserAgentDisabled } from "./agent/composer-toggle";
import { type HistoryItem, useBrowserHistoryStore } from "./history-store";
import { CONTEXT_MENU, LinkContextMenu, MenuRow, useLinkActions } from "./link-context-menu";
import { prepareBlocklists } from "./blocklists";
import { useNativeBrowser } from "./native-support";
import { usePanelPrefs } from "./panel-prefs";
import { useBrowserPrefsStore } from "./prefs-store";
import { SiteFavicon } from "./site-favicon";
import { useBrowserStore } from "./store";
import { NewTabSearchContext } from "./new-tab-search";
import { SurfaceLaunchers } from "./surface-tab";

type Site = { title: string; url: string; icon?: string };

// Unsloth's sites have no /favicon.ico, so they use Studio's own sticker.
const UNSLOTH_SITES: Site[] = [
  { title: "Unsloth", url: "https://unsloth.ai", icon: "/sticker.png" },
  {
    title: "Unsloth Docs",
    url: "https://unsloth.ai/docs",
    icon: "/sticker.png",
  },
];

const OTHER_SITES: Site[] = [
  {
    title: "Unsloth on GitHub",
    url: "https://github.com/unslothai/unsloth",
    icon: "https://github.com/fluidicon.png",
  },
  { title: "Hugging Face", url: "https://huggingface.co/unsloth" },
];

const KNOWN_SITES = [...UNSLOTH_SITES, ...OTHER_SITES];

// The proxied view keeps the docs; the unsloth.ai home page stays blocked.
const PROXIED_SITES: Site[] = [
  { title: "Unsloth Docs", url: "https://unsloth.ai/docs", icon: "/sticker.png" },
  ...OTHER_SITES,
];

/** One suggestion per host, except the docs, which share unsloth.ai with the home page. */
function siteKey(url: string): string {
  const host = hostOf(url);
  if (host === "docs.unsloth.ai") return "unsloth.ai/docs";
  if (host !== "unsloth.ai") return host;
  try {
    return /^\/docs(?:\/|$)/.test(new URL(url).pathname)
      ? "unsloth.ai/docs"
      : host;
  } catch {
    return host;
  }
}

const SUGGESTED_COUNT = 4;
const RECENTS_PER_PAGE = 5;

/** Most visited sites first, topped up with the defaults, leaving out the ones taken off. */
function suggestedSites(
  history: HistoryItem[],
  hidden: readonly string[],
  defaults: Site[],
): Site[] {
  const byHost = new Map<string, { site: Site; visits: number }>();
  for (const item of history) {
    const host = siteKey(item.url);
    const seen = byHost.get(host);
    if (seen) seen.visits += 1;
    else {
      const icon = KNOWN_SITES.find(
        (site) => siteKey(site.url) === host,
      )?.icon;
      byHost.set(host, {
        site: { title: item.title || host, url: item.url, icon },
        visits: 1,
      });
    }
  }
  const sites = [...byHost.values()]
    .filter((site) => site.visits > 1)
    .sort((a, b) => b.visits - a.visits)
    .map((site) => site.site);
  const hosts = new Set(sites.map((site) => siteKey(site.url)));
  for (const site of defaults)
    if (!hosts.has(siteKey(site.url))) sites.push(site);
  const off = new Set(hidden.map((key) => siteKey(`https://${key}`)));
  return sites
    .filter((site) => !off.has(siteKey(site.url)))
    .slice(0, SUGGESTED_COUNT);
}

function recentPages(history: HistoryItem[]): HistoryItem[] {
  const seen = new Set<string>();
  return history.filter((item) => !seen.has(item.url) && seen.add(item.url));
}

function SiteIcon({ site }: { site: Site }) {
  return (
    <SiteFavicon
      url={site.url}
      icon={site.icon}
      className="size-9 rounded-md"
      fallbackClassName="size-9 text-foreground"
    />
  );
}

function SuggestedSite({ site, tabId }: { site: Site; tabId: string }) {
  const t = useT();
  const { navigate } = useBrowserStore.getState();
  const remove = () =>
    useBrowserPrefsStore.getState().hideSuggestion(siteKey(site.url));
  return (
    <LinkContextMenu
      url={site.url}
      tabId={tabId}
      extra={
        <MenuRow icon={ViewOffSlashIcon} onSelect={remove}>
          {t("browser.suggestedMenu.remove")}
        </MenuRow>
      }
    >
      <div className="group/site relative min-w-0">
        <button
          type="button"
          title={`${site.title}\n${site.url}`}
          onClick={() => navigate(tabId, { url: site.url })}
          className="flex w-full min-w-0 cursor-pointer flex-col items-center gap-4 rounded-xl px-2 pb-4 pt-5 transition-colors hover:bg-[color-mix(in_oklab,var(--foreground)_calc(4%*var(--contrast-wash-gain,1)),transparent)] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring group-data-[state=open]/site:bg-[color-mix(in_oklab,var(--foreground)_calc(4%*var(--contrast-wash-gain,1)),transparent)]"
        >
          <SiteIcon site={site} />
          <span className="w-full truncate text-center text-ui-15 text-foreground">
            {site.title}
          </span>
        </button>
        <button
          type="button"
          aria-label={t("browser.suggestedMenu.remove")}
          title={t("browser.suggestedMenu.remove")}
          onClick={remove}
          className="absolute right-1.5 top-1.5 flex size-6 cursor-pointer items-center justify-center rounded-full text-muted-foreground opacity-0 transition-opacity hover:bg-[color-mix(in_oklab,var(--foreground)_calc(8%*var(--contrast-wash-gain,1)),transparent)] hover:text-foreground focus-visible:opacity-100 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring group-hover/site:opacity-100 pointer-coarse:opacity-100"
        >
          <HugeiconsIcon
            icon={Cancel01Icon}
            strokeWidth={1.75}
            className="size-3.5"
          />
        </button>
      </div>
    </LinkContextMenu>
  );
}

function RecentPage({
  item,
  tabId,
  when,
  onRemove,
}: {
  item: HistoryItem;
  tabId: string;
  when: string;
  onRemove: () => void;
}) {
  const t = useT();
  const [menuOpen, setMenuOpen] = useState(false);
  const [dotsFocused, setDotsFocused] = useState(false);
  const groups = useLinkActions(item.url, tabId);
  const title = item.title || hostOf(item.url);
  return (
    <LinkContextMenu
      url={item.url}
      tabId={tabId}
      extra={
        <MenuRow icon={TrashIcon} onSelect={onRemove}>
          {t("browser.pages.removeFromHistory")}
        </MenuRow>
      }
    >
      <div
        data-active={menuOpen || dotsFocused || undefined}
        className="group/recent relative min-w-0 rounded-md transition-colors hover:bg-[color-mix(in_oklab,var(--foreground)_calc(4%*var(--contrast-wash-gain,1)),transparent)] data-[state=open]:bg-[color-mix(in_oklab,var(--foreground)_calc(4%*var(--contrast-wash-gain,1)),transparent)] data-active:bg-[color-mix(in_oklab,var(--foreground)_calc(4%*var(--contrast-wash-gain,1)),transparent)]"
      >
        <button
          type="button"
          title={item.url}
          onClick={() => useBrowserStore.getState().navigate(tabId, { url: item.url })}
          className="flex w-full min-w-0 cursor-pointer items-center gap-4 rounded-md px-3 py-3 text-start focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring in-data-browser-floating:py-1.5 pointer-coarse:pe-12"
        >
          <span className="flex size-10 shrink-0 items-center justify-center rounded-md bg-[color-mix(in_oklab,var(--foreground)_calc(6%*var(--contrast-wash-gain,1)),transparent)]">
            <SiteFavicon
              url={item.url}
              className="size-5 rounded-[4px]"
              fallbackClassName="size-5 text-muted-foreground"
            />
          </span>
          <span className="min-w-0 flex-1">
            <span className="block truncate text-ui-15 text-foreground">
              {title}
            </span>
            <span className="block truncate text-ui-13 text-muted-foreground">
              {displayAddress(item.url, true)}
            </span>
          </span>
          <span className="shrink-0 text-ui-13 tabular-nums text-muted-foreground pointer-fine:group-hover/recent:opacity-0 pointer-fine:group-data-active/recent:opacity-0">
            {when}
          </span>
        </button>
        <DropdownMenu open={menuOpen} onOpenChange={setMenuOpen}>
          <DropdownMenuTrigger asChild={true}>
            <button
              type="button"
              aria-label={t("browser.pages.pageActions", { title })}
              onFocus={(event) => setDotsFocused(event.currentTarget.matches(":focus-visible"))}
              onBlur={() => setDotsFocused(false)}
              className="absolute inset-y-0 end-2 my-auto flex size-8 cursor-pointer items-center justify-center rounded-full text-muted-foreground opacity-0 hover:bg-[color-mix(in_oklab,var(--foreground)_calc(8%*var(--contrast-wash-gain,1)),transparent)] hover:text-foreground focus-visible:opacity-100 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring group-hover/recent:opacity-100 data-[state=open]:text-foreground data-[state=open]:opacity-100 pointer-coarse:opacity-100"
            >
              <HugeiconsIcon
                icon={MoreHorizontalIcon}
                strokeWidth={2}
                className="size-4"
              />
            </button>
          </DropdownMenuTrigger>
          <DropdownMenuContent align="end" className={CONTEXT_MENU}>
            {groups.map((group) => (
              <Fragment key={group[0].label}>
                {group.map(({ icon, label, onSelect }) => (
                  <DropdownMenuItem key={label} onSelect={onSelect}>
                    <HugeiconsIcon icon={icon} strokeWidth={1.75} className="size-icon" />
                    {label}
                  </DropdownMenuItem>
                ))}
                <DropdownMenuSeparator />
              </Fragment>
            ))}
            <DropdownMenuItem onSelect={onRemove}>
              <HugeiconsIcon icon={TrashIcon} strokeWidth={1.75} className="size-icon" />
              {t("browser.pages.removeFromHistory")}
            </DropdownMenuItem>
          </DropdownMenuContent>
        </DropdownMenu>
      </div>
    </LinkContextMenu>
  );
}

function SectionTitle({
  children,
  actions,
}: { children: string; actions?: ReactNode }) {
  return (
    <div className="flex h-8 items-center justify-between ps-1">
      <h2 className="text-ui-14 text-muted-foreground">{children}</h2>
      {actions}
    </div>
  );
}

/** The composer's Browser use switch: the same store, so its pill shows as soon as this is on. */
function BrowserUseToggle() {
  const t = useT();
  const id = useId();
  const disabled = useBrowserAgentDisabled();
  const enabled = useBrowserAgentStore((state) => state.enabled);
  return (
    <label
      htmlFor={id}
      className={cn(
        "flex min-w-0 items-center gap-3 rounded-[18px] bg-[color-mix(in_oklab,var(--foreground)_calc(5%*var(--contrast-wash-gain,1)),transparent)] px-4 py-3",
        disabled ? "cursor-default" : "cursor-pointer",
      )}
    >
      <HugeiconsIcon
        icon={CursorInWindowIcon}
        strokeWidth={1.75}
        className="size-[calc(18px*var(--ui-space-scale,1))] shrink-0 text-foreground"
      />
      <span className="min-w-0 flex-1">
        <span className="block text-ui-15 text-foreground">
          {t("browser.browserUse.label")}
        </span>
        <span className="block text-ui-13 text-muted-foreground">
          {t(
            disabled
              ? "browser.browserUse.unavailable"
              : "browser.browserUse.description",
          )}
        </span>
      </span>
      <Switch
        id={id}
        checked={enabled && !disabled}
        disabled={disabled}
        onCheckedChange={(on) => useBrowserAgentStore.getState().setEnabled(on)}
      />
    </label>
  );
}

function OpenResearchToggle() {
  const t = useT();
  const id = useId();
  const on = usePanelPrefs((state) => state.openResearchOnStart);
  return (
    <label
      htmlFor={id}
      className="flex min-w-0 cursor-pointer items-center gap-3 rounded-[18px] bg-[color-mix(in_oklab,var(--foreground)_calc(5%*var(--contrast-wash-gain,1)),transparent)] px-4 py-3"
    >
      <HugeiconsIcon
        icon={Telescope02Icon}
        strokeWidth={1.75}
        className="size-[calc(18px*var(--ui-space-scale,1))] shrink-0 text-foreground"
      />
      <span className="min-w-0 flex-1">
        <span className="block text-ui-15 text-foreground">
          {t("browser.surfaces.openResearch")}
        </span>
        <span className="block text-ui-13 text-muted-foreground">
          {t("browser.surfaces.openResearchDescription")}
        </span>
      </span>
      <Switch
        id={id}
        checked={on}
        onCheckedChange={(next) => usePanelPrefs.getState().setOpenResearchOnStart(next)}
      />
    </label>
  );
}

function PageButton({
  label,
  icon,
  disabled,
  onClick,
}: {
  label: string;
  icon: IconSvgElement;
  disabled: boolean;
  onClick: () => void;
}) {
  return (
    <button
      type="button"
      aria-label={label}
      disabled={disabled}
      onClick={onClick}
      className="flex size-8 cursor-pointer items-center justify-center rounded-full text-muted-foreground transition-colors hover:bg-[color-mix(in_oklab,var(--foreground)_calc(6%*var(--contrast-wash-gain,1)),transparent)] hover:text-foreground disabled:cursor-default disabled:opacity-35 disabled:hover:bg-transparent"
    >
      <HugeiconsIcon icon={icon} strokeWidth={1.75} className="size-4.5" />
    </button>
  );
}

export function NewTabPage({ tabId, web = false }: { tabId: string; web?: boolean }) {
  const t = useT();
  const Search = useContext(NewTabSearchContext);
  const locale = useLocale();
  const history = useBrowserHistoryStore((state) => state.history);
  const [page, setPage] = useState(0);
  const hidden = useBrowserPrefsStore((state) => state.hiddenSuggestions);
  const showSuggested = useBrowserPrefsStore((state) => state.showSuggestedSites);
  const showRecents = useBrowserPrefsStore((state) => state.showRecentPages);
  // Cloudflare blocks the Unsloth home page in the proxied view, so only native views suggest it.
  const native = useNativeBrowser((state) => state.enabled);
  useEffect(prepareBlocklists, []);
  const sites = useMemo(
    () => suggestedSites(history, hidden, native ? KNOWN_SITES : PROXIED_SITES),
    [history, hidden, native],
  );
  const recents = useMemo(() => recentPages(history), [history]);
  // A recent stands for its page, so taking it off takes every visit to that page.
  const removeFromHistory = (url: string) =>
    useBrowserHistoryStore
      .getState()
      .removeVisits(
        new Set(
          history.filter((item) => item.url === url).map((item) => item.id),
        ),
      );
  const pages = Math.max(1, Math.ceil(recents.length / RECENTS_PER_PAGE));
  const shownPage = Math.min(page, pages - 1);
  const shown = recents.slice(
    shownPage * RECENTS_PER_PAGE,
    (shownPage + 1) * RECENTS_PER_PAGE,
  );
  const clock = useTimeFormat();
  const zone = useTimeZone();
  // biome-ignore lint/correctness/useExhaustiveDependencies: clock and zone are the triggers.
  const timeFormat = useMemo(
    () => new Intl.DateTimeFormat(locale, withTimeFormat({ timeStyle: "short" }, locale)),
    [locale, clock, zone],
  );
  const dateFormat = useMemo(
    () => new Intl.DateTimeFormat(locale, { month: "short", day: "numeric" }),
    [locale],
  );
  const today = displayDay(new Date().getTime()).toDateString();
  const when = (time: number) =>
    displayDay(time).toDateString() === today
      ? timeFormat.format(time)
      : dateFormat.format(displayDay(time));

  const suggestedSection =
    showSuggested && sites.length > 0 ? (
      <section className="flex flex-col gap-2.5 in-data-browser-floating:gap-1">
        <SectionTitle>{t("browser.suggested")}</SectionTitle>
        <div className="grid grid-cols-2 gap-2 sm:grid-cols-4">
          {sites.map((site) => (
            <SuggestedSite key={site.url} site={site} tabId={tabId} />
          ))}
        </div>
      </section>
    ) : null;
  const recentsSection =
    showRecents && recents.length > 0 ? (
      <section className="flex flex-col gap-2.5 in-data-browser-floating:gap-1">
        <SectionTitle
          actions={
            <div className="flex items-center gap-1">
              <PageButton
                label={t("browser.recentNewer")}
                icon={ChevronUpStandardIcon}
                disabled={shownPage === 0}
                onClick={() => setPage(shownPage - 1)}
              />
              <PageButton
                label={t("browser.recentOlder")}
                icon={ChevronDownStandardIcon}
                disabled={shownPage >= pages - 1}
                onClick={() => setPage(shownPage + 1)}
              />
            </div>
          }
        >
          {t("browser.recents")}
        </SectionTitle>
        <div className="flex flex-col gap-1">
          {shown.map((item) => (
            <RecentPage
              key={item.id}
              item={item}
              tabId={tabId}
              when={when(item.visitedAt)}
              onRemove={() => removeFromHistory(item.url)}
            />
          ))}
        </div>
      </section>
    ) : null;
  const visited = recentsSection !== null;
  // The floating window has no toolbar.
  const underAddressBar = useBrowserStore((state) => web && !state.floating);

  return (
    <div className="size-full overflow-auto">
      <div className={cn("mx-auto flex w-full max-w-3xl flex-col gap-10 px-6 pb-10", web ? "pt-10" : "pt-8", "in-data-browser-floating:gap-5 in-data-browser-floating:px-4 in-data-browser-floating:pb-5 in-data-browser-floating:pt-4")}>
        {underAddressBar ? null : (
          <div className="flex flex-col gap-8 in-data-browser-floating:gap-4">
            {Search ? <Search tabId={tabId} /> : null}
            {web ? null : (
              <SurfaceLaunchers
                tabId={tabId}
                title={t("browser.surfaces.open")}
              />
            )}
          </div>
        )}
        {visited ? recentsSection : suggestedSection}
        {visited ? suggestedSection : null}
        <div className="flex flex-col gap-2">
          <BrowserUseToggle />
          {web ? null : <OpenResearchToggle />}
        </div>
      </div>
    </div>
  );
}
