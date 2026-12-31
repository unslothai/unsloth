// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

/** Agent permissions */

export type BrowsingRule = "allow" | "ask" | "block";
export type ActionsRule = "ask" | "allow";
export type DownloadsRule = "ask" | "allow" | "block";
export type UnlabelledRule = "ask" | "allow";
export type ScriptsRule = "ask" | "allow";
export type SiteRule = {
  browsing: BrowsingRule;
  actions: ActionsRule;
  downloads: DownloadsRule;
  unlabelled: UnlabelledRule;
  scripts: ScriptsRule;
  hostOnly?: boolean;
};
export type AgentPermissions = { defaults: SiteRule; sites: Record<string, SiteRule> };
export type HistoryAccess = "ask" | "allow" | "never";
/** Script approval is the only check: never default to `allow`. */
export type ScriptAccess = "ask" | "allow" | "never";

export const DEFAULT_RULE: SiteRule = { browsing: "ask", actions: "ask", downloads: "ask", unlabelled: "ask", scripts: "ask" };
export const DEFAULT_PERMISSIONS: AgentPermissions = { defaults: DEFAULT_RULE, sites: {} };
export const MAX_SITE_RULES = 200;

const HOST_RE = /^(\*\.)?([a-z0-9-]+\.)*[a-z0-9-]+$/;

export function normalizeSitePattern(input: string): string | null {
  let value = input.trim().toLowerCase();
  if (!value) return null;
  const wildcard = value.startsWith("*.");
  if (wildcard) value = value.slice(2);
  try {
    value = new URL(/^[a-z][a-z0-9+.-]*:\/\//.test(value) ? value : `https://${value}`).hostname;
  } catch {
    return null;
  }
  value = value.replace(/^www\./, "").replace(/\.$/, "");
  const pattern = wildcard ? `*.${value}` : value;
  return value.includes(".") && value.length <= 253 && HOST_RE.test(pattern) ? pattern : null;
}

function hostOf(url: string): string {
  try {
    return new URL(url).hostname.toLowerCase().replace(/\.+$/, "").replace(/^www\./, "");
  } catch {
    return "";
  }
}

export function patternMatches(pattern: string, host: string): boolean {
  if (pattern.startsWith("*.")) return host.endsWith(pattern.slice(1));
  return host === pattern || host.endsWith(`.${pattern}`);
}

export function ruleCovers(pattern: string, rule: SiteRule | undefined, host: string): boolean {
  return Boolean(host) && patternMatches(pattern, host) && (host === pattern || !rule?.hostOnly);
}

// Specificity ties go to the wildcard.
const specificity = (pattern: string) => pattern.replace("*.", "").length * 2 + (pattern.startsWith("*.") ? 1 : 0);

export function ruleFor(url: string, permissions: AgentPermissions): { rule: SiteRule; site: string | null } {
  const host = hostOf(url);
  let best: string | null = null;
  for (const pattern of Object.keys(permissions.sites)) {
    if (ruleCovers(pattern, permissions.sites[pattern], host) && (!best || specificity(pattern) > specificity(best))) best = pattern;
  }
  const site = best ? permissions.sites[best] : undefined;
  return site ? { rule: site, site: best } : { rule: permissions.defaults, site: null };
}

/** Hostless pages like about:blank ask despite a default allow. */
export function scriptRunsWithoutAsking(access: ScriptAccess, url: string, permissions: AgentPermissions): boolean {
  if (access === "never") return false;
  if (access === "allow") return true;
  return Boolean(hostOf(url)) && ruleFor(url, permissions).rule.scripts === "allow";
}

function hostRule(url: string, permissions: AgentPermissions, rule: (current: SiteRule, saved: boolean) => SiteRule) {
  const site = normalizeSitePattern(url);
  if (!site || !hostOf(url)) return null;
  const saved = permissions.sites[site];
  if (saved) return { site, rule: rule(saved, true) };
  if (Object.keys(permissions.sites).length >= MAX_SITE_RULES) return null;
  return { site, rule: { ...rule(ruleFor(url, permissions).rule, false), hostOnly: true } };
}

/** "Always allow" on a script prompt saves a rule for the page's host. */
export function scriptSiteRule(url: string, permissions: AgentPermissions): { site: string; rule: SiteRule } | null {
  return hostRule(url, permissions, (rule, saved) => ({
    ...rule,
    browsing: saved || rule.browsing === "block" ? rule.browsing : "allow",
    scripts: "allow",
  }));
}

/** Null when a rule can't name the host (IPv6, a single word). */
export function localSiteRule(url: string, permissions: AgentPermissions): { site: string; rule: SiteRule } | null {
  return hostRule(url, permissions, (rule) => ({ ...rule, browsing: "allow" }));
}

/** Never the default: "allow all sites" was chosen with public sites in mind. */
export function siteAlwaysAllowed(url: string, permissions: AgentPermissions): boolean {
  const { rule, site } = ruleFor(url, permissions);
  return site !== null && rule.browsing === "allow";
}

const BROWSING = new Set(["allow", "ask", "block"]);
const ACTIONS = new Set(["ask", "allow"]);
const DOWNLOADS = new Set(["ask", "allow", "block"]);
const UNLABELLED = new Set(["ask", "allow"]);
const SCRIPTS = new Set(["ask", "allow"]);

export function checkedRule(value: unknown, fallback: SiteRule = DEFAULT_RULE): SiteRule {
  const raw = value && typeof value === "object" ? (value as Record<string, unknown>) : {};
  return {
    browsing: BROWSING.has(raw.browsing as string) ? (raw.browsing as BrowsingRule) : fallback.browsing,
    actions: ACTIONS.has(raw.actions as string) ? (raw.actions as ActionsRule) : fallback.actions,
    downloads: DOWNLOADS.has(raw.downloads as string) ? (raw.downloads as DownloadsRule) : fallback.downloads,
    unlabelled: UNLABELLED.has(raw.unlabelled as string) ? (raw.unlabelled as UnlabelledRule) : fallback.unlabelled,
    scripts: SCRIPTS.has(raw.scripts as string) ? (raw.scripts as ScriptsRule) : fallback.scripts,
    ...(raw.hostOnly === true ? { hostOnly: true } : {}),
  };
}

export function checkedPermissions(value: unknown): AgentPermissions {
  const raw = value && typeof value === "object" ? (value as Record<string, unknown>) : {};
  const sites: Record<string, SiteRule> = {};
  const listed = raw.sites && typeof raw.sites === "object" ? Object.entries(raw.sites as Record<string, unknown>) : [];
  for (const [pattern, rule] of listed.slice(0, MAX_SITE_RULES)) {
    const normalized = normalizeSitePattern(pattern);
    if (normalized) sites[normalized] = checkedRule(rule);
  }
  return { defaults: checkedRule(raw.defaults), sites };
}
