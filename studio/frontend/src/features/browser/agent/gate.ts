// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

/** What the browser agent may do on its own, ask the user about first, or never do. Decided
 *  here because only the panel knows what a ref on the live page is. A page can be written to
 *  talk the model into anything, so the rules hold whatever the model says it wants. */

import type { ElementInfo } from "./page-agent";
import { type AgentPermissions, ruleCovers, ruleFor } from "./permissions";

/** `prompt` is for the model; `ask`, `host` and `name` let the panel say it in the reader's language. */
export type Question = {
  ask: "open" | "signIn" | "submit" | "click" | "history" | "script" | "pointer";
  host: string;
  name: string;
  detail: string;
  /** What Always allow covers besides the site: this button, not the site's others. */
  grant?: string;
};

/** `linked`: allowed only because the page links there, so its site isn't approved for addresses the model makes up. */
export type Gate =
  | { kind: "allow"; linked?: true }
  | ({ kind: "ask"; prompt: string } & Question)
  | { kind: "block"; reason: string };

const ALLOW: Gate = { kind: "allow" };
const LINKED: Gate = { kind: "allow", linked: true };

export type SitePolicy = { allowedDomains: string[]; blockedDomains: string[] };

export function hostOfUrl(url: string): string {
  try {
    // "evil.com." is evil.com to DNS, so it meets evil.com's rules.
    return new URL(url).hostname.toLowerCase().replace(/\.+$/, "").replace(/^www\./, "");
  } catch {
    return "";
  }
}

/** What an approval covers: the host plus a non-default port; http and https defaults are one site. */
export function siteOfUrl(url: string): string {
  const host = hostOfUrl(url);
  try {
    const { port } = new URL(url);
    return host && port ? `${host}:${port}` : host;
  } catch {
    return "";
  }
}

// As web_access_policy._matches_domain: whole hostnames, so www.example.com covers only itself.
const matches = (host: string, domain: string) => {
  const bare = domain.toLowerCase().replace(/^\*?\./, "").replace(/\.+$/, "");
  return host === bare || host.endsWith(`.${bare}`);
};

function policyHost(url: string): string {
  try {
    // The server stores IPv6 policy entries without brackets.
    return new URL(url).hostname.toLowerCase().replace(/\.+$/, "").replace(/^\[(.*)\]$/, "$1");
  } catch {
    return "";
  }
}

/** The request's website policy, applied to every page the agent opens or submits to. */
export function policyBlocks(url: string, policy: SitePolicy): string | null {
  const host = policyHost(url);
  if (!host) return "that is not a web address";
  if (policy.blockedDomains.some((domain) => matches(host, domain))) return `the website policy blocks ${host}`;
  if (policy.allowedDomains.length && !policy.allowedDomains.some((domain) => matches(host, domain))) {
    return `the website policy only allows ${policy.allowedDomains.join(", ")}`;
  }
  return null;
}

/** The website policy, then the user's Agent permissions: why the agent may not be on `url`, or null. */
export function navigationBlocks(url: string, policy: SitePolicy, permissions: AgentPermissions): string | null {
  const blocked = policyBlocks(url, policy);
  if (blocked) return blocked;
  const { rule, site } = ruleFor(url, permissions);
  if (rule.browsing !== "block") return null;
  return site
    ? `the user blocked ${site} in the agent's site permissions`
    : "the user only lets the agent open the sites they allowed in Settings";
}

export type NavigationContext = {
  policy: SitePolicy;
  permissions: AgentPermissions;
  /** The page the agent is on: moving within a site needs no new OK. */
  currentUrl: string;
  knownHosts: ReadonlySet<string>;
  /** Links on the page the agent last read: following one carries nothing the model made up. */
  pageLinks: ReadonlySet<string>;
  userText: string;
};

// Hosts that give anyone a subdomain (from the public suffix list's private section).
const SHARED_HOSTS = [
  "github.io", "gitlab.io", "pages.dev", "workers.dev", "vercel.app", "netlify.app", "herokuapp.com",
  "web.app", "firebaseapp.com", "appspot.com", "azurewebsites.net", "cloudfront.net", "amazonaws.com",
  "blogspot.com", "wordpress.com", "tumblr.com", "substack.com", "notion.site", "glitch.me", "repl.co",
  "onrender.com", "fly.dev", "ngrok.io", "ngrok-free.app", "trycloudflare.com", "surge.sh", "neocities.org",
  "hf.space", "streamlit.app", "deno.dev", "googleusercontent.com", "sharepoint.com", "myshopify.com",
];

const NAMED_TLDS = new Set(["com", "org", "net", "edu", "gov"]);

// Words of a request, not a site's name: "summarize my notes" must not approve a made-up notes.com.
const ORDINARY_WORDS = new Set(
  (
    "about account accounts address after again also answer answers article articles back before best blog book books " +
    "browse browser business button calendar call cart chat check cheap click close code compare contact content copy " +
    "data date deal deals delete details docs document documents does done down download draft email emails enter " +
    "every file files fill find first flight flights form forms free from give have help here home hotel hotels image " +
    "images info into item items jobs just know last latest link links list login look mail make maps menu message " +
    "messages money more most movie movies music name need news next note notes online only open order orders over " +
    "page pages paper people photo photos please post posts price prices product products read recipe recipes report " +
    "results review reviews same save search send show shop sign site sites some sport sports start stock stocks stop " +
    "store summarize summary table take tell text than that them then there these they this time today travel type " +
    "update video videos view want watch weather website week what when where which with word work write your"
  ).split(" "),
);

function mentioned(host: string, text: string): boolean {
  const lower = text.toLowerCase();
  // example.com in "look at example.com", as a whole name (not e.com inside it).
  const escaped = host.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
  // A dot after it only as the sentence's end: example.com.evil.test names another host.
  if (new RegExp(`(^|[^a-z0-9.-])(www\\.)?${escaped}($|[^a-z0-9.-]|\\.(?![a-z0-9-]))`).test(lower)) return true;
  // The site's name ("search wikipedia" for wikipedia.org), but not on a shared host, where each
  // subdomain is someone else's: "github" must not approve collector.github.io.
  // Only on the big generic TLDs: "wikipedia" must not approve a made-up wikipedia.xyz.
  if (SHARED_HOSTS.some((suffix) => host.endsWith(`.${suffix}`))) return false;
  const labels = host.split(".");
  // Only the site itself: a brand's subdomains can carry anyone's data (docs.google.com/forms,
  // script.google.com), so "google" approves google.com and nothing under it.
  if (labels.length !== 2) return false;
  const [name, tld] = labels;
  if (!NAMED_TLDS.has(tld ?? "")) return false;
  // A word of its own, not a label inside some other hostname.
  const word = name?.replace(/[^a-z0-9-]/g, "");
  if (!word || word.length < 4 || ORDINARY_WORDS.has(word)) return false;
  return new RegExp(`(^|[^a-z0-9.-])${word}($|[^a-z0-9.-]|\\.(?![a-z0-9-]))`).test(lower);
}

/** New sites need the user's OK unless named or linked by the page, else a hijack could leak. */
export function gateNavigation(url: string, context: NavigationContext): Gate {
  let parsed: URL;
  try {
    parsed = new URL(url);
  } catch {
    return { kind: "block", reason: "that is not a web address" };
  }
  if (parsed.protocol !== "https:" && parsed.protocol !== "http:") {
    return { kind: "block", reason: "only http and https pages can be opened" };
  }
  const blocked = navigationBlocks(url, context.policy, context.permissions);
  if (blocked) return { kind: "block", reason: blocked };
  const host = siteOfUrl(url);
  const ask: Gate = { kind: "ask", ask: "open", host, name: "", prompt: `Open ${host}?`, detail: parsed.href };
  const { rule, site } = ruleFor(url, context.permissions);
  if (rule.browsing === "allow") return ALLOW;
  if (site) {
    const here = hostOfUrl(context.currentUrl);
    return ruleCovers(site, rule, here) ? ALLOW : ask;
  }
  if (context.knownHosts.has(host) || mentioned(host, context.userText)) return ALLOW;
  if (context.pageLinks.has(parsed.href)) return LINKED;
  return ask;
}

// Fields whose contents are the user's to type: the agent never fills them.
const SECRET_AUTOCOMPLETE = /\b(current-password|new-password|one-time-code|cc-[a-z-]+)\b/;
const SECRET_NAME = /\b(password|passcode|card ?number|cvc|cvv|security code|ssn|social security)\b/i;

// What a button does when its words say it spends, sends, publishes, signs in or deletes.
const CONSEQUENTIAL =
  /\b(buy|purchase|order|checkout|check out|pay|payment|donate|subscribe|send|post|publish|tweet|reply|comment|share|delete|remove|erase|transfer|withdraw|bid|book|reserve|sign ?up|register|log ?in|sign ?in|authori[sz]e|allow|approve|accept|agree|confirm|submit|apply now|merge|deploy|deactivate|install|unsubscribe|cancel)\b/i;

const CONSEQUENTIAL_LINK = /\b(buy|purchase|order now|checkout|check out|pay|donate|delete|unsubscribe|subscribe)\b/i;

// Localized verbs from src/i18n/locales: whole words if spaced; substrings in CJK text.
const SPACED_WORDS = [
  "comprar", "compra", "pagar", "pague", "eliminar", "borrar", "excluir", "apagar", "enviar", "transferir", "suscribirse", "assinar", "confirmar", "publicar", "finalizar compra",
  "acheter", "payer", "commander", "supprimer", "envoyer", "virement", "transférer", "s'abonner", "confirmer", "publier", "se connecter", "s'inscrire",
  "kaufen", "bezahlen", "bestellen", "löschen", "entfernen", "senden", "überweisen", "abonnieren", "bestätigen", "veröffentlichen", "anmelden", "registrieren",
  "acquista", "paga", "ordina", "elimina", "invia", "trasferisci", "iscriviti", "abbonati", "conferma", "pubblica", "accedi",
  "köp", "betala", "beställ", "radera", "ta bort", "skicka", "överför", "prenumerera", "bekräfta", "publicera", "logga in",
  "купить", "оплатить", "заказать", "удалить", "отправить", "перевести", "подписаться", "подтвердить", "опубликовать", "войти",
  "شراء", "ادفع", "دفع", "حذف", "إرسال", "تحويل", "اشتراك", "تأكيد", "نشر",
  "קנה", "רכישה", "תשלום", "מחק", "שלח", "העבר", "הירשם", "אשר", "פרסם", "התחבר",
  "खरीदें", "भुगतान", "हटाएं", "भेजें", "सदस्यता", "पुष्टि", "प्रकाशित",
];
const UNSPACED_WORDS = [
  "购买", "支付", "付款", "下单", "删除", "发送", "转账", "订阅", "确认", "发布", "登录", "注册",
  "購入", "支払", "注文", "削除", "送信", "送金", "振込", "購読", "投稿", "ログイン",
  "구매", "결제", "주문", "삭제", "전송", "송금", "이체", "구독", "게시", "로그인",
];
const LOCALIZED = new RegExp(
  `(?<![\\p{L}\\p{M}])(?:${SPACED_WORDS.join("|")})(?![\\p{L}\\p{M}])|${UNSPACED_WORDS.join("|")}`,
  "iu",
);

export type ElementAction = "click" | "type" | "select" | "submit";

/** `submit`: the action will submit the element's form (a submit button, or Enter in a field). */
export function gateElement(
  action: ElementAction,
  info: ElementInfo,
  pageUrl: string,
  policy: SitePolicy,
  permissions: AgentPermissions,
): Gate {
  const host = siteOfUrl(pageUrl) || "this site";
  if (info.role === "file-input" || info.type === "file") {
    return { kind: "block", reason: "uploading files is not something the browser agent can do; ask the user to do it" };
  }
  const secret =
    info.role === "password" ||
    info.type === "password" ||
    SECRET_AUTOCOMPLETE.test(info.autocomplete) ||
    (info.tag !== "a" && info.tag !== "button" && SECRET_NAME.test(info.name));
  if (action === "type" && secret) {
    return {
      kind: "block",
      reason: "that is a password or payment field; ask the user to fill it in themselves in the browser panel",
    };
  }
  const submits = action === "submit" || (action === "click" && info.submits);
  if (submits && info.formAction) {
    const blocked = navigationBlocks(info.formAction, policy, permissions);
    if (blocked) return { kind: "block", reason: blocked };
  }
  if (ruleFor(pageUrl, permissions).rule.actions === "allow") return ALLOW;
  // Only a filled password makes it a sign-in; with the field empty, it still asks as any form send.
  const grant = action === "submit" && info.submitter ? info.submitter : (info.label ?? info.name);
  if (submits && info.formHasPassword && info.formPasswordFilled) {
    return { kind: "ask", ask: "signIn", host, name: "", grant, prompt: `Sign in on ${host}?`, detail: describe(info) };
  }
  if (submits && (info.formHasPassword || info.formMethod === "post")) {
    return { kind: "ask", ask: "submit", host, name: "", grant, prompt: `Submit this form on ${host}?`, detail: describe(info) };
  }
  // Links count fewer verbs, unless they lead nowhere and so act as buttons; Enter in a field counts the
  // form's default button as a click.
  const label = action === "submit" && info.submitter ? info.submitter : info.name;
  const leads = info.role === "link" && !/^javascript:/i.test(info.href) && !(/#!?$/.test(info.href) && samePage(info.href, pageUrl));
  const consequential = (leads ? CONSEQUENTIAL_LINK : CONSEQUENTIAL).test(label) || LOCALIZED.test(label);
  // Checkbox, radio, switch: click by name; select: by chosen option, as pages act on change.
  const clicks = action === "click" || submits || action === "select";
  if (clicks && consequential) {
    return { kind: "ask", ask: "click", host, name: clip(label), prompt: `Click “${clip(label)}” on ${host}?`, detail: describe(info) };
  }
  return ALLOW;
}

const samePage = (a: string, b: string) => a.split("#")[0] === b.split("#")[0];

const MESSAGE = /\b(message|chat|write|say something|ask)\b/i;

/** Enter where no named button says what it does: chat apps send on it, so it asks as a Send button does. A plain
 *  one-line field asks only if it reads like a message box; most are searches and filters. */
export function gateEnter(info: ElementInfo, pageUrl: string, permissions: AgentPermissions): Gate {
  if (ruleFor(pageUrl, permissions).rule.actions === "allow") return ALLOW;
  if (info.submitter || (info.tag === "input" && !MESSAGE.test(info.name) && !CONSEQUENTIAL.test(info.name) && !LOCALIZED.test(info.name))) return ALLOW;
  const host = siteOfUrl(pageUrl) || "this site";
  const name = info.label ?? info.name;
  return { kind: "ask", ask: "submit", host, name: "", grant: `Enter ${name}`, prompt: `Submit this form on ${host}?`, detail: `Enter: ${describe({ ...info, name })}` };
}

const clip = (value: string) => (value.length > 60 ? `${value.slice(0, 59)}…` : value);

function describe(info: ElementInfo): string {
  const what = `${info.role}${info.name ? ` “${clip(info.name)}”` : ""}`;
  if (info.formAction && (info.submits || info.formMethod === "post")) {
    return `${what}, sending the form to ${info.formAction}`;
  }
  return info.href ? `${what} → ${info.href}` : what;
}
