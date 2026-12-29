// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import postcss, { type Rule } from "postcss";
import selectorParser, { type Node, type Pseudo, type Selector } from "postcss-selector-parser";
import type { Plugin } from "vite";

// Browsers file each rule under a key of its last compound; `:is(.a, .b)` has none, so the list is written out to be found by name.

type Specificity = readonly [number, number, number];

const NONE: Specificity = [0, 0, 0];
const PSEUDO_ELEMENT = /^::|^:(?:before|after|first-line|first-letter)$/i;
// Only names all browsers Studio runs in: an unknown one voids a written-out rule, not one inside `:is()`.
const PLAIN_PSEUDO_CLASS =
  /^:(?:is|where|not|hover|active|focus|focus-visible|focus-within|disabled|enabled|checked|empty|root|link|first-child|last-child|only-child|first-of-type|last-of-type|nth-child|nth-last-child|nth-of-type)$/i;

function compare(a: Specificity, b: Specificity): number {
  return a[0] - b[0] || a[1] - b[1] || a[2] - b[2];
}

function highest(list: readonly Specificity[]): Specificity {
  return list.reduce((best, next) => (compare(next, best) > 0 ? next : best), NONE);
}

function isSelectorList(node: Node | undefined): node is Pseudo {
  return node?.type === "pseudo" && /^:(?:is|where)$/i.test(node.value);
}

export function specificity(nodes: readonly Node[]): Specificity | null {
  const sum = [0, 0, 0];
  for (const node of nodes) {
    let own: Specificity = NONE;
    if (node.type === "id") own = [1, 0, 0];
    else if (node.type === "class" || node.type === "attribute") own = [0, 1, 0];
    else if (node.type === "tag") own = [0, 0, 1];
    else if (node.type === "pseudo") {
      const name = node.value.toLowerCase();
      if (PSEUDO_ELEMENT.test(name)) own = [0, 0, 1];
      else if (name === ":is" || name === ":not") {
        const list = node.nodes.map((selector) => specificity(selector.nodes));
        if (list.includes(null)) return null;
        own = highest(list as Specificity[]);
      } else if (name !== ":where") {
        if (!PLAIN_PSEUDO_CLASS.test(name) || /\bof\b/i.test(String(node))) return null;
        own = [0, 1, 0];
      }
    } else if (node.type !== "combinator" && node.type !== "universal") return null;
    for (let i = 0; i < 3; i++) sum[i] += own[i];
  }
  return [sum[0], sum[1], sum[2]];
}

function lastCompound(selector: Selector): Node[] {
  const cut = selector.nodes.map((node) => node.type).lastIndexOf("combinator");
  return selector.nodes.slice(cut + 1);
}

const OWN_BUCKET = /^:(?:focus|focus-visible|root|host)$|^::(?!before$|after$)/i;

function hasKey(compound: readonly Node[]): boolean {
  return compound.some((node) => {
    if (node.type === "id" || node.type === "class" || node.type === "attribute" || node.type === "tag") return true;
    if (node.type !== "pseudo") return false;
    if (OWN_BUCKET.test(node.value)) return true;
    return isSelectorList(node) && node.nodes.length === 1 && hasKey(lastCompound(node.nodes[0]));
  });
}

function isPlain(selector: Selector): boolean {
  let plain = true;
  selector.walk((node) => {
    if (node.type === "nesting" || node.type === "comment") plain = false;
    if (node.type === "pseudo" && !PLAIN_PSEUDO_CLASS.test(node.value)) plain = false;
  });
  return plain;
}

/** One list member, padded to the whole list's specificity with `:not(.x-)`-style terms that match every element. */
function member(selector: Selector, want: Specificity): string | null {
  const have = specificity(selector.nodes);
  const text = String(selector).trim();
  if (!have || !text) return null;
  const more = want.map((count, i) => count - have[i]);
  const fits = more.every((count) => count >= 0);
  const [ids, classes, tags] = fits ? more : want;
  const name = !fits ? `:where(${text})` : selector.nodes.some((node) => node.type === "combinator") ? `:is(${text})` : text;
  return name + ":not(#x-)".repeat(ids) + ":not(.x-)".repeat(classes) + ":not(x-)".repeat(tags);
}

function members(list: Pseudo): string[] | null {
  if (list.nodes.length < 2 || !list.nodes.every(isPlain)) return null;
  if (list.nodes.filter((selector) => !hasKey(lastCompound(selector))).length > 1) return null;
  if (list.value.toLowerCase() === ":where") return list.nodes.map((selector) => `:where(${String(selector).trim()})`);
  const each = list.nodes.map((selector) => specificity(selector.nodes));
  if (each.includes(null)) return null;
  const want = highest(each as Specificity[]);
  const written = list.nodes.map((selector) => member(selector, want));
  return written.includes(null) ? null : (written as string[]);
}

function childOf(list: Node | undefined): string | null {
  if (!isSelectorList(list) || list.nodes.length !== 1 || !isPlain(list.nodes[0])) return null;
  const { nodes } = list.nodes[0];
  const combinator = nodes[nodes.length - 2];
  if (nodes.length < 3 || nodes[nodes.length - 1].type !== "universal") return null;
  if (combinator.type !== "combinator" || combinator.value.trim() !== ">") return null;
  return nodes.slice(0, -2).map(String).join("").trim();
}

function indexed(selector: Selector): string {
  const text = String(selector).trim();
  const last = lastCompound(selector);
  if (last.some((node) => node.type === "nesting" || node.type === "comment" || (node.type === "universal" && String(node).includes("|"))) || hasKey(last)) return text;
  const alone = last.length === selector.nodes.length;
  const first = last[0];
  if (alone && last.length === 1 && isSelectorList(first) && first.value.toLowerCase() === ":is" && first.nodes.length === 1) {
    return isPlain(first.nodes[0]) ? String(first.nodes[0]).trim() : text;
  }
  // Naming the parent once more lets the browser pass over every element that is not below it.
  const parent = alone && first?.type === "pseudo" && first.value.toLowerCase() === ":where" ? childOf(first) : null;
  if (parent) return `:where(${parent}) > ${text}`;

  let best: { at: number; written: string[]; nameless: number } | null = null;
  for (const node of last) {
    if (!isSelectorList(node)) continue;
    const written = members(node);
    if (!written) continue;
    const nameless = node.nodes.filter((one) => !hasKey(lastCompound(one))).length;
    if (best && (nameless - best.nameless || written.length - best.written.length) >= 0) continue;
    best = { at: selector.index(node), written, nameless };
  }
  if (!best) return text;
  const { at, written, nameless } = best;
  const start = selector.nodes.length - last.length;
  const before = selector.nodes.slice(0, start).map(String).join("");
  const rest = last.filter((node) => selector.index(node) !== at && node.type !== "universal");
  const next = written.map((name) => (before + name + rest.map(String).join("").trim()).trim()).join(",");
  return nameless > 0 ? indexSelector(next) : next;
}

export function indexSelector(selector: string): string {
  const list = selectorParser().astSync(selector, { lossless: true }).nodes;
  const next = list.map(indexed);
  return next.every((one, i) => one === String(list[i]).trim()) ? selector : next.join(",");
}

/** Splits a list so each `:has()` selector gets a rule of its own; a minifier would otherwise merge them back. */
export function splitAtHas(selector: string): string[] {
  if (!/:has\(/i.test(selector)) return [selector];
  const list = selectorParser().astSync(selector, { lossless: true }).nodes.map((one) => String(one).trim());
  if (list.length === 1) return [selector];
  const parts: string[][] = [];
  for (const one of list) {
    const last = parts[parts.length - 1];
    if (last && !/:has\(/i.test(one) && !/:has\(/i.test(last[0])) last.push(one);
    else parts.push([one]);
  }
  return parts.map((part) => part.join(","));
}

function hasNesting(rule: Rule): boolean {
  return rule.parent?.type === "rule" || rule.nodes.some((node) => node.type === "rule" || (node.type === "atrule" && Boolean(node.nodes)));
}

function eachSelector(css: string, from: string | undefined, change: (rule: Rule, selector: string) => void): postcss.Root {
  const root = postcss.parse(css, { from });
  root.walkRules((rule) => {
    const { parent } = rule;
    if (parent?.type === "atrule" && /keyframes$/i.test((parent as postcss.AtRule).name)) return;
    if (hasNesting(rule)) return;
    change(rule, rule.raws.selector?.raw ?? rule.selector);
  });
  return root;
}

export function indexSelectors(css: string, from?: string): postcss.Root {
  return eachSelector(css, from, (rule, selector) => {
    const next = indexSelector(selector);
    if (next === selector) return;
    rule.selector = next;
    delete rule.raws.selector;
  });
}

export function hasRulesApart(css: string, from?: string): postcss.Root {
  return eachSelector(css, from, (rule, selector) => {
    const apart = splitAtHas(selector);
    if (apart.length === 1) return;
    delete rule.raws.selector;
    for (const one of apart.slice(0, -1)) rule.cloneBefore({ selector: one });
    rule.selector = apart[apart.length - 1];
  });
}

function cssStep(name: string, code: RegExp, change: (css: string, from: string) => postcss.Root): Plugin {
  let sourcemap = false;
  return {
    name,
    apply: "build",
    configResolved(config) {
      sourcemap = Boolean(config.build.sourcemap);
    },
    transform: {
      filter: { id: { include: /\.css(?:$|\?)/, exclude: /[?&](?:inline|raw|url)\b/ }, code },
      handler(css, id) {
        const root = change(css, id);
        if (!sourcemap) return { code: root.toString(), map: null };
        const result = root.toResult({ to: id, map: { inline: false, annotation: false, sourcesContent: true } });
        return { code: result.css, map: result.map.toString() };
      },
    },
  };
}

export function indexedSelectors(): Plugin {
  return cssStep("indexed-selectors", /:(?:is|where)\(/, indexSelectors);
}

export function hasSelectorsApart(): Plugin {
  return cssStep("has-selectors-apart", /:has\(/, hasRulesApart);
}
