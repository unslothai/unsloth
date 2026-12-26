// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

/** Streamdown merges allowedTags only into its default pipeline; custom pipelines must merge them. */
import type { Element, Root, RootContent } from "hast";
import type { Pluggable, Plugin } from "unified";
import { defaultRehypePlugins } from "streamdown";
import { rehypeContentPosition } from "./rehype-content-position.ts";

interface SanitizeSchema {
  tagNames?: string[];
  attributes?: Record<string, string[]>;
  protocols?: Record<string, string[]>;
}

const HTML_TAG_NAME = /^\s*<\/?([a-z][^\s/<>]*)/i;
const INNER_TAG = /<(\/?)([a-z][^\s/<>]*)/gi;
const UNWRAPPED_TAGS = new Set([
  "abbr",
  "big",
  "center",
  "cite",
  "dfn",
  "figcaption",
  "figure",
  "font",
  "mark",
  "nobr",
  "small",
  "u",
]);
const BLOCK_PARENTS = new Set(["blockquote", "li"]);
const BARE_VOID_TAGS = new Set(["br", "hr"]);
const VOID_TAGS = new Set([
  "area",
  "base",
  "br",
  "col",
  "embed",
  "hr",
  "img",
  "input",
  "link",
  "meta",
  "source",
  "track",
  "wbr",
]);
const HAS_ATTRIBUTES = /^\s*<[a-z][^\s/<>]*\s+[^\s/>]/i;

function matchedTags(
  children: RootContent[],
  isPaired: (name: string) => boolean,
): Set<string> {
  const matched = new Set<string>();
  const open = new Map<string, string[]>();
  children.forEach((child, index) => {
    if (child.type !== "raw") return;
    for (const tag of child.value.matchAll(INNER_TAG)) {
      const name = tag[2].toLowerCase();
      if (!isPaired(name)) continue;
      const key = `${index}:${tag.index}`;
      const openers = open.get(name) ?? [];
      open.set(name, openers);
      if (!tag[1]) {
        openers.push(key);
        continue;
      }
      const opener = openers.pop();
      if (opener) matched.add(opener).add(key);
    }
  });
  return matched;
}

interface LiteralTagOptions {
  tagNames: string[];
  unwrapFormatting: boolean;
}

// Streamdown caches by a plugin's first option only, so pass one object.
const rehypeLiteralUnknownTags: Plugin<[LiteralTagOptions], Root> =
  function rehypeLiteralUnknownTags({ tagNames, unwrapFormatting }) {
    const schemaTags = new Set(tagNames);
    const isSchemaTag = (name: string) => schemaTags.has(name.toLowerCase());
    return (tree) => {
      const raws: RootContent[] = [];
      (function collect(node: Root | Element): void {
        for (const child of node.children) {
          if (child.type === "raw") raws.push(child);
          else if (child.type === "element") collect(child);
        }
      })(tree);
      const closed = matchedTags(raws, isSchemaTag);
      const isProseMarkup = (
        raw: RootContent & { value: string },
        tag: string,
      ) => {
        const name = tag.toLowerCase();
        if (BARE_VOID_TAGS.has(name)) return true;
        if (VOID_TAGS.has(name)) return HAS_ATTRIBUTES.test(raw.value);
        return closed.has(`${raws.indexOf(raw)}:${raw.value.indexOf("<")}`);
      };
      function walk(node: Root | Element): void {
        const children: RootContent[] = node.children;
        const matched = unwrapFormatting
          ? matchedTags(children, (name) => UNWRAPPED_TAGS.has(name))
          : new Set<string>();
        const inProse =
          node.type === "element" &&
          (!BLOCK_PARENTS.has(node.tagName) ||
            children.some(
              (child) => child.type === "text" && child.value.trim(),
            ));
        children.forEach((child, index) => {
          if (child.type === "element") {
            walk(child);
            return;
          }
          if (child.type !== "raw") return;
          const tag = HTML_TAG_NAME.exec(child.value)?.[1];
          if (!tag) return;
          if (
            child.value.includes(">") &&
            ((isSchemaTag(tag) && (!inProse || isProseMarkup(child, tag))) ||
              (unwrapFormatting &&
                node.type === "root" &&
                UNWRAPPED_TAGS.has(tag.toLowerCase())) ||
              matched.has(`${index}:${child.value.indexOf("<")}`))
          ) {
            child.value = child.value.replace(
              INNER_TAG,
              (match, slash, name) =>
                isSchemaTag(name) ||
                (unwrapFormatting && UNWRAPPED_TAGS.has(name.toLowerCase()))
                  ? match
                  : `&lt;${slash}${name}`,
            );
            return;
          }
          // Streamdown memo re-renders only when node position changes.
          const { position } = child;
          const text = { type: "text" as const, value: child.value, position };
          children[index] =
            node.type === "root"
              ? {
                  type: "element",
                  tagName: "p",
                  properties: {},
                  children: [text],
                  position,
                }
              : text;
        });
      }
      walk(tree);
    };
  };

function literalTagPipeline(
  allowedTags: Record<string, string[]>,
  srcProtocols: string[],
  beforeHarden: Pluggable[],
  unwrapFormatting: boolean,
): Pluggable[] {
  const sanitize = defaultRehypePlugins.sanitize as [
    Plugin<[SanitizeSchema]>,
    SanitizeSchema,
  ];
  const [sanitizePlugin, schema] = sanitize;
  // Positional: Streamdown uses `Object.values` order.
  const [raw, , harden] = Object.values(defaultRehypePlugins);
  const tagNames = [...(schema.tagNames ?? []), ...Object.keys(allowedTags)];
  return [
    [rehypeLiteralUnknownTags, { tagNames, unwrapFormatting }],
    raw,
    [
      sanitizePlugin,
      {
        ...schema,
        tagNames,
        attributes: { ...schema.attributes, ...allowedTags },
        protocols: {
          ...schema.protocols,
          src: [...(schema.protocols?.src ?? []), ...srcProtocols],
        },
      },
    ],
    ...beforeHarden,
    harden,
    rehypeContentPosition,
  ];
}

export function withLiteralUnknownTags(
  allowedTags: Record<string, string[]> = {},
  beforeHarden: Pluggable[] = [],
  { dataImages = false }: { dataImages?: boolean } = {},
): Pluggable[] {
  return literalTagPipeline(
    allowedTags,
    dataImages ? ["data"] : [],
    beforeHarden,
    true,
  );
}

export function withDataImageSupport(
  allowedTags: Record<string, string[]>,
  beforeHarden: Pluggable[] = [],
): Pluggable[] {
  // Replies mention tags in prose, so none are unwrapped.
  return literalTagPipeline(allowedTags, ["data"], beforeHarden, false);
}
