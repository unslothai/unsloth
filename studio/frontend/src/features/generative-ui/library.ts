// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  type DefinedComponent,
  createLibrary,
  defineComponent,
} from "@openuidev/react-lang";
import { Card as OpenUICard, openuiLibrary } from "@openuidev/react-ui";
import * as React from "react";
import { z } from "zod/v4";

/**
 * The components a model may use. Keeping the list short does three things:
 * it shrinks the generated prompt, it keeps local models on a small vocabulary,
 * and it is the allow-list the renderer validates against.
 *
 * Every entry comes from @openuidev/react-ui. The only two local definitions
 * are a Card with a narrowed child list and a Progress bar, because the
 * installed library has neither a safe Card subset nor a Progress primitive.
 */
const PICKED_COMPONENTS = [
  "Stack",
  "TextContent",
  "MarkDownRenderer",
  "CardHeader",
  "Table",
  "Col",
  "BarChart",
  "LineChart",
  "Series",
  "MetricIndicatorInline",
  "Tag",
  "Icon",
  "Callout",
  "Slider",
  "Form",
  "FormControl",
  "Input",
  "Select",
  "SelectItem",
  "CheckBoxGroup",
  "CheckBoxItem",
  "Button",
  "Buttons",
] as const;

function pick(name: (typeof PICKED_COMPONENTS)[number]): DefinedComponent {
  const component = openuiLibrary.components[name];
  if (!component) {
    throw new Error(
      `[generative-ui] @openuidev/react-ui no longer exports "${name}". Update the pinned package or the component allow-list.`,
    );
  }
  return component;
}

const picked = Object.fromEntries(
  PICKED_COMPONENTS.map((name) => [name, pick(name)]),
) as Record<(typeof PICKED_COMPONENTS)[number], DefinedComponent>;

const SPACE: Record<string, string> = {
  none: "0",
  xs: "var(--openui-space-xs)",
  s: "var(--openui-space-s)",
  m: "var(--openui-space-m)",
  l: "var(--openui-space-l)",
  xl: "var(--openui-space-xl)",
  "2xl": "var(--openui-space-2xl)",
};

const Progress = defineComponent({
  name: "Progress",
  props: z.object({
    label: z.string().optional(),
    value: z.number(),
    max: z.number().optional(),
    showValue: z.boolean().optional(),
  }),
  description:
    "Horizontal progress bar. value is clamped to 0..max (max defaults to 100).",
  component: ({ props }) => {
    const max = props.max && props.max > 0 ? props.max : 100;
    const value = Math.max(0, Math.min(max, props.value));
    const percent = (value / max) * 100;
    return React.createElement(
      "div",
      {
        role: "progressbar",
        "aria-label": props.label ?? "Progress",
        "aria-valuemin": 0,
        "aria-valuemax": max,
        "aria-valuenow": value,
        style: {
          width: "100%",
          display: "grid",
          gap: "var(--openui-space-xs)",
        },
      },
      (props.label || props.showValue) &&
        React.createElement(
          "div",
          {
            style: {
              display: "flex",
              justifyContent: "space-between",
              gap: "var(--openui-space-s)",
              color: "var(--openui-text-neutral-secondary)",
              font: "var(--openui-text-label-sm)",
            },
          },
          React.createElement("span", null, props.label ?? ""),
          props.showValue
            ? React.createElement(
                "span",
                { style: { color: "var(--openui-text-neutral-primary)" } },
                `${Math.round(value)} / ${max}`,
              )
            : null,
        ),
      React.createElement(
        "div",
        {
          style: {
            width: "100%",
            height: 8,
            overflow: "hidden",
            borderRadius: 999,
            background: "var(--openui-sunk)",
          },
        },
        React.createElement("div", {
          style: {
            width: `${percent}%`,
            height: "100%",
            borderRadius: 999,
            background: "var(--openui-interactive-accent-default)",
            transition: "width 160ms ease",
          },
        }),
      ),
    );
  },
});

const Card = defineComponent({
  name: "Card",
  props: z.object({
    children: z.array(
      z.union([
        picked.TextContent.ref,
        picked.MarkDownRenderer.ref,
        picked.CardHeader.ref,
        picked.Callout.ref,
        picked.Table.ref,
        picked.BarChart.ref,
        picked.LineChart.ref,
        picked.MetricIndicatorInline.ref,
        picked.Tag.ref,
        picked.Form.ref,
        picked.FormControl.ref,
        picked.Stack.ref,
        Progress.ref,
      ]),
    ),
    variant: z.enum(["card", "sunk", "clear"]).optional(),
    direction: z.enum(["row", "column"]).optional(),
    gap: z.enum(["none", "xs", "s", "m", "l", "xl", "2xl"]).optional(),
    wrap: z.boolean().optional(),
  }),
  description:
    "Card container for metrics, charts, tables, forms or nested Stacks. Children stack in order.",
  component: ({ props, renderNode }) =>
    React.createElement(
      OpenUICard,
      {
        variant: props.variant,
        style: {
          display: "flex",
          flexDirection: props.direction ?? "column",
          flexWrap: props.wrap ? "wrap" : "nowrap",
          gap: SPACE[props.gap ?? "m"],
          width: "100%",
        },
      },
      renderNode(props.children),
    ),
});

export const openUiComponentGroups = [
  {
    name: "Layout",
    components: ["Stack", "Card", "CardHeader", "Tag", "Icon"],
  },
  {
    name: "Content",
    components: ["TextContent", "MarkDownRenderer", "Callout"],
  },
  {
    name: "Data",
    components: [
      "Table",
      "Col",
      "BarChart",
      "LineChart",
      "Series",
      "MetricIndicatorInline",
      "Progress",
    ],
  },
  {
    name: "Interaction",
    components: [
      "Form",
      "FormControl",
      "Input",
      "Select",
      "SelectItem",
      "Slider",
      "CheckBoxGroup",
      "CheckBoxItem",
      "Button",
      "Buttons",
    ],
  },
];

export const openUiLibrary = createLibrary({
  root: "Stack",
  componentGroups: openUiComponentGroups,
  components: [...Object.values(picked), Card, Progress],
});

export type OpenUiLibrary = typeof openUiLibrary;
