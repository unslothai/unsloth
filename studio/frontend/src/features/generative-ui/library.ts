// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  type ComponentRenderProps,
  type DefinedComponent,
  FormValidationContext,
  type FormValidationContextValue,
  createLibrary,
  defineComponent,
  isReactiveAssign,
  useFormValidation,
  useGetFieldValue,
  useIsStreaming,
  validate,
} from "@openuidev/react-lang";
import { Card as OpenUICard, openuiLibrary } from "@openuidev/react-ui";
import * as React from "react";
import { z } from "zod/v4";
import { openUiMath } from "./math.ts";

/**
 * The components a model may use. Keeping the list short does three things:
 * it shrinks the generated prompt, it keeps local models on a small vocabulary,
 * and it is the allow-list the renderer validates against.
 *
 * Every entry comes from @openuidev/react-ui. The local definitions are a Card
 * with a narrowed child list, a Progress bar, and a MetricIndicatorInline with
 * Unsloth's metric hierarchy, because the installed library has no safe Card
 * subset, Progress primitive or compact metric.
 */
const PICKED_COMPONENTS = [
  "TextContent",
  "MarkDownRenderer",
  "CardHeader",
  "Table",
  "Col",
  "BarChart",
  "LineChart",
  "Series",
  "Tag",
  "Icon",
  "Callout",
  "Slider",
  "Form",
  "FormControl",
  "Input",
  "TextArea",
  "Select",
  "SelectItem",
  "DatePicker",
  "CheckBoxGroup",
  "CheckBoxItem",
  "RadioGroup",
  "RadioItem",
  "Chips",
  "ChipItem",
  "OptionCards",
  "OptionCard",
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

/**
 * OpenUI charts have no missing-value form: Series values are numbers only and the
 * chart transform reads an absent value as 0. Refuse ragged, non-finite or duplicate
 * data instead of drawing a gap as zero or a guessed point.
 */
export function checkChartData(
  labels: unknown,
  series: unknown,
): { valid: boolean; validSeries: unknown[] } {
  const validLabels = Array.isArray(labels) && labels.length > 0 &&
    labels.every((label: unknown) => typeof label === "string" || Number.isFinite(label)) &&
    new Set(labels.map(String)).size === labels.length;
  const names = new Set<string>();
  const validSeries = validLabels && Array.isArray(series)
    ? series.filter((item) => {
        const { category, values } = item?.props ?? {};
        if (
          typeof category !== "string" || !category.trim() || names.has(category) ||
          !Array.isArray(values) || values.length !== labels.length ||
          !values.every(Number.isFinite)
        ) return false;
        names.add(category);
        return true;
      })
    : [];
  return {
    valid: validSeries.length > 0 && validSeries.length === (series as unknown[]).length,
    validSeries,
  };
}

function checkedChart(chart: DefinedComponent): DefinedComponent {
  const Chart = chart.component as React.ComponentType<ComponentRenderProps>;
  return defineComponent({
    name: chart.name,
    props: (chart.props as z.ZodObject).extend({
      labels: z.array(z.union([z.string(), z.number()])),
    }),
    description: `${chart.description}. Labels are unique; each Series has one finite number per label. Charts cannot show missing values`,
    component: function CheckedChart(args: ComponentRenderProps) {
      const streaming = useIsStreaming();
      const { labels, series } = args.props;
      const chartProps = {
        ...args.props,
        labels: Array.isArray(labels) ? labels.map(String) : labels,
      };
      if (streaming) return React.createElement(Chart, { ...args, props: chartProps });

      const { valid, validSeries } = checkChartData(labels, series);
      if (valid) return React.createElement(Chart, { ...args, props: chartProps });
      return React.createElement(
        React.Fragment,
        null,
        React.createElement(
          "p",
          { role: "status", className: "unsloth-openui-diagnostic" },
          "Chart data is incomplete or invalid; invalid series are not drawn. Charts cannot show missing values: labels must be unique and every series needs an observed number for each label.",
        ),
        validSeries.length > 0
          ? React.createElement(Chart, { ...args, props: { ...chartProps, series: validSeries } })
          : null,
      );
    },
  });
}

picked.LineChart = checkedChart(picked.LineChart);
picked.BarChart = checkedChart(picked.BarChart);

// OpenUI falls back to the entire renderer state when a form has no edits.
// Use a private store key per mounted form, even when two forms share a name.
type Submission = { formName: string; formState: Record<string, unknown> };
export type FormSubmissions = Map<string, () => Submission>;
export const FormSubmissions = React.createContext<FormSubmissions | null>(null);

function submittedValue(
  input: { name: string; value?: unknown; defaultValue?: unknown },
  id: string,
  getValue: ReturnType<typeof useGetFieldValue>,
): unknown {
  return isReactiveAssign(input.value)
    ? getValue(undefined, input.value.target)
    : getValue(id, input.name) ?? input.value ?? input.defaultValue;
}

const upstreamForm = picked.Form;
const OpenUIForm = upstreamForm.component as React.ComponentType<ComponentRenderProps>;
picked.Form = {
  ...upstreamForm,
  component: function ScopedForm(args: ComponentRenderProps) {
    const id = React.useId();
    const submissions = React.useContext(FormSubmissions);
    const getValue = useGetFieldValue();
    const { name, fields } = args.props;
    React.useLayoutEffect(() => {
      if (typeof name !== "string" || !Array.isArray(fields)) return;
      submissions?.set(id, () => {
        const values: Record<string, unknown> = Object.create(null);
        for (const field of fields) {
          const input = field?.props?.input?.props;
          if (typeof input?.name !== "string") continue;
          const value = submittedValue(input, id, getValue);
          if (value !== undefined) values[input.name] = { value };
        }
        return { formName: name, formState: { [name]: values } };
      });
      return () => { submissions?.delete(id); };
    }, [fields, getValue, id, name, submissions]);
    return React.createElement(OpenUIForm, { ...args, props: { ...args.props, name: id } });
  },
};

const upstreamSlider = picked.Slider;
const OpenUISlider = upstreamSlider.component as React.ComponentType<ComponentRenderProps>;
picked.Slider = {
  ...upstreamSlider,
  component: function BoundedSlider(args: ComponentRenderProps) {
    const streaming = useIsStreaming();
    const form = useFormValidation();
    const { min, max, step = 1, variant, defaultValue } = args.props;
    if (
      typeof min !== "number" || typeof max !== "number" ||
      typeof step !== "number" || !Number.isFinite(max - min) ||
      !Number.isFinite(step) || step <= 0 || min >= max ||
      (variant === "discrete" && (max - min) / step >= 256) ||
      (Array.isArray(defaultValue) && defaultValue.length > 2)
    ) {
      return streaming ? null : React.createElement(
        "p",
        { role: "status", className: "unsloth-openui-diagnostic" },
        "This control has an invalid range or too many choices.",
      );
    }
    const slider = React.createElement(OpenUISlider, args);
    if (!form || !args.props.rules) return slider;
    // OpenUI 0.20.2 passes a whole array to scalar rules on submit. Check
    // both handles and surface the first failure through its normal form UI.
    const validation: FormValidationContextValue = {
      ...form,
      registerField(name, rules, read) {
        form.registerField(name, rules, () => {
          const values = read() ?? defaultValue;
          if (!Array.isArray(values)) return values;
          return values.find((value) => validate(value, rules) !== undefined) ?? values[0];
        });
      },
    };
    return React.createElement(FormValidationContext.Provider, { value: validation }, slider);
  },
};

// Upstream text components support Markdown images independently of the Image
// component. Stop remote requests after evaluation, including composed strings.
function withoutImages(
  props: Record<string, unknown>,
  fields: readonly string[],
): Record<string, unknown> {
  const clean = { ...props };
  for (const key of fields) {
    const text = clean[key];
    if (typeof text === "string") clean[key] = text.replaceAll("![", "! [");
  }
  return clean;
}

function guardProps(
  name: (typeof PICKED_COMPONENTS)[number],
  guard: (props: Record<string, unknown>) => Record<string, unknown>,
) {
  const component = picked[name];
  const Content = component.component as React.ComponentType<ComponentRenderProps>;
  picked[name] = {
    ...component,
    component: (args: ComponentRenderProps) =>
      React.createElement(Content, { ...args, props: guard(args.props) }),
  };
}

for (const [name, fields] of [
  ["TextContent", ["text"]],
  ["MarkDownRenderer", ["textMarkdown"]],
  ["CardHeader", ["title", "subtitle"]],
  ["Callout", ["title", "description"]],
] as const) {
  guardProps(name, (props) => withoutImages(props, fields));
}

// OptionCards renders its items' Markdown itself; the OptionCard component never mounts.
guardProps("OptionCards", (props) => ({
  ...props,
  items: Array.isArray(props.items)
    ? props.items.map((item) =>
        item?.props ? { ...item, props: withoutImages(item.props, ["title", "subtitle"]) } : item,
      )
    : props.items,
}));

const SPACE: Record<string, string> = {
  none: "0",
  xs: "var(--openui-space-xs)",
  s: "var(--openui-space-s)",
  m: "var(--openui-space-m)",
  l: "var(--openui-space-l)",
  xl: "var(--openui-space-xl)",
  "2xl": "var(--openui-space-2xl)",
};

const ALIGN: Record<string, string> = {
  start: "flex-start",
  center: "center",
  end: "flex-end",
  stretch: "stretch",
  baseline: "baseline",
};

const JUSTIFY: Record<string, string> = {
  start: "flex-start",
  center: "center",
  end: "flex-end",
  between: "space-between",
  around: "space-around",
  evenly: "space-evenly",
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

const Stack = defineComponent({
  name: "Stack",
  props: z.object({
    children: z.array(z.any()),
    direction: z.enum(["row", "column"]).optional(),
    gap: z.enum(["none", "xs", "s", "m", "l", "xl", "2xl"]).optional(),
    align: z.enum(["start", "center", "end", "stretch", "baseline"]).optional(),
    justify: z
      .enum(["start", "center", "end", "between", "around", "evenly"])
      .optional(),
    wrap: z.boolean().optional(),
  }),
  description:
    "Flex container. direction defaults to column. Rows wrap on narrow screens unless wrap is false.",
  component: ({ props, renderNode }) => {
    const direction = props.direction ?? "column";
    const justify =
      props.wrap && props.justify === "between" ? "start" : props.justify;
    return React.createElement(
      "div",
      {
        className: "unsloth-openui-stack",
        "data-direction": direction,
        style: {
          display: "flex",
          flexDirection: direction,
          gap: SPACE[props.gap ?? "m"],
          alignItems: ALIGN[props.align ?? "stretch"],
          justifyContent: JUSTIFY[justify ?? "start"],
          flexWrap: (props.wrap ?? direction === "row") ? "wrap" : "nowrap",
          minWidth: 0,
        },
      },
      renderNode(props.children),
    );
  },
});

const MetricIndicatorInline = defineComponent({
  name: "MetricIndicatorInline",
  props: z.object({
    value: z.string(),
    subtext: z.string().optional(),
    trend: z
      .object({
        direction: z.enum(["up", "down"]),
        value: z.number(),
      })
      .optional(),
  }),
  description:
    "Headline metric with a prominent value, optional subtext and optional trend. Use for the result of a calculation or the most important number.",
  component: ({ props }) => {
    const value = typeof props.value === "string" && !/\b(?:NaN|Infinity)\b/.test(props.value)
      ? props.value.trim()
      : "";
    return React.createElement(
      "div",
      { className: "unsloth-openui-metric" },
      React.createElement(
        "div",
        { className: "unsloth-openui-metric__value" },
        value && value !== "$" ? value : "Unavailable",
      ),
      props.trend
        ? React.createElement(
            "div",
            {
              className: `unsloth-openui-metric__trend unsloth-openui-metric__trend--${props.trend.direction}`,
            },
            `${props.trend.direction === "up" ? "\u2191" : "\u2193"} ${props.trend.value}%`,
          )
        : null,
      props.subtext
        ? React.createElement(
            "div",
            { className: "unsloth-openui-metric__subtext" },
            props.subtext,
          )
        : null,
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
        MetricIndicatorInline.ref,
        picked.Tag.ref,
        picked.Form.ref,
        picked.FormControl.ref,
        Stack.ref,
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
  component: ({ props, renderNode }) => {
    const compactControls =
      !props.direction && props.wrap !== false &&
      Array.isArray(props.children) && props.children.length > 1 &&
      props.children.every(child => child?.typeName === "FormControl");
    return React.createElement(
      OpenUICard,
      {
        variant: props.variant,
        className: compactControls
          ? "unsloth-openui-card unsloth-openui-card--controls"
          : "unsloth-openui-card",
        style: {
          display: "flex",
          flexDirection: props.direction ?? (compactControls ? "row" : "column"),
          flexWrap: (props.wrap ?? compactControls) ? "wrap" : "nowrap",
          gap: SPACE[props.gap ?? "m"],
          width: "100%",
        },
      },
      renderNode(props.children),
    );
  },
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
      "TextArea",
      "Select",
      "SelectItem",
      "DatePicker",
      "Slider",
      "CheckBoxGroup",
      "CheckBoxItem",
      "RadioGroup",
      "RadioItem",
      "Chips",
      "ChipItem",
      "OptionCards",
      "OptionCard",
      "Button",
      "Buttons",
    ],
  },
];

export const openUiLibrary = createLibrary({
  root: "Stack",
  componentGroups: openUiComponentGroups,
  components: [...Object.values(picked), Stack, Card, MetricIndicatorInline, Progress],
  functions: openUiMath,
});

export type OpenUiLibrary = typeof openUiLibrary;
