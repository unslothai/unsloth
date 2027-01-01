// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { defineFunction } from "@openuidev/react-lang";
import { z } from "zod/v4";

function finite(value: number): number {
  if (!Number.isFinite(value)) throw new Error("Calculation is outside the numeric range.");
  return value;
}

const formatters = Array.from(
  { length: 7 },
  (_, digits) =>
    new Intl.NumberFormat("en-US", {
      minimumFractionDigits: digits,
      maximumFractionDigits: digits,
    }),
);

export const openUiMath = [
  defineFunction({
    name: "Pow",
    description: "Raise a finite base to an exponent. Use for powers instead of ** or ^.",
    params: z.object({ base: z.number(), exponent: z.number() }),
    returns: z.number(),
    fn: ({ base, exponent }) => finite(Math.pow(base, exponent)),
  }),
  defineFunction({
    name: "Divide",
    description: "Finite quotient. Use condition ? a : b to handle a zero denominator explicitly.",
    params: z.object({ numerator: z.number(), denominator: z.number() }),
    returns: z.number(),
    fn: ({ numerator, denominator }) => {
      if (denominator === 0) throw new Error("Division by zero.");
      return finite(numerator / denominator);
    },
  }),
  defineFunction({
    name: "Number",
    description: "Convert a decimal input string to a number. Blank and invalid inputs return null.",
    params: z.object({ value: z.union([z.string(), z.number()]) }),
    returns: z.number().nullable(),
    fn: ({ value }) => {
      if (typeof value === "number") return Number.isFinite(value) ? value : null;
      const text = value.trim();
      if (!/^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:e[+-]?\d+)?$/i.test(text)) return null;
      const parsed = Number(text);
      return Number.isFinite(parsed) ? parsed : null;
    },
  }),
  defineFunction({
    name: "Fixed",
    description: "Format a finite number with grouping and exactly 0–6 decimal places (default 2). For display only.",
    params: z.object({ value: z.number(), decimals: z.number().optional() }),
    returns: z.string(),
    fn: ({ value, decimals = 2 }) => {
      const formatter = formatters[decimals];
      if (!formatter) throw new Error("Decimal places must be an integer from 0 to 6.");
      return formatter.format(Object.is(value, -0) ? 0 : finite(value));
    },
  }),
];
