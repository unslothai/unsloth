// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// Load first: typescript-eslint needs the TypeScript 6 API.
import "./scripts/eslint-typescript6.cjs";

import js from "@eslint/js";
import reactHooks from "eslint-plugin-react-hooks";
import reactRefresh from "eslint-plugin-react-refresh";
import { defineConfig, globalIgnores } from "eslint/config";
import globals from "globals";
import tseslint from "typescript-eslint";


// A CSS-variable fallback written as `0px` is canonically unitless `0`.
const localRules = {
  rules: {
    "no-px-zero-fallback": {
      meta: {
        type: "problem",
        messages: {
          unitless:
            "Use a unitless 0 fallback here: `var(--name, 0)`, not `var(--name, 0px)`.",
        },
        schema: [],
      },
      create(context) {
        return {
          Literal(node) {
            if (
              typeof node.value === "string" &&
              /var\(--[\w-]+,\s*0px\s*\)/.test(node.value)
            ) {
              context.report({ node, messageId: "unitless" });
            }
          },
        };
      },
    },
  },
};

export default defineConfig([
  globalIgnores(["dist", "**/._*"]),
  {
    files: ["**/*.{ts,tsx}"],
    extends: [
      js.configs.recommended,
      tseslint.configs.recommended,
      reactHooks.configs.flat.recommended,
      reactRefresh.configs.vite,
    ],
    languageOptions: {
      ecmaVersion: 2020,
      globals: globals.browser,
    },
    rules: {
      "react-refresh/only-export-components": [
        "warn",
        { allowConstantExport: true },
      ],
      "no-restricted-imports": [
        "error",
        {
          patterns: [
            {
              group: ["@/features/*/*"],
              message: "Import from feature index only: @/features/[name]",
            },
            {
              group: ["../features/*/**"],
              message: "Use absolute imports: @/features/[name]",
            },
          ],
        },
      ],
    },
  },
  {
    files: ["src/**/*.{ts,tsx}"],
    plugins: { local: localRules },
    rules: { "local/no-px-zero-fallback": "error" },
  },
  {
    // No React
    files: [
      "src/features/model-picker/components/model-selector/connected-model-meta.ts",
    ],
    rules: { "no-restricted-imports": "off" },
  },
]);
