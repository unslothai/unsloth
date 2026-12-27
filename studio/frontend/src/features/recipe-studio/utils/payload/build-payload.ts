// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { Edge, XYPosition } from "@xyflow/react";
import type {
  LayoutDirection,
  ModelConfig,
  ModelProviderConfig,
  NodeConfig,
  RecipeNode,
  RecipeProcessorConfig,
} from "../../types";
import { isSemanticRelation } from "../graph/relations";
import { getConfigErrors } from "../index";
import {
  getDefaultDataSourceHandle,
  getDefaultDataTargetHandle,
  getDefaultSemanticSourceHandle,
  getDefaultSemanticTargetHandle,
  isDataSourceHandle,
  isDataTargetHandle,
  isSemanticSourceHandle,
  isSemanticTargetHandle,
  normalizeRecipeHandleId,
} from "../handles";
import { readNodeWidth } from "../rf-node-dimensions";
import {
  buildExpressionColumn,
  buildImageColumn,
  buildLlmColumn,
  buildModelConfig,
  buildModelProvider,
  buildProcessors,
  buildSamplerColumn,
  buildSeedConfig,
  buildSeedDropProcessor,
  buildToolProfilePayload,
  buildValidatorColumn,
  pickFirstSeedConfig,
} from "./builders";
import type { RecipePayloadResult } from "./types";
import {
  validateModelAliasKinds,
  validateModelAliasLinks,
  validateModelConfigProviders,
  validateSubcategoryConfigs,
  validateTimedeltaConfigs,
  validateValidatorConfigs,
  validateUsedProviders,
} from "./validate";
import { isLikelyImageValue } from "../image-preview";

function pushUniqueJson(
  label: string,
  key: string,
  item: Record<string, unknown>,
  seen: Map<string, string>,
  out: Record<string, unknown>[],
  errors: string[],
): void {
  const serialized = JSON.stringify(item);
  const existing = seen.get(key);
  if (existing && existing !== serialized) {
    errors.push(`${label} ${key}: conflicting definitions.`);
    return;
  }
  if (!existing) {
    seen.set(key, serialized);
    out.push(item);
  }
}

function collectAdvancedOpenByNode(
  configs: Record<string, NodeConfig>,
): Record<string, boolean> {
  const out: Record<string, boolean> = {};
  for (const config of Object.values(configs)) {
    if (
      !(
        config.kind === "sampler" ||
        config.kind === "llm" ||
        config.kind === "validator" ||
        config.kind === "seed"
      )
    ) {
      continue;
    }
    if (config.advancedOpen !== true) {
      continue;
    }
    out[config.name] = true;
  }
  return out;
}

// The endpoint also reads a number sent as text.
function readImageNumber(value: unknown): unknown {
  return typeof value === "string" && value.trim() ? Number(value) : value;
}

// Studio's /v1/images/generations bounds; a remote image provider keeps its own.
function validateLocalImageOptions(
  name: string,
  built: Record<string, unknown>,
  errors: string[],
): void {
  const params = built.inference_parameters as
    { extra_body?: Record<string, unknown> } | undefined;
  const options = params?.extra_body ?? {};
  // The endpoint reads null as unset, and an empty size as auto.
  const rawSize = options.size ?? "auto";
  const size =
    typeof rawSize === "string" ? rawSize.trim().toLowerCase() : rawSize;
  const steps = readImageNumber(options.steps) ?? undefined;
  const guidance = readImageNumber(options.guidance) ?? undefined;
  if (size !== "" && size !== "auto") {
    const shape = `Model ${name}: image size must look like 1024x1024.`;
    const sides =
      typeof size === "string" && /^\d+\s*x\s*\d+$/.test(size)
        ? size.split("x").map(Number)
        : null;
    if (!sides) {
      // The size field reports its own shape error; this catches one set in extra_body.
      if (!errors.includes(shape)) {
        errors.push(shape);
      }
    } else if (
      sides.some((side) => side < 256 || side > 2048 || side % 16 !== 0)
    ) {
      errors.push(
        `Model ${name}: image size must be 256 to 2048 on each side, in steps of 16.`,
      );
    }
  }
  if (
    steps !== undefined &&
    !(
      typeof steps === "number" &&
      Number.isInteger(steps) &&
      steps >= 1 &&
      steps <= 100
    )
  ) {
    errors.push(
      `Model ${name}: image steps must be a whole number from 1 to 100.`,
    );
  }
  if (
    guidance !== undefined &&
    !(typeof guidance === "number" && guidance >= 0 && guidance <= 20)
  ) {
    errors.push(`Model ${name}: image guidance must be 0 to 20.`);
  }
}

// biome-ignore lint/complexity/noExcessiveCognitiveComplexity: payload build
export function buildRecipePayload(
  configs: Record<string, NodeConfig>,
  nodes: RecipeNode[],
  edges: Edge[],
  processors: RecipeProcessorConfig[] = [],
  layoutDirection: LayoutDirection = "LR",
  auxNodePositions: Record<string, XYPosition> = {},
): RecipePayloadResult {
  const errors: string[] = [];
  const columns: Record<string, unknown>[] = [];
  const modelAliases = new Set<string>();
  const modelProviderNames = new Set<string>();
  const localProviderNames = new Set<string>();
  const modelProviders: Record<string, unknown>[] = [];
  const mcpProviders: Record<string, unknown>[] = [];
  const modelConfigs: Record<string, unknown>[] = [];
  const toolConfigs: Record<string, unknown>[] = [];
  const modelProviderConfigs: ModelProviderConfig[] = [];
  const modelConfigConfigs: ModelConfig[] = [];
  const llmToolAliasesUsed = new Set<string>();
  const importedMcpProviders = new Set<string>();
  const mcpProviderJsonByName = new Map<string, string>();
  const toolConfigJsonByAlias = new Map<string, string>();
  const nameSet = new Set<string>();
  const nameToConfig = new Map<string, NodeConfig>();
  const allNameToConfig = new Map<string, NodeConfig>();
  const firstSeed = pickFirstSeedConfig(configs);

  for (const config of Object.values(configs)) {
    if (config.kind === "seed") {
      continue;
    }
    allNameToConfig.set(config.name, config);
  }

  for (const node of nodes) {
    const config = configs[node.id];
    if (!config) {
      continue;
    }
    for (const error of getConfigErrors(config)) {
      errors.push(`${config.name}: ${error}`);
    }
    if (config.kind !== "seed") {
      if (nameSet.has(config.name)) {
        errors.push(`Duplicate node name: ${config.name}.`);
      }
      nameSet.add(config.name);
    }

    if (config.kind === "sampler") {
      nameToConfig.set(config.name, config);
      columns.push(buildSamplerColumn(config, errors));
      continue;
    }
    if (config.kind === "llm") {
      if (config.image_context?.enabled) {
        const imageContext = config.image_context;
        const columnName = imageContext.column_name.trim();
        if (columnName) {
          if (firstSeed?.seed_columns && firstSeed.seed_columns.length > 0) {
            if (!firstSeed.seed_columns.includes(columnName)) {
              errors.push(
                `LLM ${config.name}: image context column '${columnName}' not found in seed columns.`,
              );
            }
          }
          const previewRows = firstSeed?.seed_preview_rows ?? [];
          if (previewRows.length > 0) {
            const hasImageLikeValue = previewRows.some((row) =>
              isLikelyImageValue(row[columnName]),
            );
            if (!hasImageLikeValue) {
              errors.push(
                `LLM ${config.name}: image context column '${columnName}' has no image-like values in preview rows.`,
              );
            }
          }
        }
      }
      columns.push(buildLlmColumn(config, errors));
      if (config.model_alias) {
        modelAliases.add(config.model_alias);
      }
      const toolAlias = config.tool_alias?.trim();
      if (toolAlias) {
        llmToolAliasesUsed.add(toolAlias);
      }
      nameToConfig.set(config.name, config);
      continue;
    }
    if (config.kind === "expression") {
      columns.push(buildExpressionColumn(config, errors));
      nameToConfig.set(config.name, config);
      continue;
    }
    if (config.kind === "image") {
      columns.push(buildImageColumn(config));
      if (config.model_alias) {
        modelAliases.add(config.model_alias);
      }
      nameToConfig.set(config.name, config);
      continue;
    }
    if (config.kind === "validator") {
      columns.push(buildValidatorColumn(config, errors, allNameToConfig));
      nameToConfig.set(config.name, config);
      continue;
    }
    if (config.kind === "seed") {
      // seed-dataset columns are added by DataDesigner.
      continue;
    }
    if (config.kind === "markdown_note") {
      continue;
    }
    if (config.kind === "model_provider") {
      modelProviderNames.add(config.name);
      if (config.is_local) {
        localProviderNames.add(config.name);
      }
      modelProviders.push(buildModelProvider(config, errors));
      modelProviderConfigs.push(config);
      continue;
    }
    if (config.kind === "tool_config") {
      const built = buildToolProfilePayload(config, errors);
      for (const { imported, ...provider } of built.mcp_providers) {
        if (imported) importedMcpProviders.add(String(provider.name));
        pushUniqueJson(
          "MCP provider",
          String(provider.name),
          provider,
          mcpProviderJsonByName,
          mcpProviders,
          errors,
        );
      }
      if (built.tool_config) {
        pushUniqueJson(
          "Tool config",
          String(built.tool_config.tool_alias),
          built.tool_config,
          toolConfigJsonByAlias,
          toolConfigs,
          errors,
        );
      }
      continue;
    }
    modelConfigs.push(buildModelConfig(config, errors));
    modelConfigConfigs.push(config);
  }

  validateSubcategoryConfigs(configs, nameToConfig, errors);
  validateTimedeltaConfigs(configs, nameToConfig, errors);
  validateValidatorConfigs(configs, nameToConfig, errors);
  validateModelAliasLinks(modelAliases, modelConfigConfigs, errors);
  validateModelAliasKinds(configs, modelConfigConfigs, errors);
  const defaultProvider = modelProviderConfigs[0]?.name ?? "";
  validateModelConfigProviders(
    modelConfigConfigs,
    modelAliases,
    modelProviderNames,
    localProviderNames,
    errors,
    defaultProvider,
  );
  validateUsedProviders(
    modelProviderConfigs,
    modelConfigConfigs,
    errors,
    modelAliases,
  );
  // A local image preset runs the loaded image model, so a chat model kept from Text mode doesn't go out.
  modelConfigConfigs.forEach((config, index) => {
    if (
      config.generation === "image" &&
      localProviderNames.has(config.provider.trim() || defaultProvider)
    ) {
      // An unused preset never reaches the endpoint, so only a used one is checked.
      if (modelAliases.has(config.name)) {
        validateLocalImageOptions(config.name, modelConfigs[index], errors);
      }
      modelConfigs[index] = {
        ...modelConfigs[index],
        model: "local",
        // biome-ignore lint/style/useNamingConvention: api schema
        gguf_variant: undefined,
      };
    }
  });
  for (const toolAlias of llmToolAliasesUsed) {
    if (!toolConfigJsonByAlias.has(toolAlias)) {
      errors.push(`Tool alias ${toolAlias}: missing tool config.`);
    }
  }

  const uiNodes = nodes.flatMap((node) => {
    const config = configs[node.id];
    if (!config) {
      return [];
    }
    const width = readNodeWidth(node);
    if (config.kind === "markdown_note") {
      return [
        {
          id: config.name,
          x: node.position.x,
          y: node.position.y,
          ...(width !== null ? { width } : {}),
          node_type: "markdown_note" as const,
          name: config.name,
          markdown: config.markdown,
          note_color: config.note_color,
          note_opacity: config.note_opacity,
        },
      ];
    }
    if (config.kind === "tool_config") {
      const toolsByProvider = Object.fromEntries(
        Object.entries(config.fetched_tools_by_provider ?? {}).flatMap(
          ([providerName, tools]) => {
            const name = providerName.trim();
            const values = Array.from(
              new Set(tools.map((tool) => tool.trim()).filter(Boolean)),
            );
            return name && values.length > 0 ? [[name, values]] : [];
          },
        ),
      );
      return [
        {
          id: config.name,
          x: node.position.x,
          y: node.position.y,
          ...(width !== null ? { width } : {}),
          node_type: "tool_config" as const,
          ...(Object.keys(toolsByProvider).length > 0 && {
            tools_by_provider: toolsByProvider,
          }),
        },
      ];
    }
    return [
      {
        id: config.name,
        x: node.position.x,
        y: node.position.y,
        ...(width !== null ? { width } : {}),
      },
    ];
  });

  const uiEdges = edges.flatMap((edge) => {
    const source = edge.source ? configs[edge.source] : null;
    const target = edge.target ? configs[edge.target] : null;
    if (!(source && target)) {
      return [];
    }
    if (source.kind === "markdown_note" || target.kind === "markdown_note") {
      return [];
    }
    const semantic =
      edge.type === "semantic" || isSemanticRelation(source, target);
    const sourceHandleNormalized = normalizeRecipeHandleId(edge.sourceHandle);
    const targetHandleNormalized = normalizeRecipeHandleId(edge.targetHandle);
    const semanticSourceDefault =
      source.kind === "llm"
        ? getDefaultDataSourceHandle(layoutDirection)
        : getDefaultSemanticSourceHandle(layoutDirection);
    const semanticTargetDefault =
      (target.kind === "llm" || target.kind === "image")
        ? getDefaultDataTargetHandle(layoutDirection)
        : getDefaultSemanticTargetHandle(layoutDirection);
    let sourceHandle = getDefaultDataSourceHandle(layoutDirection);
    let targetHandle = getDefaultDataTargetHandle(layoutDirection);

    if (semantic) {
      sourceHandle =
        isSemanticSourceHandle(sourceHandleNormalized) ||
        isDataSourceHandle(sourceHandleNormalized)
          ? sourceHandleNormalized ?? semanticSourceDefault
          : semanticSourceDefault;
      targetHandle =
        isSemanticTargetHandle(targetHandleNormalized) ||
        isDataTargetHandle(targetHandleNormalized)
          ? targetHandleNormalized ?? semanticTargetDefault
          : semanticTargetDefault;
    } else {
      sourceHandle = isDataSourceHandle(sourceHandleNormalized)
        ? sourceHandleNormalized ?? getDefaultDataSourceHandle(layoutDirection)
        : getDefaultDataSourceHandle(layoutDirection);
      targetHandle = isDataTargetHandle(targetHandleNormalized)
        ? targetHandleNormalized ?? getDefaultDataTargetHandle(layoutDirection)
        : getDefaultDataTargetHandle(layoutDirection);
    }
    return [
      {
        from: source.name,
        to: target.name,
        type: semantic ? "semantic" : "canvas",
        source_handle: sourceHandle ?? undefined,
        target_handle: targetHandle ?? undefined,
      },
    ];
  });
  const uiAuxNodes = Object.entries(auxNodePositions).flatMap(
    ([auxId, position]) => {
      const match = /^aux-([^-]+)-(.+)$/.exec(auxId);
      if (!match) {
        return [];
      }
      const [, llmId, key] = match;
      const llmConfig = configs[llmId];
      if (!(llmConfig && llmConfig.kind === "llm")) {
        return [];
      }
      return [
        {
          llm: llmConfig.name,
          key,
          x: position.x,
          y: position.y,
        },
      ];
    },
  );
  const recipeProcessors = buildProcessors(processors, errors);
  const seedConfig = firstSeed ? buildSeedConfig(firstSeed, errors) : undefined;
  const seedDropProcessor = firstSeed
    ? buildSeedDropProcessor(firstSeed, errors)
    : null;
  if (seedDropProcessor) {
    recipeProcessors.push(seedDropProcessor);
  }
  const uiAdvancedOpenByNode = collectAdvancedOpenByNode(configs);

  return {
    errors,
    payload: {
      recipe: {
        // biome-ignore lint/style/useNamingConvention: api schema
        model_providers: modelProviders,
        // biome-ignore lint/style/useNamingConvention: api schema
        mcp_providers: mcpProviders.map((provider) =>
          importedMcpProviders.has(String(provider.name))
            ? { ...provider, imported: true }
            : provider,
        ),
        // biome-ignore lint/style/useNamingConvention: api schema
        model_configs: modelConfigs,
        // biome-ignore lint/style/useNamingConvention: api schema
        seed_config: seedConfig,
        // biome-ignore lint/style/useNamingConvention: api schema
        tool_configs: toolConfigs,
        columns,
        processors: recipeProcessors,
      },
      run: {
        rows: 5,
        preview: true,
        // biome-ignore lint/style/useNamingConvention: api schema
        output_formats: ["jsonl"],
      },
      ui: {
        nodes: uiNodes,
        edges: uiEdges,
        layout_direction: layoutDirection,
        ...(uiAuxNodes.length > 0 && { aux_nodes: uiAuxNodes }),
        ...(firstSeed && { seed_source_type: firstSeed.seed_source_type }),
        ...(firstSeed && { seed_columns: firstSeed.seed_columns ?? [] }),
        ...(firstSeed && {
          seed_drop_columns: firstSeed.seed_drop_columns ?? [],
        }),
        ...(firstSeed && {
          seed_preview_rows: firstSeed.seed_preview_rows ?? [],
        }),
        ...(firstSeed?.seed_total_rows !== undefined && {
          seed_total_rows: firstSeed.seed_total_rows,
        }),
        ...(firstSeed &&
          firstSeed.local_file_name !== undefined && {
            local_file_name: firstSeed.local_file_name,
          }),
        ...(firstSeed &&
          firstSeed.unstructured_file_ids !== undefined && {
            unstructured_file_ids: firstSeed.unstructured_file_ids,
            unstructured_file_names: firstSeed.unstructured_file_names,
            unstructured_file_sizes: firstSeed.unstructured_file_sizes,
          }),
        ...(firstSeed?.unstructured_upload_uid?.trim() && {
          unstructured_upload_uid: firstSeed.unstructured_upload_uid,
        }),
        ...(firstSeed &&
          firstSeed.unstructured_chunk_size !== undefined && {
            unstructured_chunk_size: firstSeed.unstructured_chunk_size,
          }),
        ...(firstSeed &&
          firstSeed.unstructured_chunk_overlap !== undefined && {
            unstructured_chunk_overlap: firstSeed.unstructured_chunk_overlap,
          }),
        ...(Object.keys(uiAdvancedOpenByNode).length > 0 && {
          // biome-ignore lint/style/useNamingConvention: ui schema
          advanced_open_by_node: uiAdvancedOpenByNode,
        }),
      },
    },
  };
}
