// SPDX-License-Identifier: AGPL-3.0-only

export interface GgufRuntimeRequirement {
  distribution_id: string;
  release_tag: string;
  status: "requires_qualified_runtime" | "qualified_runtime_registered";
  qualified_runtime_ids: string[];
}

export interface GgufRuntimeAwareVariant {
  runtime_requirement?: GgufRuntimeRequirement | null;
}

export function requiresQualifiedGgufRuntime(variant: GgufRuntimeAwareVariant): boolean {
  // A registered profile is not a current launch approval. This label is
  // advisory; actual model, device and runtime authority stays server-side.
  return variant.runtime_requirement?.status === "requires_qualified_runtime"
    || variant.runtime_requirement?.status === "qualified_runtime_registered";
}

export function withGgufRuntimeRequirementLabel(
  label: string,
  variant: GgufRuntimeAwareVariant,
): string {
  if (!requiresQualifiedGgufRuntime(variant)) return label;
  const installed = variant.runtime_requirement?.status === "qualified_runtime_registered";
  const provider = variant.runtime_requirement?.distribution_id === "prismml" ? "PrismML" : "Qualified";
  const name = installed ? `${provider} runtime installed; select it` : `${provider} runtime required`;
  return `${label} · ${name}`;
}
