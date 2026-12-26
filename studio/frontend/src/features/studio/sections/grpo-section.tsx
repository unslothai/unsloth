// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { Button } from "@/components/ui/button";
import { Checkbox } from "@/components/ui/checkbox";
import { Input } from "@/components/ui/input";
import { NumberInput } from "@/components/ui/number-input";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import {
  GRPO_REWARD_TYPES,
  type GrpoLossType,
  type GrpoReward,
  type GrpoRewardType,
} from "@/config/training";
import { useTrainingConfigStore } from "@/features/training";
import { type TranslationKey, useT } from "@/i18n";
import { Cancel01Icon, PlusSignIcon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import type { ReactElement } from "react";
import { useShallow } from "zustand/react/shallow";
import { ParamsRow } from "./params-section-controls";

const REWARD_LABEL_KEYS: Record<GrpoRewardType, TranslationKey> = {
  numeric_match: "studio.params.grpoRewardNumericMatch",
  exact_match: "studio.params.grpoRewardExactMatch",
  xml_format: "studio.params.grpoRewardXmlFormat",
  regex_match: "studio.params.grpoRewardRegexMatch",
  length_penalty: "studio.params.grpoRewardLengthPenalty",
};

const LOSS_TYPES: readonly GrpoLossType[] = ["dapo", "grpo", "bnpo", "dr_grpo"];
const DEFAULT = "__default__";

function finiteOr(raw: string, fallback: number): number {
  const value = Number(raw);
  return raw.trim() !== "" && Number.isFinite(value) ? value : fallback;
}

function nullableNumber(raw: string): number | null {
  const value = Number(raw);
  return raw.trim() === "" || !Number.isFinite(value) ? null : value;
}

function newReward(type: GrpoRewardType): GrpoReward {
  if (type === "regex_match") {
    return { type, weight: 0.5, pattern: "" };
  }
  if (type === "length_penalty") {
    return { type, weight: 0.2, targetChars: 1000 };
  }
  return { type, weight: 1 };
}

/** GRPO settings and the built-in reward picker; shown while the GRPO method is selected. */
export function GrpoSection(): ReactElement | null {
  const t = useT();
  const { isGrpo, grpo, setGrpo } = useTrainingConfigStore(
    useShallow((state) => ({
      isGrpo: state.trainingMethod === "grpo",
      grpo: state.grpo,
      setGrpo: state.setGrpo,
    })),
  );
  if (!isGrpo) {
    return null;
  }

  const setReward = (index: number, patch: Partial<GrpoReward>) =>
    setGrpo({
      rewards: grpo.rewards.map((reward, i) =>
        i === index ? { ...reward, ...patch } : reward,
      ),
    });
  const removeReward = (index: number) =>
    setGrpo({ rewards: grpo.rewards.filter((_, i) => i !== index) });
  const addReward = () => {
    const used = new Set(grpo.rewards.map((reward) => reward.type));
    const next = GRPO_REWARD_TYPES.find((type) => !used.has(type)) ?? "regex_match";
    setGrpo({ rewards: [...grpo.rewards, newReward(next)] });
  };

  return (
    <div className="flex flex-col gap-4" data-testid="grpo-section">
      <span className="text-xs font-medium text-muted-foreground">
        {t("studio.params.grpoSettings")}
      </span>
      <ParamsRow
        label={t("studio.params.grpoPromptColumn")}
        tooltip={t("studio.params.grpoColumnTooltip")}
      >
        <Input
          value={grpo.promptColumn}
          placeholder={t("studio.params.grpoColumnAuto")}
          onChange={(event) => setGrpo({ promptColumn: event.target.value })}
          className="w-40 font-mono"
          data-testid="grpo-prompt-column"
        />
      </ParamsRow>
      <ParamsRow
        label={t("studio.params.grpoAnswerColumn")}
        tooltip={t("studio.params.grpoColumnTooltip")}
      >
        <Input
          value={grpo.answerColumn}
          placeholder={t("studio.params.grpoColumnAuto")}
          onChange={(event) => setGrpo({ answerColumn: event.target.value })}
          className="w-40 font-mono"
        />
      </ParamsRow>
      <div className="flex flex-col gap-2">
        <span className="text-xs font-medium text-muted-foreground">
          {t("studio.params.grpoSystemPrompt")}
        </span>
        <Input
          value={grpo.systemPrompt}
          placeholder={t("studio.params.grpoSystemPromptPlaceholder")}
          onChange={(event) => setGrpo({ systemPrompt: event.target.value })}
          className="w-full"
        />
      </div>
      <ParamsRow
        label={t("studio.params.grpoNumGenerations")}
        tooltip={t("studio.params.grpoNumGenerationsTooltip")}
      >
        <NumberInput
          min="2"
          max="64"
          step="1"
          value={grpo.numGenerations}
          onChange={(event) =>
            setGrpo({
              numGenerations: Math.round(
                finiteOr(event.target.value, grpo.numGenerations),
              ),
            })
          }
          className="w-28 font-mono"
          data-testid="grpo-num-generations"
        />
      </ParamsRow>
      <ParamsRow label={t("studio.params.grpoMaxCompletionLength")}>
        <NumberInput
          min="8"
          step="32"
          value={grpo.maxCompletionLength}
          onChange={(event) =>
            setGrpo({
              maxCompletionLength: Math.round(
                finiteOr(event.target.value, grpo.maxCompletionLength),
              ),
            })
          }
          className="w-28 font-mono"
        />
      </ParamsRow>
      <ParamsRow label={t("studio.params.grpoTemperature")}>
        <NumberInput
          min="0.05"
          max="4"
          step="0.1"
          value={grpo.temperature}
          onChange={(event) =>
            setGrpo({
              temperature: finiteOr(event.target.value, grpo.temperature),
            })
          }
          className="w-28 font-mono"
        />
      </ParamsRow>
      <ParamsRow label={t("studio.params.grpoBeta")}>
        <Input
          type="number"
          min="0"
          max="10"
          step="0.01"
          placeholder={t("studio.params.grpoUnslothDefault")}
          value={grpo.beta ?? ""}
          onChange={(event) =>
            setGrpo({ beta: nullableNumber(event.target.value) })
          }
          className="w-48 font-mono"
        />
      </ParamsRow>
      <ParamsRow label={t("studio.params.grpoLossType")}>
        <Select
          value={grpo.lossType ?? DEFAULT}
          onValueChange={(value) =>
            setGrpo({
              lossType: value === DEFAULT ? null : (value as GrpoLossType),
            })
          }
        >
          <SelectTrigger
            className="w-fit min-w-40 max-w-full"
            data-testid="grpo-loss-type"
          >
            <SelectValue />
          </SelectTrigger>
          <SelectContent>
            <SelectItem value={DEFAULT}>
              {t("studio.params.grpoUnslothDefault")}
            </SelectItem>
            {LOSS_TYPES.map((loss) => (
              <SelectItem key={loss} value={loss}>
                {loss}
              </SelectItem>
            ))}
          </SelectContent>
        </Select>
      </ParamsRow>
      <ParamsRow
        label={t("studio.params.grpoUseVllm")}
        tooltip={t("studio.params.grpoUseVllmTooltip")}
      >
        <Checkbox
          aria-label={t("studio.params.grpoUseVllm")}
          checked={grpo.useVllm}
          onCheckedChange={(value) => setGrpo({ useVllm: !!value })}
        />
      </ParamsRow>
      {grpo.useVllm && (
        <>
          <ParamsRow label={t("studio.params.grpoVllmMemory")}>
            <Input
              type="number"
              min="0.1"
              max="0.95"
              step="0.05"
              placeholder={t("studio.params.grpoUnslothDefault")}
              value={grpo.vllmGpuMemoryUtilization ?? ""}
              onChange={(event) =>
                setGrpo({
                  vllmGpuMemoryUtilization: nullableNumber(event.target.value),
                })
              }
              className="w-48 font-mono"
            />
          </ParamsRow>
          <ParamsRow label={t("studio.params.grpoImportanceSampling")}>
            <Select
              value={
                grpo.importanceSamplingCorrection === null
                  ? DEFAULT
                  : grpo.importanceSamplingCorrection
                    ? "on"
                    : "off"
              }
              onValueChange={(value) =>
                setGrpo({
                  importanceSamplingCorrection:
                    value === DEFAULT ? null : value === "on",
                })
              }
            >
              <SelectTrigger className="w-fit min-w-40 max-w-full">
                <SelectValue />
              </SelectTrigger>
              <SelectContent>
                <SelectItem value={DEFAULT}>
                  {t("studio.params.grpoUnslothDefault")}
                </SelectItem>
                <SelectItem value="on">{t("studio.params.grpoOn")}</SelectItem>
                <SelectItem value="off">{t("studio.params.grpoOff")}</SelectItem>
              </SelectContent>
            </Select>
          </ParamsRow>
        </>
      )}

      <div className="flex flex-col gap-2" data-testid="grpo-rewards">
        <span className="text-xs font-medium text-muted-foreground">
          {t("studio.params.grpoRewards")}
        </span>
        <span className="text-xs text-muted-foreground">
          {t("studio.params.grpoRewardsHint")}
        </span>
        {grpo.rewards.map((reward, index) => (
          <div
            // biome-ignore lint/suspicious/noArrayIndexKey: rewards are positional, edited in place, at most 8
            key={index}
            className="flex flex-wrap items-center gap-2 rounded-lg border p-2"
          >
            <Select
              value={reward.type}
              onValueChange={(value) =>
                setReward(index, newReward(value as GrpoRewardType))
              }
            >
              <SelectTrigger
                className="w-fit min-w-48 max-w-full"
                aria-label={t("studio.params.grpoRewards")}
              >
                <SelectValue />
              </SelectTrigger>
              <SelectContent>
                {GRPO_REWARD_TYPES.map((type) => (
                  <SelectItem key={type} value={type}>
                    {t(REWARD_LABEL_KEYS[type])}
                  </SelectItem>
                ))}
              </SelectContent>
            </Select>
            <NumberInput
              step="0.1"
              min="-100"
              max="100"
              aria-label={t("studio.params.grpoWeight")}
              title={t("studio.params.grpoWeight")}
              value={reward.weight}
              onChange={(event) =>
                setReward(index, {
                  weight: finiteOr(event.target.value, reward.weight),
                })
              }
              className="w-20 font-mono"
            />
            {reward.type === "regex_match" && (
              <Input
                aria-label={t("studio.params.grpoPattern")}
                placeholder={t("studio.params.grpoPattern")}
                value={reward.pattern ?? ""}
                onChange={(event) =>
                  setReward(index, { pattern: event.target.value })
                }
                className="w-48 font-mono"
              />
            )}
            {reward.type === "numeric_match" && (
              <Input
                type="number"
                min="0"
                step="0.001"
                aria-label={t("studio.params.grpoTolerance")}
                placeholder={t("studio.params.grpoTolerance")}
                value={reward.tolerance ?? ""}
                onChange={(event) =>
                  setReward(index, {
                    tolerance: nullableNumber(event.target.value) ?? undefined,
                  })
                }
                className="w-40 font-mono"
              />
            )}
            {reward.type === "length_penalty" && (
              <Input
                type="number"
                min="1"
                step="100"
                aria-label={t("studio.params.grpoTargetChars")}
                placeholder={t("studio.params.grpoTargetChars")}
                value={reward.targetChars ?? ""}
                onChange={(event) =>
                  setReward(index, {
                    targetChars:
                      nullableNumber(event.target.value) ?? undefined,
                  })
                }
                className="w-40 font-mono"
              />
            )}
            <Button
              type="button"
              variant="ghost"
              size="icon-xs"
              aria-label={t("studio.params.grpoRemoveReward")}
              onClick={() => removeReward(index)}
            >
              <HugeiconsIcon icon={Cancel01Icon} />
            </Button>
          </div>
        ))}
        {grpo.rewards.length < 8 && (
          <Button
            type="button"
            variant="ghost"
            size="sm"
            className="self-start"
            onClick={addReward}
            data-testid="grpo-add-reward"
          >
            <HugeiconsIcon icon={PlusSignIcon} />
            {t("studio.params.grpoAddReward")}
          </Button>
        )}
      </div>
    </div>
  );
}
