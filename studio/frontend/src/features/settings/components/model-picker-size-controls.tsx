// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { Slider } from "@/components/ui/slider";
import { Switch } from "@/components/ui/switch";
import { useChatRuntimeStore } from "@/features/chat/stores/chat-runtime-store";
import { NumericValueInput } from "@/features/model-picker/components/numeric-value-input";
import { useT } from "@/i18n";
import {
  MODEL_PICKER_SIZE_RANGE,
  type ModelPickerSize,
  isDefaultModelPickerSize,
  useModelPickerSizeStore,
} from "../stores/model-picker-size-store";
import { SettingsResetButton } from "./settings-reset-button";
import { SettingsRow } from "./settings-row";
import { SettingsSection } from "./settings-section";

function SizeSlider({
  label,
  value,
  range,
  shown,
  unit,
  onChange,
}: {
  label: string;
  value: number;
  range: { min: number; max: number; step: number };
  shown?: string;
  unit: string;
  onChange: (value: number) => void;
}) {
  return (
    <div className="flex w-64 items-center gap-3">
      <Slider
        value={[value]}
        min={range.min}
        max={range.max}
        step={range.step}
        onValueChange={(values: number[]) => onChange(values[0])}
        aria-label={label}
      />
      <NumericValueInput
        value={value}
        min={range.min}
        max={range.max}
        step={range.step}
        onChange={onChange}
        displayValue={shown}
        formatValue={(v) => `${v}${unit}`}
        ariaLabel={label}
        className="panel-field h-8 w-[calc(84px*var(--ui-space-scale,1))] shrink-0"
        fixedWidth={true}
      />
    </div>
  );
}

export function ModelPickerSizeSection() {
  const t = useT();
  const size = useModelPickerSizeStore((s) => s.size);
  const patch = useModelPickerSizeStore((s) => s.patch);
  const reset = useModelPickerSizeStore((s) => s.reset);
  const monochrome = useChatRuntimeStore((s) => s.pickerMonochromeIcons);
  const setMonochrome = useChatRuntimeStore((s) => s.setPickerMonochromeIcons);
  const auto = t("settings.chat.modelPickerSize.auto");
  const set = (key: keyof ModelPickerSize) => (value: number) =>
    patch({ [key]: value });
  return (
    <SettingsSection
      title={t("settings.chat.modelPickerSize.title")}
      action={
        <SettingsResetButton
          size="sm"
          pristine={isDefaultModelPickerSize(size) && !monochrome}
          label={t("settings.chat.modelPickerSize.reset")}
          onReset={() => {
            reset();
            setMonochrome(false);
          }}
        />
      }
    >
      <SettingsRow
        label={t("settings.chat.modelPickerSize.width")}
        description={t("settings.chat.modelPickerSize.widthDescription")}
      >
        <SizeSlider
          label={t("settings.chat.modelPickerSize.width")}
          value={size.width ?? MODEL_PICKER_SIZE_RANGE.width.auto}
          range={MODEL_PICKER_SIZE_RANGE.width}
          shown={size.width === null ? auto : undefined}
          unit=" px"
          onChange={set("width")}
        />
      </SettingsRow>
      <SettingsRow
        label={t("settings.chat.modelPickerSize.height")}
        description={t("settings.chat.modelPickerSize.heightDescription")}
      >
        <SizeSlider
          label={t("settings.chat.modelPickerSize.height")}
          value={size.height ?? MODEL_PICKER_SIZE_RANGE.height.auto}
          range={MODEL_PICKER_SIZE_RANGE.height}
          shown={size.height === null ? auto : undefined}
          unit=" px"
          onChange={set("height")}
        />
      </SettingsRow>
      <SettingsRow
        label={t("settings.chat.modelPickerSize.scale")}
        description={t("settings.chat.modelPickerSize.scaleDescription")}
      >
        <SizeSlider
          label={t("settings.chat.modelPickerSize.scale")}
          value={size.scale}
          range={MODEL_PICKER_SIZE_RANGE.scale}
          unit="%"
          onChange={set("scale")}
        />
      </SettingsRow>
      <SettingsRow
        label={t("settings.chat.modelSelection.pickerMonochromeIcons")}
        description={t(
          "settings.chat.modelSelection.pickerMonochromeIconsDescription",
        )}
      >
        <Switch
          aria-label={t("settings.chat.modelSelection.pickerMonochromeIcons")}
          checked={monochrome}
          onCheckedChange={setMonochrome}
        />
      </SettingsRow>
    </SettingsSection>
  );
}
