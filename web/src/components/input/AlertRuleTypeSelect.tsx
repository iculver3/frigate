import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { useState } from "react";
import { useTranslation } from "react-i18next";

const implemented = [
  ["R01", "no_motion"],
  ["R02", "motion"],
  ["R09", "zone_enter"],
  ["R10", "zone_exit"],
  ["R11", "zone_occupied"],
  ["R12", "zone_vacant"],
  ["R16", "zone_after_hours"],
  ["R22", "object_detected"],
  ["R37", "possible_fall"],
  ["R61", "smoke_detected"],
  ["R62", "fire_detected"],
  ["R71", "loud_noise"],
  ["R72", "extended_loud_noise"],
  ["R74", "possible_glass_breaking"],
  ["R75", "possible_gunshot"],
  ["R77", "alarm_detected"],
  ["R81", "camera_offline"],
  ["R82", "camera_restored"],
  ["R83", "stream_frozen"],
  ["R84", "camera_obstructed"],
  ["R85", "camera_moved"],
  ["R89", "low_frame_rate"],
  ["R90", "recording_failure"],
  ["R95", "connection_instability"],
  ["R101", "extended_inactivity"],
] as const;

export type AlertRuleType = (typeof implemented)[number][1];
const typeById = new Map<string, AlertRuleType>(implemented);

// The design assigns each section a contiguous range of stable rule IDs.
const sections = [
  ["motion", 1, 7],
  ["zone", 8, 21],
  ["object", 22, 34],
  ["behavior", 35, 48],
  ["vehicle", 49, 60],
  ["environment", 61, 70],
  ["audio", 71, 80],
  ["health", 81, 95],
  ["compound", 96, 107],
] as const;

const catalog = sections.map(([section, first, last]) => ({
  section,
  rules: Array.from({ length: last - first + 1 }, (_, offset) => {
    const id = `R${String(first + offset).padStart(2, "0")}`;
    return { id, type: typeById.get(id) };
  }),
}));

export default function AlertRuleTypeSelect({
  value,
  onChange,
}: {
  value: AlertRuleType | "";
  onChange: (type: AlertRuleType | "") => void;
}) {
  const { t } = useTranslation(["views/alertRules"]);
  const [browsing, setBrowsing] = useState<string>("motion");
  const { section, rules } =
    catalog.find((group) =>
      value
        ? group.rules.some((rule) => rule.type === value)
        : group.section === browsing,
    ) ?? catalog[0];
  return (
    <>
      <label className="grid gap-1 text-sm">
        {t("section")}
        <select
          className="w-full rounded-full border border-input bg-background px-4 py-2 text-primary"
          value={section}
          onChange={(event) => {
            setBrowsing(event.target.value);
            onChange("");
          }}
        >
          {catalog.map((group) => (
            <option key={group.section} value={group.section}>
              {t(`ruleSections.${group.section}`)}
            </option>
          ))}
        </select>
      </label>
      <div className="grid gap-1 text-sm">
        <label htmlFor="alert-rule-type">{t("type")}</label>
        <Select
          key={section}
          value={rules.find((rule) => rule.type === value)?.id ?? ""}
          onValueChange={(id) => {
            const type = rules.find((rule) => rule.id === id)?.type;
            if (type) onChange(type);
          }}
        >
          <SelectTrigger
            id="alert-rule-type"
            className="rounded-full px-4 font-bold"
          >
            <SelectValue
              placeholder={
                rules.some((rule) => rule.type)
                  ? t("chooseRule")
                  : t("noImplementedRules")
              }
            />
          </SelectTrigger>
          <SelectContent className="max-h-[min(24rem,var(--radix-select-content-available-height))] w-[var(--radix-select-trigger-width)]">
            {rules.map(({ id, type }) => {
              const label = type ? t(type) : t(`plannedRules.${id}`);
              return (
                <SelectItem
                  key={id}
                  value={id}
                  textValue={label}
                  disabled={!type}
                  className={type ? "font-bold" : undefined}
                >
                  {id}: {label}
                </SelectItem>
              );
            })}
          </SelectContent>
        </Select>
      </div>
    </>
  );
}
