import {
  Select,
  SelectContent,
  SelectGroup,
  SelectItem,
  SelectLabel,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { useTranslation } from "react-i18next";

const implemented = [
  ["R01", "no_motion"],
  ["R02", "motion"],
  ["R09", "zone_enter"],
  ["R10", "zone_exit"],
  ["R22", "object_detected"],
  ["R81", "camera_offline"],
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

export default function AlertRuleTypeSelect({
  value,
  onChange,
}: {
  value: AlertRuleType;
  onChange: (type: AlertRuleType) => void;
}) {
  const { t } = useTranslation(["views/alertRules"]);
  return (
    <div className="grid gap-1 text-sm">
      <label htmlFor="alert-rule-type">{t("type")}</label>
      <Select
        value={implemented.find(([, type]) => type === value)?.[0]}
        onValueChange={(id) => {
          const type = typeById.get(id);
          if (type) onChange(type);
        }}
      >
        <SelectTrigger
          id="alert-rule-type"
          className="rounded-full px-4 font-bold"
        >
          <SelectValue />
        </SelectTrigger>
        <SelectContent className="max-h-[min(24rem,var(--radix-select-content-available-height))] w-[var(--radix-select-trigger-width)]">
          {sections.map(([section, first, last]) => (
            <SelectGroup key={section}>
              <SelectLabel>{t(`ruleSections.${section}`)}</SelectLabel>
              {Array.from({ length: last - first + 1 }, (_, offset) => {
                const id = `R${String(first + offset).padStart(2, "0")}`;
                const type = typeById.get(id);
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
            </SelectGroup>
          ))}
        </SelectContent>
      </Select>
    </div>
  );
}
