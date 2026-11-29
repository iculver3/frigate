import { Checkbox } from "@/components/ui/checkbox";
import { useTranslation } from "react-i18next";

type ViewerGroupPickerProps = {
  groups: string[];
  selected: string[];
  onChange: (groups: string[]) => void;
};

export default function ViewerGroupPicker({
  groups,
  selected,
  onChange,
}: ViewerGroupPickerProps) {
  const { t } = useTranslation("views/settings");

  return (
    <fieldset className="space-y-2">
      <legend className="text-sm font-medium">{t("users.groups.title")}</legend>
      <p className="text-xs text-muted-foreground">{t("users.groups.hint")}</p>
      <div className="max-h-40 space-y-1 overflow-y-auto">
        {groups.map((group) => (
          <label key={group} className="flex items-center gap-2 text-sm">
            <Checkbox
              checked={selected.includes(group)}
              onCheckedChange={(checked) =>
                onChange(
                  checked === true
                    ? [...selected, group]
                    : selected.filter((name) => name !== group),
                )
              }
            />
            {group}
          </label>
        ))}
      </div>
    </fieldset>
  );
}
