import { Trans, useTranslation } from "react-i18next";
import { Button } from "@/components/ui/button";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { useState } from "react";
import { LuShield, LuUser } from "react-icons/lu";
import ViewerGroupPicker from "./ViewerGroupPicker";

type RoleChangeDialogProps = {
  show: boolean;
  username: string;
  currentRole: string;
  availableRoles: string[];
  availableGroups: string[];
  currentGroups: string[];
  onSave: (role: string, groups: string[]) => Promise<void>;
  onCancel: () => void;
};

export default function RoleChangeDialog({
  show,
  username,
  currentRole,
  availableRoles,
  availableGroups,
  currentGroups,
  onSave,
  onCancel,
}: RoleChangeDialogProps) {
  const { t } = useTranslation(["views/settings"]);
  const [selectedRole, setSelectedRole] = useState<string>(currentRole);
  const [groups, setGroups] = useState(() =>
    currentGroups.filter((group) => availableGroups.includes(group)),
  );
  const [saving, setSaving] = useState(false);
  const groupsUnchanged =
    groups.length === currentGroups.length &&
    groups.every((group) => currentGroups.includes(group));

  return (
    <Dialog open={show} onOpenChange={onCancel}>
      <DialogContent className="max-h-dvh overflow-y-auto sm:max-w-[425px]">
        <DialogHeader>
          <DialogTitle className="text-xl">
            {t("users.dialog.changeRole.title")}
          </DialogTitle>
          <DialogDescription>
            <Trans
              i18nKey="users.dialog.changeRole.desc"
              ns="views/settings"
              values={{ username }}
              components={{
                strong: <span className="font-medium" />,
              }}
            />
          </DialogDescription>
        </DialogHeader>

        <div className="py-3">
          <div className="mb-4 text-sm text-muted-foreground">
            <p>{t("users.dialog.changeRole.roleInfo.intro")}</p>
            <ul className="mt-2 list-disc space-y-1 pl-5">
              <li>
                <span className="font-medium">
                  {t("users.dialog.changeRole.roleInfo.admin")}
                </span>
                : {t("users.dialog.changeRole.roleInfo.adminDesc")}
              </li>
              <li>
                <span className="font-medium">
                  {t("users.dialog.changeRole.roleInfo.viewer")}
                </span>
                : {t("users.dialog.changeRole.roleInfo.viewerDesc")}
              </li>
              {availableRoles
                .filter((role) => role !== "admin" && role !== "viewer")
                .map((role) => (
                  <li key={role}>
                    <span className="font-medium">{role}</span>:{" "}
                    {t("users.dialog.changeRole.roleInfo.customDesc")}
                  </li>
                ))}
            </ul>
          </div>

          <Select value={selectedRole} onValueChange={setSelectedRole}>
            <SelectTrigger className="w-full">
              <SelectValue placeholder={t("users.dialog.changeRole.select")} />
            </SelectTrigger>
            <SelectContent>
              {availableRoles.map((role) => (
                <SelectItem
                  key={role}
                  value={role}
                  className="flex items-center gap-2"
                >
                  <div className="flex items-center gap-2">
                    {role === "admin" ? (
                      <LuShield className="size-4 text-primary" />
                    ) : role === "viewer" ? (
                      <LuUser className="size-4 text-primary" />
                    ) : (
                      <LuUser className="size-4 text-muted-foreground" />
                    )}
                    <span>
                      {role === "admin"
                        ? t("role.admin", { ns: "common" })
                        : role === "viewer"
                          ? t("role.viewer", { ns: "common" })
                          : role}
                    </span>
                  </div>
                </SelectItem>
              ))}
            </SelectContent>
          </Select>
        </div>

        {selectedRole === "viewer" && (
          <ViewerGroupPicker
            groups={availableGroups}
            selected={groups}
            onChange={setGroups}
          />
        )}
        <DialogFooter>
          <Button
            aria-label={t("button.cancel", { ns: "common" })}
            onClick={onCancel}
            type="button"
          >
            {t("button.cancel", { ns: "common" })}
          </Button>
          <Button
            variant="select"
            aria-label={t("button.save", { ns: "common" })}
            onClick={async () => {
              setSaving(true);
              try {
                await onSave(
                  selectedRole,
                  selectedRole === "viewer" ? groups : [],
                );
              } finally {
                setSaving(false);
              }
            }}
            type="button"
            disabled={
              saving || (selectedRole === currentRole && groupsUnchanged)
            }
          >
            {t("button.save", { ns: "common" })}
          </Button>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  );
}
