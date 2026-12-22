import { FaCircleCheck, FaCircleXmark } from "react-icons/fa6";
import { useCallback, useState } from "react";
import axios from "axios";
import { Button } from "../ui/button";
import { isDesktop, isMobile } from "react-device-detect";
import { FaCompactDisc } from "react-icons/fa";
import { HiTrash } from "react-icons/hi";
import { ReviewSegment } from "@/types/review";
import { MAX_BATCH_EXPORT_ITEMS } from "@/types/export";
import useKeyboardListener from "@/hooks/use-keyboard-listener";
import { useTranslation } from "react-i18next";
import { useIsAdmin } from "@/hooks/use-is-admin";
import { useReviewDescriptions } from "@/hooks/use-review-descriptions";
import MultiExportDialog from "../overlay/MultiExportDialog";
import { MdAutoAwesome } from "react-icons/md";

type ReviewActionGroupProps = {
  selectedReviews: ReviewSegment[];
  setSelectedReviews: (reviews: ReviewSegment[]) => void;
  totalItems: number;
  onSelectAllReviews: () => void;
  onExport: (id: string) => void;
  onDelete: (reviews: ReviewSegment[], skipConfirmation: boolean) => void;
  pullLatestData: () => void;
};
export default function ReviewActionGroup({
  selectedReviews,
  setSelectedReviews,
  totalItems,
  onSelectAllReviews,
  onExport,
  onDelete,
  pullLatestData,
}: ReviewActionGroupProps) {
  const { t } = useTranslation(["components/dialog"]);
  const isAdmin = useIsAdmin();
  const onClearSelected = useCallback(() => {
    setSelectedReviews([]);
  }, [setSelectedReviews]);

  const allReviewed = selectedReviews.every(
    (review) => review.has_been_reviewed,
  );

  const { canGenerateDescription, generateDescription } =
    useReviewDescriptions();

  // only a single item can be sent through the descriptions process at a time
  const showGenerateDescription =
    selectedReviews.length == 1 && canGenerateDescription(selectedReviews[0]);

  const onToggleReviewed = useCallback(async () => {
    const ids = selectedReviews.map((review) => review.id);
    await axios.post(`reviews/viewed`, {
      ids,
      reviewed: !allReviewed,
    });
    setSelectedReviews([]);
    pullLatestData();
  }, [selectedReviews, setSelectedReviews, pullLatestData, allReviewed]);

  const [shiftHeld, setShiftHeld] = useState(false);
  const bypassDialog = shiftHeld && selectedReviews.length === 1;

  useKeyboardListener(["Shift"], (_, modifiers) => {
    setShiftHeld(modifiers.shift);
    return false;
  });

  return (
    <>
      <div className="absolute inset-x-2 inset-y-0 flex items-center justify-between gap-2 bg-background py-2 md:left-auto">
        <div className="mx-1 flex items-center justify-center text-sm text-muted-foreground">
          <div className="p-1">
            {t("selected", {
              ns: "views/events",
              count: selectedReviews.length,
            })}
          </div>
          <div className="p-1">{"|"}</div>
          <div
            className="cursor-pointer p-2 text-primary hover:rounded-lg hover:bg-secondary"
            onClick={onClearSelected}
          >
            {t("button.unselect", { ns: "common" })}
          </div>
          {isMobile && selectedReviews.length < totalItems && (
            <>
              <div className="p-1">{"|"}</div>
              <button
                type="button"
                className="p-2 text-primary hover:rounded-lg hover:bg-secondary"
                onClick={onSelectAllReviews}
              >
                {t("select_all", { ns: "views/events" })}
              </button>
            </>
          )}
        </div>
        <div className="flex items-center gap-1 md:gap-2">
          {selectedReviews.length == 1 && (
            <Button
              className="flex items-center gap-2 p-2"
              aria-label={t("recording.button.export")}
              size="sm"
              onClick={() => {
                onExport(selectedReviews[0].id);
                onClearSelected();
              }}
            >
              <FaCompactDisc className="text-secondary-foreground" />
              {isDesktop && (
                <div className="text-primary">
                  {t("recording.button.export")}
                </div>
              )}
            </Button>
          )}
          {showGenerateDescription && (
            <Button
              className="flex items-center gap-2 p-2"
              aria-label={t("recording.button.generateDescription")}
              size="sm"
              onClick={() => {
                generateDescription(selectedReviews[0]);
                onClearSelected();
              }}
            >
              <MdAutoAwesome className="text-secondary-foreground" />
              {isDesktop && (
                <div className="text-primary">
                  {t("recording.button.generateDescription")}
                </div>
              )}
            </Button>
          )}
          {selectedReviews.length >= 2 &&
            selectedReviews.length <= MAX_BATCH_EXPORT_ITEMS && (
              <MultiExportDialog
                selectedReviews={selectedReviews}
                onStarted={() => {
                  onClearSelected();
                  pullLatestData();
                }}
              >
                <Button
                  className="flex items-center gap-2 p-2"
                  aria-label={t("recording.button.export")}
                  size="sm"
                >
                  <FaCompactDisc className="text-secondary-foreground" />
                  {isDesktop && (
                    <div className="text-primary">
                      {t("recording.button.export")}
                    </div>
                  )}
                </Button>
              </MultiExportDialog>
            )}
          <Button
            className="flex items-center gap-2 p-2"
            aria-label={
              allReviewed
                ? t("recording.button.markAsUnreviewed")
                : t("recording.button.markAsReviewed")
            }
            size="sm"
            onClick={onToggleReviewed}
          >
            {allReviewed ? (
              <FaCircleXmark className="text-secondary-foreground" />
            ) : (
              <FaCircleCheck className="text-secondary-foreground" />
            )}
            {isDesktop && (
              <div className="text-primary">
                {allReviewed
                  ? t("recording.button.markAsUnreviewed")
                  : t("recording.button.markAsReviewed")}
              </div>
            )}
          </Button>
          {isAdmin && (
            <Button
              className="flex items-center gap-2 p-2"
              aria-label={t("button.delete", { ns: "common" })}
              size="sm"
              disabled={selectedReviews.some((review) => !review.end_time)}
              onClick={() => onDelete(selectedReviews, bypassDialog)}
            >
              <HiTrash className="text-secondary-foreground" />
              {isDesktop && (
                <div className="text-primary">
                  {bypassDialog
                    ? t("recording.button.deleteNow")
                    : t("button.delete", { ns: "common" })}
                </div>
              )}
            </Button>
          )}
        </div>
      </div>
    </>
  );
}
