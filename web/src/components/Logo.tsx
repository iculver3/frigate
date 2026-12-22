import cameraMark from "../../images/branding/favicon.svg";
import { useTranslation } from "react-i18next";

type LogoProps = {
  className?: string;
};
export default function Logo({ className }: LogoProps) {
  const { t } = useTranslation("common");
  return <img src={cameraMark} alt={t("productName")} className={className} />;
}
