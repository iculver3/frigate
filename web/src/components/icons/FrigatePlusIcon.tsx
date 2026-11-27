import { forwardRef, type ComponentPropsWithoutRef } from "react";
import { LuSquarePlus } from "react-icons/lu";

type FrigatePlusIconProps = ComponentPropsWithoutRef<"button">;

const FrigatePlusIcon = forwardRef<HTMLButtonElement, FrigatePlusIconProps>(
  (props, ref) => {
    return (
      <button ref={ref} type="button" {...props}>
        <LuSquarePlus aria-hidden="true" className="size-full" />
      </button>
    );
  },
);

export default FrigatePlusIcon;
