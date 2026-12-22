import { useContext } from "react";
import { AuthContext } from "@/context/auth-context";

export function useIsAdmin() {
  const { auth } = useContext(AuthContext);
  return (
    !auth.isLoading &&
    (auth.user?.role === "admin" || (!auth.isAuthenticated && !auth.user))
  );
}
