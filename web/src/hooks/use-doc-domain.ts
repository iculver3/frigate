import { baseUrl } from "@/api/baseUrl";

export function getDocUrl(path: string): string {
  return `${baseUrl}docs/${path.replace(/^\/+/, "")}`;
}

const docs = { getLocaleDocUrl: getDocUrl };

export function useDocDomain() {
  return docs;
}
