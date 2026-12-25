import { useCallback, useEffect, useState } from "react";

export const TAB_IDS = [
  "overview",
  "documents",
  "ontology",
  "candidates",
  "wiki",
  "publish",
  "query",
] as const;

export type TabId = (typeof TAB_IDS)[number];

export function isTabId(value: string | null | undefined): value is TabId {
  return Boolean(value) && (TAB_IDS as readonly string[]).includes(value as string);
}

export function buildKbPath(kbId: string, tab: TabId): string {
  return `/kb/${encodeURIComponent(kbId)}/${tab}`;
}

export function parseRoutePath(pathname: string): { kbId: string | null; tab: TabId } {
  const match = /^\/kb\/([^/]+)(?:\/([^/?#]+))?/.exec(pathname);
  if (!match) return { kbId: null, tab: "overview" };
  let kbId = match[1];
  try {
    kbId = decodeURIComponent(kbId);
  } catch {
    // 保留原始字符串，避免畸形百分号编码导致异常
  }
  return { kbId, tab: isTabId(match[2]) ? match[2] : "overview" };
}

/**
 * 零依赖 History 路由：监听 popstate（前进/后退），navigate 通过 pushState / replaceState 切换路由。
 * 注意 pushState 本身不会触发 popstate，因此 navigate 后同步更新 React 状态。
 */
export function useHashOrHistoryRoute() {
  const [route, setRoute] = useState(() => parseRoutePath(window.location.pathname));

  useEffect(() => {
    const handlePopState = () => {
      setRoute(parseRoutePath(window.location.pathname));
    };
    window.addEventListener("popstate", handlePopState);
    return () => window.removeEventListener("popstate", handlePopState);
  }, []);

  const navigate = useCallback((kbId: string, tab: TabId, options?: { replace?: boolean }) => {
    const nextPath = buildKbPath(kbId, tab);
    if (window.location.pathname !== nextPath) {
      if (options?.replace) {
        window.history.replaceState(null, "", nextPath);
      } else {
        window.history.pushState(null, "", nextPath);
      }
    }
    setRoute(parseRoutePath(window.location.pathname));
  }, []);

  return { kbId: route.kbId, tab: route.tab, navigate };
}
