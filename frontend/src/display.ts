const VALIDITY_LABELS: Record<string, string> = {
  effective: "现行有效",
  in_force: "现行有效",
  valid: "现行有效",
  amended: "已修订",
  repealed: "已废止",
  abolished: "已废止",
  expired: "已失效",
  draft: "草案",
  unknown: "未知",
};

export function validityLabel(status?: string | null): string {
  const value = (status ?? "").trim();
  if (!value) return "未知";
  return VALIDITY_LABELS[value.toLowerCase()] ?? value;
}

export const PAGE_TYPE_LABELS: Record<string, string> = {
  source: "法规原文",
  concept: "概念页",
  procedure: "程序页",
  scenario: "情景页",
};

export function pageTypeLabel(pageType?: string | null): string {
  const value = (pageType ?? "").trim().toLowerCase();
  if (!value) return "未知类型";
  return PAGE_TYPE_LABELS[value] ?? value;
}

/** 仅允许 http/https 绝对地址作为可点击外链，避免 javascript: 等危险协议。 */
export function safeExternalUrl(raw?: string | null): string | null {
  const value = (raw ?? "").trim();
  if (!value) return null;
  if (!/^https?:\/\//i.test(value)) return null;
  try {
    const parsed = new URL(value);
    if (parsed.protocol !== "http:" && parsed.protocol !== "https:") return null;
    return parsed.toString();
  } catch {
    return null;
  }
}
