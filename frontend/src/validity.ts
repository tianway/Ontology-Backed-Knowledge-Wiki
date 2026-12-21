const INACTIVE_STATUS_EXACT = new Set([
  "not_in_force",
  "not in force",
  "not_yet_effective",
  "not effective",
  "repealed",
  "abolished",
  "expired",
  "invalid",
  "void",
  "superseded",
  "withdrawn",
  "rejected",
  "revoked",
  "annulled",
  "废止",
  "已废止",
  "失效",
  "已失效",
  "已撤销",
  "已作废",
  "撤销",
  "作废",
  "未生效",
  "尚未生效",
]);

const INACTIVE_STATUS_SUBSTRINGS = [
  "not_in_force",
  "not_yet_effective",
  "repeal",
  "abolish",
  "expir",
  "invalid",
  "supersed",
  "withdraw",
  "revok",
  "annul",
  "废止",
  "失效",
  "撤销",
  "作废",
  "未生效",
];

const CAUTION_STATUS_EXACT = new Set([
  "amended",
  "revised",
  "已修订",
  "已修改",
  "修订",
  "修正",
  "draft",
  "proposed",
  "draft_version",
  "草案",
  "草稿",
  "征求意见",
  "征求意见稿",
  "unknown",
  "unclear",
  "未知",
  "待确认",
  "待核实",
]);

const CAUTION_STATUS_SUBSTRINGS = [
  "amend",
  "revis",
  "draft",
  "propos",
  "unknown",
  "unclear",
  "修订",
  "修正",
  "修改",
  "草案",
  "草稿",
  "征求意见",
  "未知",
  "待确认",
  "待核实",
];

const ACTIVE_STATUS_EXACT = new Set([
  "effective",
  "in_force",
  "in force",
  "valid",
  "current",
  "active",
  "现行有效",
  "有效",
  "施行",
  "已生效",
  "生效",
  "现行",
]);

export function isInactiveValidityStatus(status?: string | null): boolean {
  const value = (status ?? "").trim().toLowerCase();
  if (!value) return false;
  return (
    INACTIVE_STATUS_EXACT.has(value) ||
    INACTIVE_STATUS_SUBSTRINGS.some((token) => value.includes(token))
  );
}

export function isUnknownValidityStatus(status?: string | null): boolean {
  const value = (status ?? "").trim().toLowerCase();
  if (!value) return true;
  return (
    value === "unknown" ||
    value === "unclear" ||
    value === "未知" ||
    value === "待确认" ||
    value === "待核实"
  );
}

export function determinationBadgeClass(determination?: string | null): string {
  const value = (determination ?? "").trim().toLowerCase();
  if (value === "in_force") return "chip chip-ok";
  if (value === "not_in_force") return "chip chip-danger";
  return "chip chip-warn";
}

export function recordedValidityStatusBadgeClass(status?: string | null): string {
  const value = (status ?? "").trim().toLowerCase();
  if (!value) return "chip chip-warn";
  if (isInactiveValidityStatus(value)) {
    return "chip chip-danger";
  }
  if (
    CAUTION_STATUS_EXACT.has(value) ||
    CAUTION_STATUS_SUBSTRINGS.some((token) => value.includes(token))
  ) {
    return "chip chip-warn";
  }
  if (ACTIVE_STATUS_EXACT.has(value)) {
    return "chip chip-neutral";
  }
  return "chip chip-warn";
}
