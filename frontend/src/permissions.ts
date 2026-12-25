export type KbRole = "owner" | "editor" | "reviewer" | "reader";

export const ROLE_LABELS: Record<string, string> = {
  owner: "所有者",
  editor: "编辑者",
  reviewer: "审核者",
  reader: "读者",
};

export function roleLabel(role?: string): string {
  if (!role) return "";
  return ROLE_LABELS[role] ?? role;
}

export function isOwner(role?: string): boolean {
  return role === "owner";
}

/** 后端 EDIT：('owner', 'editor') */
export function canEditContent(role?: string): boolean {
  return role === "owner" || role === "editor";
}

/** 后端 REVIEW：('owner', 'reviewer') */
export function canReviewRelease(role?: string): boolean {
  return role === "owner" || role === "reviewer";
}

/** 后端 STAFF：owner / editor / reviewer */
export function canStaffValidate(role?: string): boolean {
  return canEditContent(role) || role === "reviewer";
}
