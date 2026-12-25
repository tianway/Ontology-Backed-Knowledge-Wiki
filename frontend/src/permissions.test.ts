import { describe, expect, it } from "vitest";
import { canEditContent, canReviewRelease, canStaffValidate, isOwner } from "./permissions";

describe("permissions 权限矩阵", () => {
  it("对齐后端 EDIT / REVIEW / STAFF 权限", () => {
    expect(canEditContent("owner")).toBe(true);
    expect(canEditContent("editor")).toBe(true);
    expect(canEditContent("reviewer")).toBe(false);
    expect(canEditContent("reader")).toBe(false);
    expect(canEditContent(undefined)).toBe(false);

    expect(canReviewRelease("owner")).toBe(true);
    expect(canReviewRelease("reviewer")).toBe(true);
    expect(canReviewRelease("editor")).toBe(false);
    expect(canReviewRelease("reader")).toBe(false);

    expect(canStaffValidate("owner")).toBe(true);
    expect(canStaffValidate("editor")).toBe(true);
    expect(canStaffValidate("reviewer")).toBe(true);
    expect(canStaffValidate("reader")).toBe(false);

    expect(isOwner("owner")).toBe(true);
    expect(isOwner("editor")).toBe(false);
  });
});
