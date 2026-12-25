import { act, renderHook } from "@testing-library/react";
import { beforeEach, describe, expect, it } from "vitest";
import { buildKbPath, useHashOrHistoryRoute } from "./useHashOrHistoryRoute";

describe("useHashOrHistoryRoute", () => {
  beforeEach(() => {
    window.history.replaceState(null, "", "/");
  });

  it("解析 /kb/{kbId}/{section} 并用 navigate 触发 pushState 更新状态", async () => {
    window.history.replaceState(null, "", "/kb/kb-1/ontology");
    const { result } = renderHook(() => useHashOrHistoryRoute());

    expect(result.current.kbId).toBe("kb-1");
    expect(result.current.tab).toBe("ontology");

    act(() => {
      result.current.navigate("kb-1", "wiki");
    });
    expect(window.location.pathname).toBe("/kb/kb-1/wiki");
    expect(result.current.tab).toBe("wiki");

    // 默认 pushState 产生历史记录，popstate 回退到上一个路由
    await act(async () => {
      window.history.back();
      await new Promise((resolve) => setTimeout(resolve, 20));
    });
    expect(result.current.tab).toBe("ontology");
  });

  it("支持含中文/空格的 kbId 编码解码、未知 section 回退 overview 与 replace 导航", () => {
    window.history.replaceState(null, "", buildKbPath("研发 库", "publish"));
    const { result } = renderHook(() => useHashOrHistoryRoute());
    expect(window.location.pathname).toBe(`/kb/${encodeURIComponent("研发 库")}/publish`);
    expect(result.current.kbId).toBe("研发 库");
    expect(result.current.tab).toBe("publish");

    window.history.replaceState(null, "", "/kb/kb-1/unknown-section");
    act(() => {
      window.dispatchEvent(new PopStateEvent("popstate"));
    });
    expect(result.current.tab).toBe("overview");

    act(() => {
      result.current.navigate("kb-2", "query", { replace: true });
    });
    expect(window.location.pathname).toBe("/kb/kb-2/query");
    expect(result.current.kbId).toBe("kb-2");
    expect(result.current.tab).toBe("query");
  });
});
