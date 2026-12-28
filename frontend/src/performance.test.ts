import { describe, expect, it } from "vitest";
import appSourceRaw from "./App.tsx?raw";
import structureSourceRaw from "./components/OntologyStructureView.tsx?raw";
import cssRaw from "./styles.css?raw";
import viteConfigRaw from "../vite.config.ts?raw";

const appSource = appSourceRaw.replace(/\r\n/g, "\n");
const structureSource = structureSourceRaw.replace(/\r\n/g, "\n");
const css = cssRaw.replace(/\r\n/g, "\n");
const viteConfig = viteConfigRaw.replace(/\r\n/g, "\n");

describe("阶段三任务 3.4：性能与工程收尾", () => {
  it("6 个业务面板按 Tab 使用 React.lazy 命名导出映射，Suspense 仅包裹 Tab 渲染区", () => {
    const panels = [
      "OntologyPanel",
      "DocumentsPanel",
      "CandidatesPanel",
      "WikiPanel",
      "PublishPanel",
      "QueryPanel",
    ];
    for (const panel of panels) {
      expect(appSource).toMatch(
        new RegExp(`const ${panel} = lazy\\(\\s*\\(\\) =>\\s*import\\("\\./components/${panel}"\\)\\.then\\(\\(m\\) => \\(\\{ default: m\\.${panel} \\}\\)\\),?\\s*\\)`),
      );
    }
    expect(appSource).toContain('<Suspense fallback={<div className="loading">加载面板…</div>}>');
    expect(appSource.indexOf('<nav className="tab-bar"')).toBeLessThan(appSource.indexOf("<Suspense"));
    expect(appSource.indexOf('<main className="main-area"')).toBeLessThan(appSource.indexOf("<Suspense"));
  });

  it("OntologyStructureView 使用 memo 与 useMemo 缓存 dagre 布局", () => {
    expect(structureSource).toMatch(/export const OntologyStructureView = memo\(function OntologyStructureView\(/);
    expect(structureSource).toContain(
      "const graph = useMemo(() => (schema ? relationGraph(schema) : null), [schema]);",
    );
    expect(structureSource).not.toMatch(/\(\(\) => \{\s*const graph = relationGraph\(schema\)/);
    expect(structureSource).toContain("relations.length > 0 && graph");
  });

  it("样式表合并重复覆盖块与重复媒体查询，并将硬编码色值收敛到 token", () => {
    for (const selector of [
      ".app-header",
      ".brand-mark",
      ".workspace",
      ".sidebar",
      ".kb-header",
      ".tab-bar",
      ".tab",
      ".stat-grid",
      ".stat-card",
      ".nav-item",
    ]) {
      const escaped = selector.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
      const matches = css.match(new RegExp(`^${escaped}\\s*\\{`, "gm")) ?? [];
      expect(matches.length, `${selector} 重复顶层规则`).toBe(1);
    }
    expect(css.match(/@media \(max-width: 980px\)/g)?.length).toBe(1);
    expect(css.match(/@media \(max-width: 640px\)/g)?.length).toBe(1);
    const noRoot = css.replace(/:root\s*\{[\s\S]*?\}/, "");
    const hexColors = noRoot.match(/#[0-9a-fA-F]{3,8}\b/g) ?? [];
    expect(hexColors.length, `非 token 区域硬编码色值: ${hexColors.join(", ")}`).toBe(0);
  });

  it("生产构建默认不生成完整公开 source map", () => {
    expect(viteConfig).toContain("VITE_SOURCEMAP");
    expect(viteConfig).not.toMatch(/sourcemap:\s*true\s*,/);
  });
});
