import { describe, expect, it } from "vitest";
import css from "./styles.css?raw";
import ontologyViewSource from "./components/OntologyStructureView.tsx?raw";

function rootTokens(): Record<string, string> {
  const block = css.match(/:root\s*\{([\s\S]*?)\}/)?.[1] ?? "";
  const tokens: Record<string, string> = {};
  for (const match of block.matchAll(/(--[\w-]+)\s*:\s*([^;]+);/g)) {
    tokens[match[1]] = match[2].trim();
  }
  return tokens;
}

function hexToRgb(hex: string): [number, number, number] {
  const value = hex.replace("#", "");
  const full = value.length === 3 ? value.split("").map((c) => c + c).join("") : value;
  return [
    parseInt(full.slice(0, 2), 16),
    parseInt(full.slice(2, 4), 16),
    parseInt(full.slice(4, 6), 16),
  ];
}

function relativeLuminance(hex: string): number {
  const [r, g, b] = hexToRgb(hex).map((channel) => {
    const s = channel / 255;
    return s <= 0.03928 ? s / 12.92 : ((s + 0.055) / 1.055) ** 2.4;
  });
  return 0.2126 * r + 0.7152 * g + 0.0722 * b;
}

function contrastRatio(a: string, b: string): number {
  const l1 = relativeLuminance(a);
  const l2 = relativeLuminance(b);
  return (Math.max(l1, l2) + 0.05) / (Math.min(l1, l2) + 0.05);
}

const normalizedCss = css.replace(/\r\n/g, "\n").replace(/\/\*[\s\S]*?\*\//g, "");

function ruleBody(selector: string): string {
  const bodies: string[] = [];
  for (const match of normalizedCss.matchAll(/([^{}]+)\{([^{}]*)\}/g)) {
    const selectorPart = match[1].slice(match[1].lastIndexOf("}") + 1);
    const selectors = selectorPart
      .split(",")
      .map((part) => part.trim())
      .filter(Boolean);
    const normalizedSelector = selector.replace(/\s+/g, " ");
    if (selectors.includes(normalizedSelector) || selectors.join(", ") === normalizedSelector) {
      bodies.push(match[2]);
    }
  }
  return bodies.join("\n");
}

describe("阶段三任务 3.1：设计 Token、字号阶梯与标题层级", () => {
  const tokens = rootTokens();

  it("定义完整的 :root 设计 Token 与字号阶梯", () => {
    const expected: Record<string, string> = {
      "--bg": "#f4f6fb",
      "--surface": "#ffffff",
      "--surface-soft": "#f8f9fd",
      "--border": "#dfe4ef",
      "--border-strong": "#c8d0e2",
      "--border-input": "#7a869f",
      "--text": "#1c2434",
      "--muted": "#59657e",
      "--accent": "#3557d6",
      "--accent-dark": "#2743ae",
      "--accent-soft": "#e9eefc",
      "--ok": "#157347",
      "--ok-bg": "#e6f5ec",
      "--warn": "#8a5a00",
      "--warn-bg": "#fdf3dc",
      "--danger": "#b42318",
      "--danger-bg": "#fdeceb",
      "--radius": "12px",
      "--radius-sm": "8px",
      "--shadow": "0 10px 30px rgba(28, 36, 52, 0.08)",
      "--text-page": "1.375rem",
      "--text-section": "1rem",
      "--text-body": "0.875rem",
      "--text-meta": "0.8125rem",
    };
    for (const [name, value] of Object.entries(expected)) {
      expect(tokens[name], `token ${name}`).toBe(value);
    }
  });

  it("关键文本色与输入控件边界满足 WCAG AA 对比度", () => {
    const muted = tokens["--muted"];
    const borderInput = tokens["--border-input"];
    expect(contrastRatio(muted, "#ffffff")).toBeGreaterThanOrEqual(4.5);
    expect(contrastRatio(muted, tokens["--surface-soft"])).toBeGreaterThanOrEqual(4.5);
    expect(contrastRatio(muted, tokens["--accent-soft"])).toBeGreaterThanOrEqual(4.5);
    expect(contrastRatio(borderInput, "#ffffff")).toBeGreaterThanOrEqual(3);
    expect(contrastRatio(borderInput, tokens["--surface-soft"])).toBeGreaterThanOrEqual(3);
    expect(contrastRatio(tokens["--text"], "#ffffff")).toBeGreaterThanOrEqual(7);
    expect(contrastRatio(tokens["--accent"], "#ffffff")).toBeGreaterThanOrEqual(4.5);
  });

  it("输入控件使用 --border-input 边界，并保留移动端 16px 防缩放规则", () => {
    expect(ruleBody("input, textarea, select")).toContain("var(--border-input)");
    expect(ruleBody("input, select, textarea")).toContain("max(1rem, 1em)");
  });

  it("收敛 10 档微字号到 --text-meta / --text-body 字号阶梯", () => {
    const microSizes = Array.from(css.matchAll(/(?:^|\n)\s*font-size:\s*(0\.(?:7\d|8\d)rem)\s*;/g)).map(
      (match) => match[1],
    );
    expect(microSizes).toEqual([]);
    expect(ruleBody(".field")).toContain("var(--text-body)");
    expect(ruleBody(".muted")).toContain("var(--text-meta)");
  });

  it("理顺标题层级：品牌 h1、页面主标题与 h5 规则", () => {
    expect(ruleBody("h1")).toContain("1.2rem");
    expect(ruleBody("h1")).toContain("font-weight: 700");
    expect(ruleBody(".kb-header h2")).toContain("var(--text-page)");
    expect(ruleBody(".panel-heading h2")).toContain("var(--text-page)");
    expect(css).toMatch(/h1,\s*\n?h2,\s*\n?h3,\s*\n?h4,\s*\n?h5/);
    expect(ruleBody("h5")).toContain("var(--text-section)");
  });

  it("SVG 图内节点 ID 与边标签字号同步放大到 11px / 12px", () => {
    expect(ontologyViewSource).toMatch(/const NODE_ID_FONT_SIZE = 11;/);
    expect(ontologyViewSource).toMatch(/const NODE_ID_LINE_HEIGHT = 14;/);
    expect(ontologyViewSource).toMatch(/const EDGE_LABEL_FONT_SIZE = 12;/);
    expect(ontologyViewSource).toMatch(/const EDGE_LABEL_LINE_HEIGHT = 16;/);
    expect(ruleBody(".ontology-graph-node .ontology-graph-node-id")).toContain("11px");
    expect(ruleBody(".ontology-graph-edge text")).toContain("12px");
  });
});
