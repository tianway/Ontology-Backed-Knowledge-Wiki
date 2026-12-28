import type { AxeMatchers } from "vitest-axe/matchers";

// vitest-axe 0.1.0 声明的是旧版 Vi 命名空间；Vitest 3 使用模块扩展。
declare module "vitest" {
  interface Assertion extends AxeMatchers {}
  interface AsymmetricMatchersContaining extends AxeMatchers {}
}
