# 浏览器端到端测试

`tests/test_browser_e2e.py` 使用 Playwright Chromium 驱动真实浏览器，经 Vite dev server 代理访问实际 uvicorn API，并由独立 Worker 进程处理异步任务。整个文件标记 `pytest.mark.e2e`，可单独运行，也包含在 `scripts/check.sh` / `scripts/check.ps1` 的完整门禁中。

## 前置条件

```bash
pip install -r requirements-dev.txt
npm --prefix frontend ci
# 首次或升级 Playwright 后安装浏览器
python -m playwright install chromium
```

测试需要本地 Python 虚拟环境（含 `pgserver`、`moto`、`playwright`）以及 `frontend/node_modules` 中的 Vite 可执行文件。

## 运行

```bash
# 仅运行浏览器 E2E
pytest tests/test_browser_e2e.py -m e2e -q

# 指定文件直接运行；需要详细输出时加 -s
pytest tests/test_browser_e2e.py -q

# 完整门禁（pytest 全量、typecheck、Vitest、生产构建）
bash scripts/check.sh          # Git Bash / Linux / macOS
powershell -File scripts/check.ps1   # Windows PowerShell
```

Windows PowerShell 与 Git Bash 均可执行上述 pytest 命令。

## 隔离与生命周期

每个测试通过 `e2e_stack` fixture 启动一套独立环境，不触碰项目既有资料或对象：

- 临时 PostgreSQL：由 `pgserver` 在项目 `.runtime/e2e_<随机>` 创建独立实例，测试结束删除。
- 对象存储：API 与 Worker 的工作目录设为 pytest 临时目录下的 `service_cwd`，对象写入其中的 `.runtime/objects`；测试中移除 `WIKI_BUCKET` 与全部模型环境变量，问答使用离线摘录生成器，不调用外部模型。
- 服务进程：API、Worker、Vite dev server 均绑定随机空闲端口，Vite 通过 `VITE_API_PROXY_TARGET` 指向本次 API 端口；等待健康检查通过后再启动浏览器。
- 清理：无论成功或失败，`finally` 依次关闭 Vite、Worker、API 与临时数据库；服务启动失败或流程断言失败时，错误信息附带各服务日志尾部，便于定位。

## 覆盖流程

1. `test_browser_to_api_full_workbench_flow`：空库创建 → 上传一般 Markdown → 定义、校验、保存并审核本体 → 触发候选抽取并逐项确认带原文引用的实体/关系候选 → 创建带来源引用的 Wiki 页面 → 发布第一版（Worker 异步构建）→ 浏览器问答并点击引用查看原文定位 → 修改 Wiki 发布第二版 → 新建第二个知识库验证资料、候选、页面与发布隔离 → 切回第一个知识库回滚到第一版，并确认问答版本绑定。
2. `test_browser_to_api_parse_failure_retry_and_cancel`：上传无有效文本的资料触发解析失败 → 停止 Worker 后重试解析，验证任务进入排队及尝试次数递增 → 领取租约后取消任务，验证状态变为 `cancelled` 且资料未入库。

## 排障

- 缺少 Vite 可执行文件：先执行 `npm --prefix frontend ci`。
- Chromium 启动失败：执行 `python -m playwright install chromium`。
- 服务启动超时或流程中断：查看断言信息中附加的 `api.log`、`worker.log`、`vite.log` 尾部；端口冲突时重试即可，端口为随机分配。

## 相关文档

- [README](../README.md) — 依赖安装与完整检查命令
- [API 契约](API_CONTRACT.md) — 测试涉及的接口与任务状态
