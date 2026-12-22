# 浏览器端到端测试

`tests/test_browser_e2e.py` 使用 Playwright Chromium 驱动真实浏览器，经 Vite dev server 代理访问实际 uvicorn API，并由独立 publication worker 处理异步发布任务。测试标记为 `e2e`，可单独运行。

## 前置条件

1. 安装 Python 与前端依赖：

   ```powershell
   pip install -r requirements-dev.txt
   npm --prefix frontend ci
   ```

2. 安装 Playwright Chromium（仅首次或升级后需要）：

   ```powershell
   python -m playwright install chromium
   ```

## 运行

单独运行浏览器端到端测试：

```powershell
pytest tests/test_browser_e2e.py -m e2e -q
```

或指定文件直接运行：

```powershell
pytest tests/test_browser_e2e.py -q
```

需要保留详细输出时加 `-s`。Windows PowerShell 与 Git Bash 均可执行上述命令。

## 隔离与生命周期

- 每个测试进程临时启动 `pgserver` 数据库，测试结束后清理。
- API 与 worker 的工作目录设为 pytest 临时目录，文件系统对象写入该目录下的 `.runtime/objects`，不触碰项目已有对象或数据。
- API、worker、Vite dev server 均绑定随机空闲端口，等待健康检查通过后再启动浏览器。
- 测试结束（无论成功或失败）会依次关闭浏览器、Vite、worker、API 和临时数据库；服务启动失败时错误信息附带各服务日志尾部。
- 测试强制关闭模型与对象桶配置，问答使用离线摘录生成器，不调用外部模型。

## 覆盖流程

空知识库创建 → 上传一般 Markdown → 定义、校验、保存并审核本体 → 触发候选抽取并逐项确认带原文引用的实体/关系候选 → 创建带来源引用的 Wiki 页面 → 发布第一版（worker 异步构建）→ 浏览器问答并点击引用查看原文定位 → 修改 Wiki 发布第二版 → 新建第二个知识库验证资料/候选/页面/发布隔离 → 切回第一个知识库回滚到第一版并在问答中确认版本绑定。
