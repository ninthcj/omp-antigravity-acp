# omp-antigravity-acp

[English](./README.md)

独立的 [Oh My Pi (OMP)](https://github.com/can1357/oh-my-pi) Provider 扩展：通过本地 `agy acp`（stdio JSON-RPC 2.0）+ 回环 Streamable HTTP MCP 桥接，将 Antigravity 模型无缝接入 OMP。

## 为什么做这个扩展

- **零依赖 OMP 内置 `antigravity-cli`** —— 即使 OMP 移除或改动内置 Antigravity 集成，本扩展仍可独立运行。
- **直接复用本地原生登录态** —— 不强制 `--gemini-dir` 隔离，无需 `/login`，直接复用本地 `agy` 登录状态（完美兼容 Cockpit Tools 等外部切号工具）。
- **兼容本地隐私包装脚本** —— 支持 `PI_AGY_PATH` 环境变量（例如屏蔽 `--remote-control` 并追加 `--disable-telemetry` 的自定义 `agy` 启动器）。
- **动态模型发现** —— 启动时调用 `agy models` 自动发现可用模型，并将 `-low` / `-medium` / `-high` / `-xhigh` 档位合并为 OMP 原生推理强度（effort）模型。
- **事件驱动切号恢复** —— 监听 Antigravity OAuth 令牌文件与 `app_storage.json`，外部切号时自动重置热 ACP 进程与会话（忽略同账号常规 token 刷新）。
- **纯净系统提示词与严格隔离边界** —— 主对话注册最小化自定义 agent（`excludeDefaultComponents: true`, `tools: []`），由 OMP 完整掌控系统提示词与工具集；可选的原生 `agy` 能力（`search_web`、`generate_image`）均运行在独立的单工具隔离 agent 中，绝不向主对话放开 `agy` 内置终端/文件/浏览器/子代理工具。
- **原生 OMP Provider 能力接入** —— 原生接入配额查询（`agy usage --json` → `/usage`）、Provider KDL 规则（`preserves-max-output-tokens: false`、`web-search`、`web-search-model`、`image-model`）、可选 Google Vertex Grounding 联网搜索（`webSearch`）与可选原生生图（`antigravity-acp/agy-image`，`generateImage`），**不抢占**已配置的 `modelRoles.web` 或 `modelRoles.image` 默认引擎。

## 前置要求

- [Oh My Pi (OMP)](https://omp.sh)
- 已完成本地登录的 `agy` CLI（可正常执行 `agy --version`、`agy models`）

## 安装

克隆仓库并软链到 OMP 扩展目录：

```bash
git clone https://github.com/ninthcj/omp-antigravity-acp.git ~/Project/omp-antigravity-acp
ln -sfn ~/Project/omp-antigravity-acp ~/.omp/agent/extensions/antigravity-acp
```

可选 —— 指定自定义 `agy` 可执行文件或包装脚本路径：

```bash
export PI_AGY_PATH=/path/to/your/agy
```

验证模型发现：

```bash
omp models antigravity-acp --json
```

直接使用已发现的模型启动 OMP：

```bash
omp --model antigravity-acp/gemini-4-neon
```

### 重要：推荐的 OMP 编辑配置（按供应商配置 `sloppy` + 关闭 `streamingAbort`）

基于 `antigravity-acp` 真机实测与全量会话日志审计，强烈建议配置以下两项：

1. **按供应商前缀 `"antigravity-acp/"` 配置 `sloppy`，而不是按单个模型名枚举**：
   - OMP 默认的 `hashline` 编辑协议会触发 Google Antigravity 后端风控（返回误报 `429 RESOURCE_EXHAUSTED` 或请求卡死超时）——这是 **Antigravity 供应商侧限制**，而非某个模型本身的问题。
   - `apply_patch` 虽可通过风控，但每次修改都必须逐字复述全部旧行与上下文，在多 hunk、超长行、大块重构场景下失败率很高（实测 `gemini-4-neon` 约 24.4%，`gemini-4-hydrogen` 约 47.7%）。
   - OMP 原生的 `sloppy` 模式既能正常通过 Google 风控，又彻底消除了旧代码默写负担（`*** Replace Block: <首行>` 可直接整块重写函数而无需复述旧函数体；`*** Find` / `*** Replace` / `*** Insert After` 只需匹配简短唯一子串）。
   - OMP 的 `edit.modelVariants` 会将配置键作为不区分大小写的子串匹配 `<provider>/<modelId>`，因此**仅需一条 `"antigravity-acp/": sloppy`** 即可覆盖该供应商下的全部模型（Gemini、Claude 及未来新增模型），同时完全不影响其他供应商继续使用 OMP 原生 `hashline`。
2. **设置 `edit.streamingAbort: false`**：
   - `agy` 是在模型把整个工具参数完全生成完毕后，通过 MCP `tools/call` 一次性整包发给插件的，不存在逐 token 流式参数。
   - 开启 `streamingAbort: true` 时，OMP 的异步预览校验往往在 `edit` 工具已经执行完并返回 `isError: true` 之后才迟到完成，反手触发竞态误杀**下一轮**活会话（产生 `content=[]` 的 `aborted` 空回合），强杀热 `agy` 子进程、丢失服务端缓存并迫使下一轮全量 `fresh` 冷重放。

推荐的 `~/.omp/agent/config.yml` 配置：

```yaml
edit:
  streamingAbort: false
  modelVariants:
    "antigravity-acp/": sloppy
```

### 可选原生能力（`usage`、`webSearch`、`generateImage`）

所有扩展能力均通过 OMP 原生 `registerProvider()` 钩子按需注册，**不会覆盖**你已显式配置的 `modelRoles.web` 或 `modelRoles.image`：

- **配额查询（`/usage` 与状态栏）**：自动通过 `agy usage --json` 获取 Gemini 与 Claude/GPT 组的 5 小时及周剩余额度（零 token 消耗）。
- **联网搜索（Google Vertex Grounding）**：可在 `modelRoles.web` 中按需选用（例如 `antigravity-acp/gemini-4-hydrogen`，或在 `antigravity-acp` 会话中通过 `web/hosted` 自动路由）。运行在仅含 `search_web` 的独立隔离 agent 中，并自动将 `vertexaisearch.cloud.google.com/grounding-api-redirect/...` 跳转链接解包为真实目标 URL。
- **图像生成（`antigravity-acp/agy-image`）**：注册为独立的 `kind: "image"` 模型（不会出现在对话模型选择列表中）。可在 `modelRoles.image` 中配置 `antigravity-acp/agy-image` 或在调用时显式指定 `model: "antigravity-acp/agy-image"`。运行在仅含 `generate_image` 的独立隔离 agent 中（支持通过 `ImagePaths` 传入参考图/图生图），读取后自动清理临时产物文件。

## 架构说明

- `index.ts` —— 通过 OMP 公开的 `pi.registerProvider` API 注册 `antigravity-acp` 供应商（`streamSimple`、`usage`、`rules`、`webSearch`、`generateImage` 与动态模型发现），并管理会话级 host 与能力池生命周期。
- `src/models.ts` —— 解析 `agy models` 输出、按推理强度分组并声明 `PROVIDER_RULES`。
- `src/acp-client.ts` —— 零依赖的 `agy acp` stdio NDJSON JSON-RPC 2.0 客户端。
- `src/mcp-bridge.ts` —— 回环 Streamable HTTP MCP 服务（带随机 token 鉴权与 SSE 进度保活），跨 OMP 回合挂起/恢复工具调用。
- `src/reconcile.ts` —— 会话历史对账、兼容裁剪/重复读取替换的 `session/resume` 结构指纹续传，以及限定在 `USER_INPUT` 内的 `<conversation-checkpoint>` 冷重放构建（绝不将不可信历史写入 `systemPrompt`）。
- `src/host.ts` —— 热 ACP 会话生命周期（默认注入 `AGY_CLI_MODEL_API_MAX_RETRIES=0`，由 OMP 统一掌控重试与状态展示）、工具调用挂起/续传、思维链/文本/用量流式转发。
- `src/usage.ts` —— 基于 `agy usage --json` 的 OMP `UsageProvider` 实现。
- `src/isolated-agent.ts` —— 面向单工具原生能力 agent 的热复用、按请求隔离会话的 `agy acp` 执行池。
- `src/web-search.ts` —— 基于隔离 `search_web` agent 的 OMP `webSearch` 钩子，支持结构化结果解析与 Vertex Grounding 跳转链接解包。
- `src/image-gen.ts` —— 基于隔离 `generate_image` agent 的 OMP `generateImage` 钩子与 `antigravity-acp/agy-image` 模型定义，支持 brain 目录产物发现与自动清理。
- `src/account-switch.ts` —— 事件驱动的外部切号监听器。

## 测试

```bash
bun test
```

## 许可证

MIT
