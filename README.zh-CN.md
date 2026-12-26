# omp-antigravity-acp

[English](./README.md)

独立的 [Oh My Pi (OMP)](https://github.com/can1357/oh-my-pi) Provider 扩展：通过本地 `agy acp`（stdio JSON-RPC 2.0）+ 回环 Streamable HTTP MCP 桥接，将 Antigravity 模型无缝接入 OMP。

## 为什么做这个扩展

- **零依赖 OMP 内置 `antigravity-cli`** —— 即使 OMP 移除或改动内置 Antigravity 集成，本扩展仍可独立运行。
- **直接复用本地原生登录态** —— 不强制 `--gemini-dir` 隔离，无需 `/login`，直接复用本地 `agy` 登录状态（完美兼容 Cockpit Tools 等外部切号工具）。
- **兼容本地隐私包装脚本** —— 支持 `PI_AGY_PATH` 环境变量（例如屏蔽 `--remote-control` 并追加 `--disable-telemetry` 的自定义 `agy` 启动器）。
- **动态模型发现** —— 启动时调用 `agy models` 自动发现可用模型，并将 `-low` / `-medium` / `-high` / `-xhigh` 档位合并为 OMP 原生推理强度（effort）模型。
- **切号时先收尾** —— 等活动步骤和工具结果收尾，确认旧 ACP 进程已退出，再直接启动 `agy acp`。新进程必须完成 `initialize` 握手；启动失败则关闭并等待退出，下一次 OMP 请求可按需拉起。随后只提醒主代理检查工作。
- **提示与工具隔离** —— 主对话使用最小化自定义 agent（`tools: []`、`inheritCustomizations: false`、`excludeDefaultComponents: true`），通过 MCP 提供 OMP 工具。OMP 指令使用 `systemPrompt.append` 追加，不替换 agy 的底层指令。可选搜索、生图各用独立的单工具 agent。
- **按协商结果续接** —— 每个进程只握手一次，模型和推理档位以会话选项为准。恢复时优先使用已声明的 `resume`，其次 `load`；缺少恢复能力或旧会话不存在时才为此重放。普通 429、额度耗尽和鉴权失败不触发共享进程换代或自动重放。缺少必需的 OMP 提示或工具能力时，插件会报错，不改用默认 agent。
- **上下文归 OMP 管理** —— 不识别交接模板的语言或关键词。OMP 负责压缩、记忆提取与落盘；运行时的压缩事件只作通知。无法完整传递当前输入或一次性请求时，插件明确报错，不提交残缺的摘要。中断请求的已返回用量与当前上下文占用分开计算。
- **默认仅接入模型** —— 保留对话、图片输入、OMP 工具调用和子代理会话复用，不启用 Antigravity 配额查询、联网搜索或生图。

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
   - `sloppy` 可以用简短的唯一子串定位修改，避免多处变更或超长行要求逐字复述全部旧内容。编辑模式不是 429 的诊断依据。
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

正常启动 OMP 即为极简模式；如需下面三项能力，用 `PI_AGY_MODE=full omp` 启动。修改环境变量后请重新启动 OMP。开关只影响本供应商，不修改 OMP 其他供应商或模型角色。旧版升级后，模型目录可能暂时显示缓存的 `agy-image`，刷新目录（`omp models refresh`）后消失。

- **配额查询（`/usage` 与状态栏）**：自动通过 `agy usage --json` 获取 Gemini 与 Claude/GPT 组的 5 小时及周剩余额度（零 token 消耗）。
- **联网搜索（Google Vertex Grounding）**：可在 `modelRoles.web` 中按需选用（例如 `antigravity-acp/gemini-4-hydrogen`，或在 `antigravity-acp` 会话中通过 `web/hosted` 自动路由）。运行在仅含 `search_web` 的独立隔离 agent 中，并自动将 `vertexaisearch.cloud.google.com/grounding-api-redirect/...` 跳转链接解包为真实目标 URL。
- **图像生成（`antigravity-acp/agy-image`）**：注册为独立的 `kind: "image"` 模型（不会出现在对话模型选择列表中）。可在 `modelRoles.image` 中配置 `antigravity-acp/agy-image` 或在调用时显式指定 `model: "antigravity-acp/agy-image"`。运行在仅含 `generate_image` 的独立隔离 agent 中（支持通过 `ImagePaths` 传入参考图/图生图），读取后自动清理临时产物文件。

## 架构说明

- `index.ts` —— 在主线程通过 OMP 公开的 `pi.registerProvider` API 注册 `antigravity-acp` 供应商（`streamSimple`、`usage`、`rules`、`optionalRules`、`webSearch`、`generateImage` 与动态模型发现），并管理会话级 host 与能力池生命周期。
- `src/models.ts` —— 解析 `agy models` 输出、按推理强度分组并声明 `PROVIDER_RULES` 与 `OPTIONAL_PROVIDER_RULES`。
- `src/acp-client.ts` —— 复用 OMP 的 ACP 通信库，与 `agy acp` 协商能力。启动时关闭默认自定义内容，不自动批准原生工具请求。
- `src/mcp-bridge.ts` —— 回环 Streamable HTTP MCP 服务（带随机 token 鉴权与 SSE 进度保活），跨 OMP 回合挂起/恢复工具调用。
- `src/reconcile.ts` —— 逆向锚点会话历史对账、兼容 OMP shake/裁剪/图片省略的 `session/resume` 与 `session/fork` 续传匹配，以及限定在 `USER_INPUT` 内的 `<conversation-checkpoint>` 重放构建（绝不将不可信历史写入 `systemPrompt`）。
- `src/db-shake.ts` —— Copy-on-Write SQLite 轨迹瘦身、跨重启 fail-closed 同步账本持久化与一次性分叉临时 `.db` 回收。
- `src/host.ts` —— 热 ACP 会话生命周期（默认注入 `AGY_CLI_MODEL_API_MAX_RETRIES=0`，由 OMP 统一掌控重试与状态展示）、工具调用挂起/续传、单步 `turnUsage` 差分计费与思维链/文本流式转发。
- `src/usage.ts` —— 基于 `agy usage --json` 的 OMP `UsageProvider` 实现。
- `src/isolated-agent.ts` —— 面向单工具原生能力 agent 的热复用、按请求隔离会话的 `agy acp` 执行池。
- `src/web-search.ts` —— 基于隔离 `search_web` agent 的 OMP `webSearch` 钩子，支持结构化结果解析与 Vertex Grounding 跳转链接解包。
- `src/image-gen.ts` —— 基于隔离 `generate_image` agent 的 OMP `generateImage` 钩子与 `antigravity-acp/agy-image` 模型定义，支持 brain 目录产物发现与自动清理。
- `src/account-switch.ts` —— 事件驱动的外部切号监听器。

推理并发上限由 OMP 的 `providers.maxInFlightRequests.antigravity-acp` 设置。原 `PI_AGY_MAX_CONCURRENCY` 不再生效；此前设置过的用户请在 OMP 中迁移原值。

## 测试

```bash
bun install --frozen-lockfile
bun test
# Linux：真实 OMP 连接本地模拟 ACP；原版 agy 只在隔离容器内握手，不读登录凭据。
OMP_TEST_BINARY="$(command -v omp)" AGY_TEST_BINARY=/usr/bin/agy bun test
```

升级时可设置 `OMP_TEST_STABLE_ROOT`、`OMP_TEST_MAIN_ROOT` 指向两份 OMP 源码，`OMP_TEST_TYPESCRIPT` 指向独立安装的 `typescript/lib/typescript.js`（同一 `node_modules` 内安装 `@types/bun` 和 `@types/node`），再运行 `bun test test/omp-upgrade.test.ts`。这一步只读取上游类型，不执行上游检出代码。

## 许可证

MIT
