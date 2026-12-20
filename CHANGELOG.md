# 更新记录

## 未发布

- 默认不再在首个思考前发送单空格正文块（`CODEBUDDY_BRIDGE_THINKING_LEAD=1` 可恢复旧行为），避免每条助手消息多出空白文本块。
- 丢弃工具调用 DSML 标记前的纯空白文本分片，避免工具轮在思考和工具调用之间残留 `text "\n\n"` 块。
- 修复历史裁剪：最新消息超过预算时保留截断版，不再整段丢弃。

## v0.1.8

- 默认关闭 CodeBuddy 原生工具（Bash、Read、Edit、Write 等）：不再向 CLI 传递默认工具集，仅在显式设置 `CODEBUDDY_BRIDGE_NATIVE_TOOLS=1` 时开启；客户端声明的 MCP 工具不受影响。
- 宿主退出或收到 SIGTERM / SIGINT / SIGHUP 时，回收本进程启动过的 `codebuddy --acp` 进程组。此前 CLI 以独立进程组启动，Magpie 重启或 supervisor 停止时没有清理钩子，遗留进程会被 init 收养并长期占用内存；新实例也无法识别它们。
- 修复模型目录获取不全：多账号并行刷新时，超过进程上限的目录探测改为在上限内排队，不再直接返回只有 3 个模型的占位列表；同时合并 ACP `availableModels` 与 model config option 两种模型来源，并保留 `config_option_update` 带来的目录更新。无账号回调时，`provider.models()` 也等待真实目录，不再先交占位列表。

## v0.1.7

首次通过本仓库公开发布，支持在 Magpie 中按 GitHub 地址或固定标签安装。

- 完善中文 README，补齐安装、升级、账号、路由、余额、推理强度、工具执行位置、超时、输入限制和故障排查。
- 将包的仓库、主页和问题反馈元数据指向 `liubaicai/magpie-codebuddy-cli`。
- 修正旧文档中的安装源、版本与来源说明，保留上游 MIT 适配器版权声明，说明内置 logo 的来源。
- 发布包含运行文件、README、授权说明与 logo 的 `.tgz` 安装包，以及 SHA-256 校验文件。

本次不改动推理和工具桥接逻辑。包含此前本地迭代的全部功能与修复：

- v0.1.6：Codebuddy CLI 展示名、内嵌 logo，插件和 Provider 元数据。
- v0.1.5：被放弃的工具轮回收、迟到工具结果完整续接、账号身份隔离、统一目录探测进程上限、并行登录、启动清理及精确 MCP 路径。
- v0.1.4：首次真实思考前的单空格正文兼容措施，支持相关历史表示变化。
- 更早迭代：CodeBuddy ACP 流式接入、多账号授权、积分余额、按账号模型目录、推理档位、活会话复用与客户端 MCP 工具桥接。

详细技术诊断见 `diagnostics/`。早期版本是本地迭代记录，不表示已有对应的公开 GitHub Release。
