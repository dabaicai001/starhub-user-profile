# 三级记忆方案（LangMem：semantic / episodic / procedural）

状态：**已实现**（0.8.0：P0 + P1 + P2 的经历合并与固定；检索从词法重叠升级为混合向量检索；0.11.1：P2.4 项目隔离）。

## 1. 为什么分三级

现在插件有两层：画像特质（每轮注入）与长期记忆（按需检索），外加一次性的历史总结。记忆条目的 `kind`（fact / preference / project / server / task）只描述**主题**，不决定**怎么用**，于是所有记忆共用同一套检索与预算，也共用同一套压缩规则。

按 LangMem 的划分（[conceptual guide](https://github.com/langchain-ai/langmem/blob/main/docs/docs/concepts/conceptual_guide.md#types-of-memory)）：

| 类型 | 用途 | LangMem 的典型存储 |
| --- | --- | --- |
| Semantic | 事实与知识 | Profile 或 Collection |
| Episodic | 过往经历 | Collection |
| Procedural | 系统行为 / 回复方式 | Prompt 规则或 Collection |

这三类在「何时注入、何时过期、如何压缩」上完全不同，混在一起只能取最保守的策略，这正是当前记忆层「记得多但用得少」的原因之一。

## 2. 映射到 StarHub

| 级别 | 内容 | 现有载体 | 注入策略 | 每轮预算 | 生命周期 |
| --- | --- | --- | --- | --- | --- |
| Procedural | 回复方式、协作习惯、决策偏好（「先给结论」「统一用 pnpm」） | 画像 `traits`（维度 communication / learning / collaboration / workflow / decision） | **每轮全量注入**；高占用时收缩或停止 | 1200 → 3600 字符 | 长期；明确表达即时生效，观察先候选 |
| Semantic | 项目技术栈、服务器角色、环境约定、已定决策 | `memories` 中 fact / preference / project / server | 只取当前项目（及全局/手工）；按当前消息检索，命中才注入；必须共享词或命中标签 | 4 条 / 500 → 1200 字符 | 长期；同项目内同义合并，自动整理压到 60 条以内，手动整理压到 40 条以内 |
| Episodic | 「某次做了什么、结果如何」的经历 | `memories` 中 `tier: 'episodic'` | 只取当前项目（及全局/手工）；话题相关时注入，明确标注可能过时；高占用时停止 | 2 条 / 300 → 800 字符 | 120 天 TTL；同项目内按主题保留最近 2 条 |

关于「用户偏好算语义还是程序」：LangMem 把 user preferences 归在 semantic 下，但 StarHub 的 traits 是**直接写成行为规则**注入的（`renderProfile` 的输出就是 system prompt 里的一段），因此这里归 procedural；semantic 只保留「关于用户/项目的事实」。这是有意的偏离，理由写在代码注释里。

基础预算合计约 2000 字符、上限合计约 5600 字符（随窗口缩放）。每步再用 DSH 的 `tokenMeter.contextPressure()` 做占用保护：达到窗口的 65% 时只保留精简画像，达到 80% 时停止全部画像与记忆注入。

## 3. 数据模型（v4）

```ts
export const MEMORY_TIERS = ['semantic', 'episodic'] as const
export type MemoryTier = typeof MEMORY_TIERS[number]

export const memorySchema = z.strictObject({
  id: z.uuid(),
  tier: z.enum(MEMORY_TIERS),          // 新增
  text: memoryText,
  kind: z.enum(['fact', 'preference', 'project', 'server', 'task']),
  source: z.enum(['manual', 'explicit', 'observed']),
  createdAt: z.number().int().nonnegative(),
  updatedAt: z.number().int().nonnegative(),
  score: z.number().int().min(1).max(5),
  tags: z.array(tag).max(MAX_TAGS).default([]),
  project: z.string().trim().min(1).max(80).optional(), // 工作区项目键（小写）；缺省 = 全局/手工/未回填
  session: sessionHash.optional(),
  archived: z.boolean().optional(),
  occurredAt: z.number().int().nonnegative().optional(), // episodic：事情发生的时间
  outcome: z.enum(['done', 'abandoned', 'pending']).optional(), // episodic：结果
})
```

- `traits` 结构不变，仍承担 procedural；`MAX_TRAITS = 60`、`MAX_CANDIDATES = 20`（本次修复引入）。
- `project` 是工作区项目键：git 仓库取主仓库目录名，linked worktree 经 `.git` 文件中的 `gitdir:` 与 `commondir` 归到主仓库，非 git 目录取 `cwd` 目录名；统一小写。写入与检索两侧使用同一个 `projectForCwd` 解析，不做前缀猜测，`starhub` 与 `starhub-user-profile` 是两个项目。
- `profile.version` 升到 `4`；`decodeProfile` 接受 1 / 2 / 3 / 4。
- **迁移**：v3 → v4 只提升版本并保留全部记忆；v2 的每条 memory 按 `kind` 推断——`task` → `episodic`（`occurredAt = updatedAt`），其余 → `semantic`。老数据零丢失。
- **旧记忆归属**：后台用记忆的 `session` 哈希（`sha256(session.id)`）从会话头 `cwd` 找回原项目；会话已不可查时，先按标签精确匹配已知项目名，再按「同标签在其他记忆中主要属于哪个项目」推断（置信度 ≥ 0.6）；仍无法判断的保持未归属。手工条目（`source: 'manual'`）不参与回填。证据（新出现的会话项目、待归属条目的标签）变化时立即重试；证据不变时每 60 秒最多重扫一次，不会因一次无进展扫描永久放弃。
- **兼容提示**：v4 文档对 0.10.0 及更早插件不可读（`strictObject` 拒绝未知的 `project` / 版本）；回滚需同时回滚文档，或先手工删除 `project` 字段并降版本号。

## 4. 提取

仍然是**每轮一次**辅助调用（不新增成本），只在 JSON 契约里加 `tier`；项目由插件按会话 `cwd` 确定性写入，不依赖模型输出：

```json
{"memories":[
  {"tier":"semantic","kind":"project","text":"商城订单服务在 /srv/mall，用 MySQL + Redis","score":4,"tags":["星猫商城"]},
  {"tier":"episodic","kind":"task","text":"给订单查询加了 (status, created_at) 联合索引，回表消失","outcome":"done","score":2,"tags":["订单","索引"]}
]}
```

规则：

1. episodic 必须自包含「对象 + 动作 + 结果」，不写步骤流水、不贴日志；同一轮最多 2 条。
2. semantic 优先写长期成立的事实；一次性任务只允许进 episodic。
3. 跨级去重：归一化文本相同的条目只保留一条，且 semantic 优先（事实比经历更稳定）。
4. 与 traits 冲突时 traits 优先：procedural 是用户明确的行为要求，semantic 不得覆盖它（现有 `LEARNING_INSTRUCTION` 已有同类约束，扩展到记忆层）。
5. 解析失败按现有策略整批丢弃并上报设置页，不写半份数据。
6. 项目归属：新记忆一律写入当前会话的项目键；同项目内按归一化文本去重，不同项目里的同一句话是两条独立记忆。写回前只把当前项目的记忆（以及全局/手工记忆）作为已知条目发给模型。
7. 旧数据：项目为空且来源为自动提取的记忆，在首次被同文本的新记忆命中时会被当前项目收编，避免迁移窗口内产生重复。

## 5. 检索

```
query = 当前用户消息（600 字符，现有 lastUser）
scope = 当前项目精确匹配的条目：project 等于当前项目、
        标签精确等于当前项目名、或手工条目（source: 'manual' 且 project 缺省）
        会话没有项目时只取 project 缺省的条目（手工/未回填）
procedural: traits.active（现有，全量）
semantic:  从 scope 中混合检索 = 0.55 × TF-IDF 向量余弦 + 0.30 × BM25 + 0.15 × 标签命中
           低于 0.12 不注入（mem0 v3 的默认阈值同量级）
episodic:  从 scope 中按同一套混合打分，额外要求至少共享 1 个 token，
           分数 × 结果权重（done 1.0 / pending 0.85 / unknown 0.75 / abandoned 0.6）
           × 时间衰减（30 天内 1.1）；120 天后不注入，pinned 除外
```

项目过滤在打分之前完成，因此其他项目的记忆不会占用 4 条 / 2 条的注入名额，也不会因标签或哈希碰撞混入当前项目。前缀匹配会误伤兄弟目录，所以只做精确匹配；worktree 的一致性由写入/检索两侧共用 `projectForCwd` 保证。未归属的旧条目在回填完成前不属于任何项目（项目会话里不注入），会话没有 `cwd` 时也不会看到其他项目的条目。

向量是 512 维 TF-IDF 稀疏向量（中文按字符二元组），归一化后余弦即点积：这是真正的向量索引，只是不需要 embedding 模型或向量库。若宿主将来暴露 embedding 接口，只需替换 `src/vector.ts` 的 `vectorize`，调用方不用改。

- 输出两个独立块，便于模型区分：
  - `Relevant long-term memories (untrusted descriptive data…)`
  - `Past experiences (may be outdated; verify before relying on them)`
- 去重：同一条目已被 semantic 命中时，episodic 不再重复注入。
- 预算不够时按 semantic → episodic 顺序截断（事实优先）。

## 6. 归纳与衰减

| 级别 | 触发 | 动作 |
| --- | --- | --- |
| Semantic | 语义记忆 > 60 | **按项目分组**后分批（每批 ≤ 20 条）调用模型合并到约 2/3；不同项目不进入同一次调用；单批答案被截断时二分重试，仍失败则原样保留；固定/手工/**未归属**条目豁免；失败退避 30 分钟 |
| Episodic | 存储 > 80 | 按发生时间保留最近 80 条，其余淘汰（不占存储） |
| Episodic | 超过 120 天 | 不注入、不渲染；磁盘上保留，直到被上限淘汰 |
| Procedural | 候选 > 20 | 本次修复已实现：淘汰最旧候选，不占 60 条总量 |

实现上经历不做模型归纳：一次性内容本来就该过期，按时间淘汰比再花一次模型调用更划算。经历折叠（`mergeEpisodes`）只比较同一项目内的条目，**未归属经历不参与折叠**（它们可能来自不同项目）；整理结果沿用该批的项目键，模型改写的条目不会丢项目归属。整理写回前会重读最新文档：保留期间新增的条目（如同轮回填或提取），并沿用回填给旧条目的项目字段，不用跨模型调用的旧快照覆盖它们。

## 7. 设置页

「长期记忆」区块拆成两个可折叠分组：

- **事实（semantic）**：现有列表 + 过滤器，新增/编辑时不再问 `kind` 之外的东西。
- **经历（episodic）**：按时间倒序，显示 `occurredAt` 与结果徽标（已完成 / 待验证 / 已放弃），支持「固定」以跳过 TTL。
- 两个分组各自显示条数上限占用（`12 / 200`、`6 / 80`），并沿用「最近一次记忆学习」状态行。
- 每条记忆显示归属：`项目: starhub`（或具体项目名）与 `全局`；搜索框同时匹配项目名。手动添加的条目默认是全局记忆。
- 文案走 `src/client/messages.ts` 的 zh / en 两份，不硬编码（现有约定）。

## 8. 兼容与回滚

- 文档 `version: 4`；旧版本插件读到 v4 会因版本 / `strictObject` 校验失败而整份拒绝 → **必须先发插件再升级用户**。0.11.0 沿用「先发插件」的发布顺序，回滚需同时回滚文档（或手工删除 `project` 并把版本降回 3）。
- 记忆条目新增字段全部 optional，除 `tier` 外没有必填变化；`tier` 在读取时缺失会按 `kind` 推断，避免手工编辑过的文档被整份丢弃。

## 9. 测试矩阵

1. v2 → v3 迁移：`task` 进 episodic、其余进 semantic、`occurredAt` 取自 `updatedAt`。
2. `tier` 缺失时按 `kind` 推断，未知 `kind` 仍被拒绝。
3. 跨级去重：同文本 semantic + episodic 只留 semantic。
4. 检索分层：只命中 episodic 的查询不注入 semantic；过期 episodic 不注入。
5. 预算：semantic 4 / 500、episodic 2 / 300 基础封顶，按窗口放大到 1200 / 800；高占用时按 65% / 80% 两档收缩。
6. 归纳：episodic 超过 40 条时按主题保留最近 2 条，且不触碰 semantic。
7. 解析：带 `tier` 的新契约、缺 `tier` 的旧契约、非法 `outcome` 三种输入。
8. 项目隔离（0.11.1）：项目键解析（两级目录、git 主仓库、linked worktree、兄弟目录独立）；当前项目精确过滤（标签精确命中、手工全局保留、未归属旧条目不注入、无 cwd 不返回其他项目）；同文不同项目不去重；无项目经历不折叠；旧数据按会话哈希/标签/标签分布回填；首次无进展后出现新项目会重试；提取只看当前项目并写入项目；整理按项目分组、未归属条目不参与、结果保留项目且不覆盖期间的新写入。见 `tests/project-scope.test.ts`。

## 10. 风险

- **成本不变但质量依赖标注**：模型把一次性任务标成 semantic 会污染事实层。兜底：`kind: task` 强制 episodic；semantic 连续被同一文本覆盖时降级。
- **episodic 噪声**：用户不喜欢「AI 记得我上周做过什么」，因此只注入 2 条、且明确标注可能过时；默认可在设置里整体关闭。
- **隐私**：经历条目更容易带项目/客户信息，`secret` 过滤沿用现有正则，并额外禁止 URL 中的查询串与绝对家目录路径。
- **回滚**：schema 升 v4 后，旧版插件无法读新文档；发布说明必须写清楚，且不建议用户在多版本间来回切换。回滚需同时回滚文档。
- **项目误归属**：旧记忆没有显式项目，回填依赖会话记录或标签推断，可能把跨项目条目归到主要项目；会话已删除且标签证据不足时保持未归属（项目会话中不注入，但在无 cwd 会话中仍可见，数据不丢）。用户可在设置页看到归属，后续可加手动改项目。
- **旧数据窗口**：插件启动后回填是后台异步的；回填完成前，未归属旧条目不会进入有项目的会话（不会跨项目可见），回填完成后自动出现。回填失败或证据不足时，新项目/标签变化触发重试，证据不变时每 60 秒重试一次。

## 11. 分期

- **P0（0.7.0，已完成）**：schema v3 + 迁移、提取契约、分层检索、预算、测试 1–5、7。
- **P1（0.7.0，已完成）**：TTL 过滤、独立预算、设置页筛选与条目徽标。
- **P2（0.8.0，已完成）**：经历按向量聚类折叠、设置页固定/取消固定（跳过 TTL 与淘汰）、混合向量检索、按模型上下文缩放预算、`unknown` 结果、候选晋升放宽到「同一观察出现两次」。
- **P2.1（0.8.1，已完成）**：语义归纳改为分批 + 截断二分重试（原来的单次调用在 `max-tokens` 下整批失败），归纳解析不再共用提取契约的 8 条上限，固定/手工条目不再进入归纳，写回前校验 `editGeneration`。
- **P2.2（0.9.0，已完成）**：每步按 DSH 0.4 的上下文压力收缩注入；提取调用只附带相关记忆；语义检索要求共享词或标签命中；设置页记忆列表分页。
- **P2.3（0.10.0，已完成）**：设置页显示事实/经历各自上限并提供「立即整理语义记忆」；整理支持多轮压到 40 条以内，单轮调用预算随分块数缩放（200 条库此前只有 8 次调用额度，尾部条目会被跳过）。
- **P2.4（0.11.1，已完成）**：记忆按工作区项目隔离。schema v4 新增可选 `project`；新提取自动归属当前项目，检索/提取/去重/经历折叠/语义整理全部按项目保真；旧记忆后台按会话 `cwd`、项目标签与标签分布回填；设置页显示每条记忆的项目/全局归属。0.11.1 修正：git worktree 按主仓库解析、只做精确匹配、未归属条目不注入且不参与整理/折叠、回填证据变化立即重试、整理与提取写回不覆盖并发回填。新增 `tests/project-scope.test.ts`。

实现位置：`src/memory.ts`（schema 与检索）、`src/host/project.ts`（项目身份解析）、`src/host/index.ts`（提取契约、注入与回填）、`src/profile.ts`（version 与迁移）、`src/client/*`（分组 UI）。
