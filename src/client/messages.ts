const zh = {
  title: 'AI 用户画像',
  intro: '管理 AI 在对话中参考的长期偏好。',
  preferences: '画像设置', traits: '画像特质', all: '全部',
  enable: '在对话中使用画像',
  learn: '从对话中自动学习',
  learnHint: '开启后，首次对话结束会由当前配置的模型在后台初始化一份基础画像；之后有相关偏好时继续归纳。',
  sshSummary: '读写 StarHub SSH 服务器摘要',
  sshHint: '需要安装支持此联动的 StarHub。开启后读取远端 ~/.starhub/server-profile.json，并从明确关联到该终端的对话提取服务器信息。',
  historyHint: '用于回答的画像摘要可能出现在 DSH 会话记录中。',
  dimensions: { communication: '沟通表达', learning: '学习与理解', collaboration: '协作方式', workflow: '工作习惯', decision: '决策偏好' },
  sources: { manual: '手动添加或确认', explicit: '用户明确表达', observed: '从对话归纳' },
  locked: '已锁定', candidate: '候选', empty: '暂无特质', emptyHint: '添加一条希望 AI 记住的偏好，例如「先给结论」。开启自动学习后，首次对话结束会自动补上基础条目。',
  filteredEmpty: '这个维度暂无特质。', add: '添加特质', edit: '编辑', editTrait: '编辑特质', save: '保存', cancel: '取消',
  dimension: '维度', description: '特质描述', unlock: '解锁', lock: '锁定', approve: '确认', remove: '删除',
  preview: '预览发送给 AI 的画像', previewEmpty: '当前没有可注入的画像内容。', clear: '清空画像',
  clearConfirm: '清空已生效和候选特质，并取消已排队的学习。',
  loading: '正在读取画像…', unavailable: '此 DSH 配置未提供用户画像设置。',
  invalid: '画像数据格式无效，请检查 DSH 配置。', readOnly: '此 DSH 配置为只读。',
  validation: '请输入不重复的单行特质，或先删除已有条目以腾出空间。',
  conflict: '画像刚刚更新。请查看最新条目后重试。', failed: '无法保存画像，请重试。', saved: '已保存',
}

const en: typeof zh = {
  title: 'AI User Profile',
  intro: 'Manage the long-term preferences AI can use in your conversations.',
  preferences: 'Profile settings', traits: 'Profile traits', all: 'All',
  enable: 'Use the profile in conversations',
  learn: 'Learn from conversations',
  learnHint: 'Once enabled, the first conversation initializes a basic profile in the background; later relevant turns keep learning.',
  sshSummary: 'Read and update StarHub SSH server summaries',
  sshHint: 'Requires a compatible StarHub plugin. Reads ~/.starhub/server-profile.json on the remote host and learns server facts from conversations explicitly linked to its terminal.',
  historyHint: 'The profile summary sent to the model may appear in DSH session history.',
  dimensions: { communication: 'Communication', learning: 'Learning', collaboration: 'Collaboration', workflow: 'Work habits', decision: 'Decision preferences' },
  sources: { manual: 'Added or confirmed by you', explicit: 'Stated by you', observed: 'Learned from conversation' },
  locked: 'Locked', candidate: 'Candidate', empty: 'No traits yet', emptyHint: 'Add a preference you want AI to remember, such as “Start with the conclusion.” With learning on, the first conversation adds basic traits automatically.',
  filteredEmpty: 'No traits in this category yet.', add: 'Add trait', edit: 'Edit', editTrait: 'Edit trait', save: 'Save', cancel: 'Cancel',
  dimension: 'Dimension', description: 'Trait description', unlock: 'Unlock', lock: 'Lock', approve: 'Confirm', remove: 'Delete',
  preview: 'Preview the profile sent to AI', previewEmpty: 'There is no profile content to include.', clear: 'Clear profile',
  clearConfirm: 'Clear active and candidate traits and cancel queued learning.',
  loading: 'Loading the profile…', unavailable: 'User profile settings are unavailable in this DSH configuration.',
  invalid: 'The profile data is invalid. Check the DSH configuration.', readOnly: 'This DSH configuration is read-only.',
  validation: 'Enter a unique, single-line trait or remove an existing trait to make room.',
  conflict: 'The profile changed. Review the latest traits and try again.', failed: 'Could not save the profile. Try again.', saved: 'Saved',
}

export function messages(language: string) {
  return language.toLowerCase().startsWith('zh') ? zh : en
}
