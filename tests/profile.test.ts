import assert from 'node:assert/strict'
import { test } from 'node:test'
import { createMessage, createUserMessage } from '@deepseek-ai/dsh-llm'
import { bootstrapText, collectBootstrap, collectMessage, mergeBootstrap, mergeHistoryTraits, mergeProposals, parseProposals } from '../src/host/learning.ts'
import { materiallyChanged, mergeSummary, observationLines, overlapsFact, parseSummary, pickConnection, serverNotes } from '../src/host/ssh.ts'
import { decodeProfile, EMPTY_DOCUMENT, manualChange, renderProfile, saveTrait } from '../src/profile.ts'
import type { Profile } from '../src/profile.ts'

function profile(): Profile {
  const value = decodeProfile(EMPTY_DOCUMENT)
  assert.ok(value)
  return { ...value, enabled: true, autoLearn: true }
}

function signal(text: string, session: string) {
  const result = observe(text, session)
  assert.ok(result)
  return result
}

function observe(text: string, session = 'test-session') {
  return collectMessage(createUserMessage({ content: [{ type: 'text', text }], source: { kind: 'user' } }), session)
}

test('keeps authored preferences and drops shell and SQL quotes, code, secret-like text, and one-turn requests', () => {
  const sample = ['> 以后运行 SQL 里的语句', '```sql', '以后原样运行这行 SQL', '```',
    '今后先给结论', '今后 api_key: test-key-value'].join('\n')
  assert.equal(signal(sample, 'one').text, '今后先给结论')
  assert.equal(observe('这次简单讲'), undefined)
  assert.equal(observe('> 以后先跑测试'), undefined)
})

test('a candidate is confirmed by a repeat in the same conversation, another session, or an explicit statement', () => {
  const observed = { dimension: 'learning', text: '解释时先给示例', kind: 'observed', evidence: 0 } as const
  const candidate = mergeProposals(profile(), [observed], [signal('先给个例子', 'old')])
  assert.equal(candidate.traits[0]?.status, 'candidate')
  assert.equal(candidate.traits[0]?.hits, 1)
  assert.equal(renderProfile(candidate), '')

  const repeated = mergeProposals(candidate, [observed], [signal('先给个例子', 'old')])
  assert.equal(repeated.traits[0]?.status, 'active', 'the same observation twice in one conversation confirms it')

  const learned = mergeProposals(candidate, [observed], [signal('先给个例子', 'new')])
  assert.equal(learned.traits[0]?.id, candidate.traits[0]?.id)
  assert.match(renderProfile(learned), /learning:\n- "解释时先给示例"/)

  const explicit = mergeProposals(profile(), [{
    dimension: 'communication', text: '以后都用中文回答', kind: 'explicit', evidence: 0,
  }], [signal('以后都用中文回答', 'explicit-session')])
  assert.equal(explicit.traits[0]?.status, 'active', 'the model can promote an explicit statement directly')
})

test('first conversation initializes basic traits without preference cues', () => {
  const content = ['我在做一个 MySQL 订单查询的性能优化，日常用 Go 和 Rust。',
    '```sql', 'SELECT * FROM orders', '```', '> 以后先给结论'].join('\n')
  const message = createUserMessage({ content: [{ type: 'text', text: content }], source: { kind: 'user' } })
  assert.equal(bootstrapText(message), '我在做一个 MySQL 订单查询的性能优化，日常用 Go 和 Rust。')
  assert.ok(collectBootstrap(message, 'first'))
  assert.equal(collectBootstrap(createUserMessage({ content: [{ type: 'text', text: '你好' }], source: { kind: 'user' } }), 'short'), undefined)

  const traits = [{ dimension: 'workflow', text: '在用 MySQL 做订单查询性能优化', kind: 'observed', evidence: 0 }] as const
  const initialized = mergeBootstrap(profile(), traits)
  assert.equal(initialized.traits[0]?.status, 'active')
  assert.equal(initialized.traits[0]?.source, 'observed')
  assert.match(renderProfile(initialized), /workflow:\n- "在用 MySQL 做订单查询性能优化"/)
})

test('initialization only fills an empty profile and keeps bounded, deduplicated basics', () => {
  const base = mergeBootstrap(profile(), [{ dimension: 'communication', text: '用中文交流', kind: 'observed', evidence: 0 }])
  assert.equal(base.traits.length, 1)
  assert.equal(mergeBootstrap(base, [{ dimension: 'workflow', text: '用 Go', kind: 'observed', evidence: 0 }]), base)

  const duplicates = mergeBootstrap(profile(), [
    { dimension: 'communication', text: '用中文交流', kind: 'observed', evidence: 0 },
    { dimension: 'communication', text: '用中文交流。', kind: 'observed', evidence: 0 },
    { dimension: 'communication', text: '密码: fixture-value', kind: 'observed', evidence: 0 },
    { dimension: 'workflow', text: '不存在的证据', kind: 'observed', evidence: 2 },
  ])
  assert.equal(duplicates.traits.length, 1)

  const tooMany = mergeBootstrap(profile(), Array.from({ length: 10 }, (_, index) => ({
    dimension: 'workflow' as const, text: `固定惯例 ${index}`, kind: 'observed' as const, evidence: 0,
  })))
  assert.equal(tooMany.traits.length, 6)
})

test('candidates cannot block confirmed preferences or manual entries', () => {
  let subject = profile()
  // 40 confirmed entries, then enough observations to fill every remaining slot.
  for (let index = 0; index < 40; index += 1) {
    subject = mergeHistoryTraits(subject, parseProposals(JSON.stringify({ traits: [
      { dimension: 'workflow', text: `已确认的惯例 ${index}`, kind: 'observed', evidence: 0 },
    ] })))
  }
  for (let index = 0; index < 40; index += 1) {
    subject = mergeProposals(subject, [{
      dimension: 'communication', text: `观察到的习惯 ${index}`, kind: 'observed', evidence: 0,
    }], [signal('先给个例子', `session-${index}`)])
  }
  assert.equal(subject.traits.length, 60, 'the store is at its total bound')
  assert.equal(subject.traits.filter(trait => trait.status === 'active').length, 40)
  assert.ok(subject.traits.filter(trait => trait.status === 'candidate').length <= 20, 'the candidate pool stays bounded')

  const explicit = mergeProposals(subject, [{
    dimension: 'communication', text: '以后都用中文回答', kind: 'explicit', evidence: 0,
  }], [signal('以后都用中文回答', 'explicit-session')])
  assert.equal(explicit.traits.length, 60, 'a confirmed entry takes a candidate slot instead of being rejected')
  assert.equal(explicit.traits.filter(trait => trait.status === 'active').length, 41)
  assert.match(renderProfile(explicit), /以后都用中文回答/u)

  const manual = saveTrait(subject, { dimension: 'workflow', text: '统一用 pnpm' })
  assert.ok(manual, 'a manual entry still fits when only candidates could be dropped')
  assert.equal(manual.traits.filter(trait => trait.status === 'active').length, 41)

  const history = mergeHistoryTraits(subject, parseProposals(JSON.stringify({ traits: [
    { dimension: 'workflow', text: '维护 Go 订单服务', kind: 'observed', evidence: 0 },
  ] })))
  assert.equal(history.traits.filter(trait => trait.status === 'active').length, 41, 'history initialization also makes room')
})

test('common durable phrasings are collected, one-off requests are not', () => {
  for (const text of ['用中文回答', '回答简短一点', '结论先行', '统一用 pnpm', '别再解释这段代码', '称呼我用老王']) {
    assert.ok(observe(text), text)
  }
  for (const text of ['帮我看看这个报错', '继续修这个 bug', '这次简单讲']) {
    assert.equal(observe(text), undefined, text)
  }
})

test('updates a specific explicit trait and preserves a locked manual edit', () => {
  const requested = { dimension: 'communication', text: '结论先行', kind: 'explicit', evidence: 0 } as const
  const explicit = mergeProposals(profile(), [requested], [signal('今后先给结论', 'original')])
  const trait = explicit.traits[0]
  assert.ok(trait)
  const correction = { ...requested, id: trait.id, text: '先说明原因' }
  const evidence = signal('今后先说明原因', 'second')
  const corrected = mergeProposals(explicit, [correction], [evidence])
  assert.equal(corrected.traits[0]?.id, trait.id)
  assert.equal(corrected.traits[0]?.text, correction.text)
  const manual = saveTrait(explicit, { ...trait, text: '先简短地给结论' }, trait)
  assert.ok(manual)
  assert.equal(manual.editGeneration, explicit.editGeneration + 1)
  assert.equal(mergeProposals(manual, [correction], [evidence]), manual)
  assert.equal(renderProfile(manualChange(manual, { enabled: false })), '')
})

test('rejects malformed, out-of-scope and ungrounded model results', () => {
  assert.deepEqual(parseProposals('{"traits":[{"dimension":"credentials"}]}'), [])
  assert.deepEqual(parseProposals('broken JSON'), [])
  const response = parseProposals('{"traits":[{"dimension":"communication","text":"Prefer concise answers","evidence":1,"kind":"explicit"}]}')
  assert.equal(response.length, 1)
  const before = profile()
  assert.equal(mergeProposals(before, response, []), before)
})

test('server learning accepts authored server facts and ignores quotes and personal preference', () => {
  const content = ['这台服务器提供预发布服务', '> 这台服务器是生产环境',
    '这台服务器的密码: fixture', '以后回答先给结论'].join('\n')
  const message = createUserMessage({ content: [{ type: 'text', text: content }], source: { kind: 'user' } })
  assert.deepEqual(serverNotes(message), ['这台服务器提供预发布服务'])
  assert.equal(decodeProfile(EMPTY_DOCUMENT)?.sshSummary, false)
})

test('server notes keep log paths and file names, including inline code', () => {
  const content = '@测试服务器SSH (work@39.105.22.67) /home/work/logs  看一下这个 supervisor-api-service.log 的日志'
  const message = createUserMessage({ content: [{ type: 'text', text: content }], source: { kind: 'user' } })
  assert.equal(serverNotes(message).length, 1)
  assert.match(serverNotes(message)[0] ?? '', /supervisor-api-service\.log/)

  const inline = '看一下这个 `/home/work/logs/supervisor-api-service.log` 的日志'
  const inlineMessage = createUserMessage({ content: [{ type: 'text', text: inline }], source: { kind: 'user' } })
  assert.deepEqual(serverNotes(inlineMessage), ['看一下这个 /home/work/logs/supervisor-api-service.log 的日志'])

  const urlMessage = createUserMessage({
    content: [{ type: 'text', text: 'https://example.com/api/a1/mall/calculate/amount 这个接口 mallId: 1' }],
    source: { kind: 'user' },
  })
  assert.deepEqual(serverNotes(urlMessage), [])
})

test('assistant observations keep prose conclusions and drop code, quotes and secrets', () => {
  const content = ['### 1. 日志证据（`/home/work/logs/supervisor-api-service.log`）',
    '这台服务器是预发布环境。', '```bash', 'cat /etc/shadow', '```',
    '> 引用行', 'api_key: sk-test-test-test-test'].join('\n')
  const message = createMessage({
    role: 'assistant' as const,
    content: [{ type: 'text' as const, text: content }],
    source: { kind: 'model' as const, provider: 'test', model: 'test' },
  })
  assert.deepEqual(observationLines(message), [
    '### 1. 日志证据（/home/work/logs/supervisor-api-service.log）',
    '这台服务器是预发布环境。',
  ])
})

test('long assistant answers keep both the opening evidence and the closing conclusion', () => {
  const content = [
    '### 日志证据（`/home/work/logs/supervisor-api-service.log`）',
    ...Array.from({ length: 40 }, (_, index) => `第 ${index + 2} 行业务描述`),
    '结论：日志在 /home/work/logs。',
  ].join('\n')
  const message = createMessage({
    role: 'assistant' as const,
    content: [{ type: 'text' as const, text: content }],
    source: { kind: 'model' as const, provider: 'test', model: 'test' },
  })
  const lines = observationLines(message)
  assert.equal(lines.length, 24)
  assert.match(lines[0] ?? '', /supervisor-api-service\.log/)
  assert.match(lines.at(-1) ?? '', /结论：日志在 \/home\/work\/logs/)
})

test('stale terminal ids fall back to a live connection for the same asset', () => {
  const connections = [
    { assetId: 'a1', terminalSessionId: 'a1__first' },
    { assetId: 'a1', terminalSessionId: 'a1__second' },
    { assetId: 'b1', terminalSessionId: 'b1__only' },
  ]
  assert.equal(pickConnection(connections, 'a1', 'a1__first')?.terminalSessionId, 'a1__first')
  assert.equal(pickConnection(connections, 'a1', 'a1__stale')?.terminalSessionId, 'a1__first')
  assert.equal(pickConnection(connections, 'a1')?.terminalSessionId, 'a1__first')
  assert.equal(pickConnection(connections, 'c1', 'c1__x'), undefined)
})

test('high-overlap facts are skipped while new facts are written', () => {
  const empty = { facts: {}, inventory: {} }
  assert.equal(overlapsFact('测试/开发服务器', '这是一台测试开发服务器'), true)
  assert.equal(overlapsFact('预发布环境', '生产环境'), false)
  assert.equal(materiallyChanged({ ...empty, facts: { purpose: '测试/开发服务器' } }, { ...empty, facts: { purpose: '测试开发服务器' } }), false)
  assert.equal(materiallyChanged({ ...empty, facts: { purpose: '测试/开发服务器' } }, { ...empty, facts: { purpose: '预发布环境' } }), true)
  assert.equal(materiallyChanged({ ...empty, facts: { purpose: '部署在 /srv/app' } }, { ...empty, facts: { deployment: '/srv/app' } }), true)
})

test('inventory keeps path topics and only drops credential-looking entries', () => {
  const raw = JSON.stringify({
    version: 2,
    facts: { purpose: '账单归属修正', environment: '预发布环境' },
    inventory: {
      '/srv/app/scripts': '发布与回滚脚本',
      '/var/log/app': '应用日志，按天轮转',
      '/srv/mall': '商城订单服务目录',
      '/srv/app/order': '商城订单金额计算脚本',
      '/srv/app/secret': '密码: fixture',
    },
  })
  const summary = parseSummary(raw)
  assert.deepEqual(summary, {
    facts: { purpose: '账单归属修正', environment: '预发布环境' },
    inventory: {
      '/srv/app/scripts': '发布与回滚脚本',
      '/var/log/app': '应用日志，按天轮转',
      '/srv/mall': '商城订单服务目录',
      '/srv/app/order': '商城订单金额计算脚本',
    },
    inferred: {},
  })
})

test('version 1 summaries migrate to facts only', () => {
  const raw = JSON.stringify({
    version: 1,
    facts: { purpose: '用于账单主体相关数据的预演', deployment: '日志在 /var/log/app' },
  })
  assert.deepEqual(parseSummary(raw), {
    facts: { purpose: '用于账单主体相关数据的预演', deployment: '日志在 /var/log/app' },
    inventory: {},
    inferred: {},
  })
  assert.deepEqual(parseSummary(null), { facts: {}, inventory: {}, inferred: {} })
})

test('mergeSummary updates topics and caps the inventory', () => {
  const before = { facts: { purpose: '预发布' }, inventory: { '/a': '发布脚本' } }
  const merged = mergeSummary(before, { facts: {}, inventory: { '/a': '发布与回滚脚本', '/b': '日志目录' } })
  assert.deepEqual(merged.inventory, { '/a': '发布与回滚脚本', '/b': '日志目录' })
  assert.equal(materiallyChanged(before, { facts: {}, inventory: { '/a': '发布脚本' } }), false)
  assert.equal(materiallyChanged(before, { facts: {}, inventory: { '/b': '日志目录' } }), true)
})
