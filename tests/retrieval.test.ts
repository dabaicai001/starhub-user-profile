import assert from 'node:assert/strict'
import { test } from 'node:test'
import {
  decodeMemories, EPISODIC_TTL_MS, MAX_EPISODIC, mergeEpisodes, rankEpisodes, rankMemories, renderEpisodes,
  renderMemories, tierOf, trimMemories,
} from '../src/memory.ts'
import type { Memory } from '../src/memory.ts'
import { bm25, cluster, cosine, saturate, similarity, vectorize, buildIdf } from '../src/vector.ts'
import { decodeProfile } from '../src/profile.ts'

const DAY = 24 * 3_600_000

function memory(text: string, overrides: Partial<Memory> = {}): Memory {
  const now = Date.now()
  return {
    id: crypto.randomUUID(), tier: 'semantic', text, kind: 'fact', source: 'manual',
    createdAt: now, updatedAt: now, score: 3, tags: [], ...overrides,
  }
}

function body(rendered: string): string {
  return rendered.split('\n').slice(1).join('\n')
}

test('vectors place a related text closer than an unrelated one', () => {
  const corpus = ['订单服务用 MySQL 和 Redis', '部署日志在 /var/log/app', '订单查询加了联合索引']
  const idf = buildIdf([...corpus, '订单服务的索引怎么优化'])
  const query = vectorize('订单服务的索引怎么优化', idf)
  const related = cosine(query, vectorize(corpus[2] ?? '', idf))
  const unrelated = cosine(query, vectorize(corpus[1] ?? '', idf))
  assert.ok(related > unrelated)
  assert.ok(related > 0.1 && related <= 1)
})

test('similarity is symmetric and the cluster groups near duplicates', () => {
  assert.equal(similarity('给订单加了索引', '给订单加了索引。'), similarity('给订单加了索引。', '给订单加了索引'))
  assert.ok(similarity('给订单加了索引', '给订单加了索引。') > 0.9)

  const groups = cluster(['给订单加了索引', '给订单加了索引。', '部署日志在 /var/log'], 0.8)
  assert.equal(groups.length, 2)
  assert.deepEqual(groups.find(group => group.length === 2), [0, 1])
})

test('bm25 ranks keyword matches without normalising the best one to a constant', () => {
  const scores = bm25(['订单服务用 MySQL', '部署日志在 /var/log'], '订单服务 MySQL')
  assert.ok((scores[0] ?? 0) > (scores[1] ?? 0))
  assert.ok((scores[1] ?? 0) >= 0)
  assert.ok(saturate(scores[0] ?? 0) > 0 && saturate(scores[0] ?? 0) < 1)
  assert.equal(saturate(0), 0)
})

test('an unrelated query injects nothing instead of the least-bad entry', () => {
  const memories = [
    memory('订单服务用 MySQL 和 Redis', { kind: 'project' }),
    memory('部署日志在 /var/log/app', { kind: 'server' }),
  ]
  assert.deepEqual(rankMemories(memories, '今天天气不错'), [])
})

test('unrelated entries are filtered by the fused threshold', () => {
  const ranked = rankMemories([
    memory('订单服务用 MySQL 和 Redis', { kind: 'project' }),
    memory('周末喜欢徒步', { kind: 'preference' }),
  ], '订单服务的 MySQL 配置')
  assert.equal(ranked.length, 1)
  assert.match(ranked[0]?.text ?? '', /MySQL/)
})

test('pinned experiences survive the TTL and the cap', () => {
  const stale = memory('去年迁移了数据库', {
    tier: 'episodic', kind: 'task', pinned: true, outcome: 'done',
    occurredAt: Date.now() - EPISODIC_TTL_MS - DAY, updatedAt: Date.now() - EPISODIC_TTL_MS - DAY,
  })
  assert.equal(rankEpisodes([stale], '迁移数据库').length, 1)
  assert.match(renderEpisodes([stale]), /迁移了数据库/)

  const episodes = Array.from({ length: MAX_EPISODIC + 5 }, (_, index) => memory(`经历 ${index}`, {
    tier: 'episodic', kind: 'task', score: 1, occurredAt: Date.now() - index * DAY,
  }))
  const trimmed = trimMemories([...episodes, stale])
  assert.ok(trimmed.some(entry => entry.id === stale.id), 'a pinned entry is never evicted')
  assert.equal(trimmed.filter(entry => tierOf(entry) === 'episodic').length, MAX_EPISODIC)
})

test('repeated experiences are folded into the newest entry', () => {
  const older = memory('给订单查询加了联合索引', {
    tier: 'episodic', kind: 'task', project: 'test-project', occurredAt: Date.now() - 3 * DAY, outcome: 'unknown', tags: ['订单'],
  })
  const newer = memory('给订单查询加了联合索引。', {
    tier: 'episodic', kind: 'task', project: 'test-project', occurredAt: Date.now() - DAY, outcome: 'done', tags: ['索引'],
  })
  const merged = mergeEpisodes([older, newer])
  assert.equal(merged.length, 1)
  assert.equal(merged[0]?.id, newer.id)
  assert.deepEqual([...(merged[0]?.tags ?? [])].sort(), ['索引', '订单'])
  assert.equal(merged[0]?.outcome, 'done')
})

test('two different experiences are not folded together', () => {
  const first = memory('给订单查询加了联合索引', { tier: 'episodic', kind: 'task', occurredAt: Date.now() })
  const second = memory('把 Redis 从 6 升到 7', { tier: 'episodic', kind: 'task', occurredAt: Date.now() })
  assert.equal(mergeEpisodes([first, second]).length, 2)
})

test('a migrated task carries an unknown outcome instead of pretending to be pending', () => {
  const document = JSON.stringify({
    version: 2, enabled: true, autoLearn: true, sshSummary: false, editGeneration: 0, traits: [],
    memories: [{
      id: crypto.randomUUID(), text: '给订单查询加了索引', kind: 'task', source: 'observed',
      createdAt: Date.now(), updatedAt: Date.now(), score: 2, tags: [],
    }],
  })
  const profile = decodeProfile(document)
  assert.equal(profile?.memories[0]?.tier, 'episodic')
  assert.equal(profile?.memories[0]?.outcome, 'unknown')
  assert.match(renderEpisodes(decodeMemories(profile?.memories)), /unknown/)
})

test('the injected blocks respect the budget they are given', () => {
  const entries = Array.from({ length: 5 }, (_, index) => memory(`服务 ${index} 部署在 /srv/app${index} 并挂载配置`, { kind: 'server' }))
  assert.ok(body(renderMemories(entries, 80)).length <= 80)
  assert.ok(body(renderMemories(entries)).length > body(renderMemories(entries, 80)).length)

  const episodes = [memory('给订单服务加索引', { tier: 'episodic', kind: 'task', occurredAt: Date.now() })]
  assert.ok(body(renderEpisodes(episodes, Date.now(), 30)).length <= 30)
})
