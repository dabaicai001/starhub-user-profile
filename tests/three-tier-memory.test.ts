import assert from 'node:assert/strict'
import { test } from 'node:test'
import {
  decodeMemories, EPISODIC_TTL_MS, MAX_EPISODIC, MAX_MEMORIES, parseMemories, rankEpisodes, rankMemories,
  renderEpisodes, renderMemories, tierOf, trimMemories, upsertMemory,
} from '../src/memory.ts'
import type { Memory } from '../src/memory.ts'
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

test('version 2 documents migrate into explicit semantic and episodic layers', () => {
  const updatedAt = Date.now() - 5 * DAY
  const document = JSON.stringify({
    version: 2, enabled: true, autoLearn: true, sshSummary: false, editGeneration: 0, traits: [],
    memories: [
      { id: crypto.randomUUID(), text: '商城订单服务用 MySQL', kind: 'project', source: 'observed', createdAt: updatedAt, updatedAt, score: 3, tags: [] },
      { id: crypto.randomUUID(), text: '给订单查询加了联合索引，回表消失', kind: 'task', source: 'observed', createdAt: updatedAt, updatedAt, score: 2, tags: [] },
    ],
  })
  const profile = decodeProfile(document)
  assert.ok(profile)
  assert.equal(profile.version, 3)
  const [fact, episode] = profile.memories
  assert.equal(fact?.tier, 'semantic')
  assert.equal(episode?.tier, 'episodic')
  assert.equal(episode?.occurredAt, updatedAt, 'the old update time stands in for when it happened')
})

test('entries without a stored tier infer the layer from their kind', () => {
  assert.equal(tierOf({ kind: 'task' } as Memory), 'episodic')
  assert.equal(tierOf({ kind: 'server' } as Memory), 'semantic')
  assert.equal(tierOf({ kind: 'fact', tier: 'episodic' } as Memory), 'episodic')
})

test('a fact is never downgraded and an experience is upgraded to a fact', () => {
  const fact = memory('服务部署在 /srv/app', { kind: 'server' })
  const kept = upsertMemory([fact], {
    text: '服务部署在 /srv/app', kind: 'task', tier: 'episodic', score: 3, tags: [], outcome: 'done',
  })
  assert.equal(kept.length, 1)
  assert.equal(kept[0]?.tier, 'semantic')
  assert.equal(kept[0]?.occurredAt, undefined)

  const episode = memory('迁移了数据库', { tier: 'episodic', kind: 'task', occurredAt: Date.now(), outcome: 'done' })
  const upgraded = upsertMemory([episode], { text: '迁移了数据库', kind: 'project', tier: 'semantic', score: 4, tags: [] })
  assert.equal(upgraded[0]?.tier, 'semantic')
  assert.equal(upgraded[0]?.occurredAt, undefined, 'an upgrade drops the experience fields')
})

test('facts and experiences are retrieved by separate layers', () => {
  const fact = memory('订单服务用 MySQL 和 Redis', { kind: 'project' })
  const episode = memory('给订单服务加了 MySQL 慢查询索引', {
    tier: 'episodic', kind: 'task', occurredAt: Date.now(), outcome: 'done',
  })
  assert.deepEqual(rankMemories([fact, episode], '订单服务 MySQL').map(entry => entry.id), [fact.id])
  assert.deepEqual(rankEpisodes([fact, episode], '订单服务 MySQL').map(entry => entry.id), [episode.id])
})

test('an expired experience is neither ranked nor rendered', () => {
  const stale = memory('去年迁移了数据库', {
    tier: 'episodic', kind: 'task', outcome: 'done',
    occurredAt: Date.now() - EPISODIC_TTL_MS - DAY, updatedAt: Date.now() - EPISODIC_TTL_MS - DAY,
  })
  assert.equal(rankEpisodes([stale], '迁移了数据库').length, 0)
  assert.equal(renderEpisodes([stale]), '')
})

test('each layer keeps its own prompt budget', () => {
  const facts = Array.from({ length: 10 }, (_, index) => memory(`服务 ${index} 部署在 /srv/app${index}`, {
    kind: 'server', score: 5,
  }))
  const ranked = rankMemories(facts, '服务 部署 /srv/app')
  assert.ok(ranked.length <= 4)
  assert.ok(body(renderMemories(ranked)).length <= 700)

  const episodes = Array.from({ length: 5 }, (_, index) => memory(`给服务 ${index} 加索引，回表消失`, {
    tier: 'episodic', kind: 'task', occurredAt: Date.now(), outcome: 'done',
  }))
  const rankedEpisodes = rankEpisodes(episodes, '服务 加索引 回表')
  assert.ok(rankedEpisodes.length <= 2)
  assert.ok(body(renderEpisodes(rankedEpisodes)).length <= 450)
})

test('each layer is bounded separately', () => {
  const facts = Array.from({ length: MAX_MEMORIES + 5 }, (_, index) => memory(`事实 ${index}`, { score: 1 }))
  const episodes = Array.from({ length: MAX_EPISODIC + 5 }, (_, index) => memory(`经历 ${index}`, {
    tier: 'episodic', kind: 'task', score: 1, occurredAt: Date.now() - index * DAY,
  }))
  const trimmed = trimMemories([...facts, ...episodes])
  assert.equal(trimmed.filter(entry => tierOf(entry) === 'semantic').length, MAX_MEMORIES)
  assert.equal(trimmed.filter(entry => tierOf(entry) === 'episodic').length, MAX_EPISODIC)
  assert.ok(trimmed.some(entry => entry.text === '经历 0'), 'the newest experience survives')
  assert.ok(!trimmed.some(entry => entry.text === `经历 ${MAX_EPISODIC + 4}`), 'the oldest experience is dropped')
})

test('the extraction contract carries a tier and rejects an invalid outcome', () => {
  const parsed = parseMemories(JSON.stringify({ memories: [
    { tier: 'episodic', kind: 'task', text: '给订单查询加了索引，回表消失', outcome: 'done', score: 2, tags: ['订单'] },
    { tier: 'semantic', kind: 'project', text: '商城订单服务用 MySQL', score: 4, tags: [] },
  ] }))
  assert.equal(parsed.length, 2)
  assert.equal(parsed[0]?.tier, 'episodic')
  assert.equal(parsed[0]?.outcome, 'done')

  assert.deepEqual(parseMemories(JSON.stringify({ memories: [
    { tier: 'episodic', kind: 'task', text: '做了一半的迁移', outcome: 'maybe', score: 2, tags: [] },
  ] })), [], 'an unknown outcome invalidates the answer')

  const legacy = parseMemories(JSON.stringify({ memories: [
    { text: '服务部署在 /srv/app', kind: 'server', score: 4, tags: [] },
  ] }))
  assert.equal(legacy.length, 1)
  assert.equal(legacy[0]?.tier, undefined, 'an answer without a tier is still accepted')
})

test('decoded memories keep both layers inside their own bounds', () => {
  const stored = [
    ...Array.from({ length: 3 }, (_, index) => memory(`事实 ${index}`)),
    ...Array.from({ length: 2 }, (_, index) => memory(`经历 ${index}`, {
      tier: 'episodic', kind: 'task', occurredAt: Date.now(), outcome: 'pending',
    })),
  ]
  const decoded = decodeMemories(stored)
  assert.equal(decoded.length, 5)
  assert.equal(decoded.filter(entry => tierOf(entry) === 'episodic').length, 2)
})
