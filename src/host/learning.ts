import { createHash } from 'node:crypto'
import { z } from 'zod'
import type { UserMessage } from '@deepseek-ai/dsh-session'
import { DIMENSIONS, MAX_CANDIDATES, MAX_TRAITS, normalizeTrait, roomForTraits, traitText } from '../profile.ts'
import type { Profile, Trait } from '../profile.ts'

const explicitCue = /以后|今后|从现在起|从今天起|请记住|记住|我的偏好|我的习惯|我(?:更喜欢|偏好|习惯|通常|平时|一直|总是|一般)|默认|每次|一直用|统一|一律|都(?:用|按|走)|别用|不要用|不要再(?:用|加|写|提)|不用再|用中文|用英文|中文回答|英文回答|说中文|称呼|叫我|\b(?:going forward|from now on|remember that|always|by default|i prefer|i like|i usually|never use|don't use|call me)\b/i
const temporaryCue = /这次|这回|这一轮|仅此一次|\b(?:this time|just this once|for this reply|for now)\b/i
const behaviorCue = /先(?:给|看|说|列|讲|检查|讨论)|结论(?:先行|放前)|先给结论|直接给结论|简短|详细|简洁|说重点|给个例子|给.*?示例|回滚|跑.*?测试|运行.*?验证|先说.*?原因|不用解释|不要解释|别(?:再)?解释|少废话|别废话|分点|列点|用表格|加注释|不要客套|别客套|\b(?:concisely|briefly|examples? first|show .*examples?|test before|prefer|start with|lead with|explain .*why)\b/i
const secret = /-----BEGIN [A-Z ]+PRIVATE KEY-----|\b(?:sk-[\w-]{12,}|gh[pousr]_[\w]{12,}|github_pat_[\w_]{12,}|AKIA[A-Z0-9]{16})\b|\bauthorization\s*:\s*bearer\b|(?:api[ _-]?key|pass(?:word|phrase)|access[ _-]?token|token|密钥|密码)\s*[:=：]|\b\w+:\/\/[^\s/@]+:[^\s/@]+@/i

export function hasSecret(text: string): boolean { return secret.test(text) }

export interface Signal {
  text: string
  explicit: boolean
  session: string
}

/** Exclude quotes, code, attachments, and probable credentials before auxiliary calls. */
export function authoredLines(message: UserMessage): string[] {
  return authorLines(message, 300, 12_000)
}

/** Prose lines of a message that match the given limits, or nothing when it is too long. */
function authorLines(message: UserMessage, maxLine: number, maxTotal: number): string[] {
  if (message.source.kind !== 'user') return []
  const content = message.content.filter(block => block.type === 'text').map(block => block.text).join('\n')
  if (content.length > maxTotal) return []
  const lines: string[] = []
  let fence: string | undefined
  for (const line of content.split(/\r?\n/u)) {
    const marker = /^ {0,3}(`{3,}|~{3,})(.*)$/u.exec(line)
    if (fence !== undefined) {
      if (marker?.[1]?.startsWith(fence) && marker[2]?.trim() === '') fence = undefined
      continue
    }
    if (marker?.[1]) { fence = marker[1]; continue }
    if (/^\s*>|^ {4}|^\t/u.test(line) || secret.test(line)) continue
    const text = line.replace(/`+[^`]*`+|!?\[[^\]]*\]\([^)]*\)|<[^>]*>/gu, '').trim()
    if (text && text.length <= maxLine) lines.push(text)
  }
  return lines
}

const BOOTSTRAP_TEXT_LIMIT = 3_000
const HISTORY_TEXT_LIMIT = 1_200
const BOOTSTRAP_LIMIT = 6

function collectText(lines: readonly string[], limit: number): string {
  const kept: string[] = []
  let length = 0
  for (const line of lines) {
    if (length + line.length > limit) break
    kept.push(line)
    length += line.length + 1
  }
  return kept.join('\n').trim()
}

/**
 * Broader first-message excerpt for the one-shot profile initialization.
 * Unlike preference learning it keeps any authored prose, still without quotes,
 * code, attachments, or credential candidates.
 */
export function bootstrapText(message: UserMessage): string {
  return collectText(authorLines(message, 800, 20_000), BOOTSTRAP_TEXT_LIMIT)
}

/**
 * Authored prose of one historical user message, bounded per message so a long
 * pasted request cannot crowd out the rest of the corpus.
 */
export function historyText(message: UserMessage): string {
  return collectText(authorLines(message, 600, 20_000), HISTORY_TEXT_LIMIT)
}

/** Collect the first conversation message as the source of basic user information. */
export function collectBootstrap(message: UserMessage, sessionId: string): Signal | undefined {
  const text = bootstrapText(message)
  if (text.length < 20) return undefined
  return {
    text,
    explicit: false,
    session: createHash('sha256').update(sessionId).digest('hex'),
  }
}

/** Keep only short, authored preference signals from a live user input. */
export function collectMessage(message: UserMessage, sessionId: string): Signal | undefined {
  const lines = authoredLines(message).filter(text => (explicitCue.test(text) || behaviorCue.test(text)) &&
    (!temporaryCue.test(text) || explicitCue.test(text))).slice(0, 3)
  if (lines.length === 0) return undefined
  return {
    text: lines.join('\n'),
    explicit: lines.some(line => explicitCue.test(line)),
    session: createHash('sha256').update(sessionId).digest('hex'),
  }
}

const proposal = z.strictObject({
  id: z.uuid().optional(),
  dimension: z.enum(DIMENSIONS),
  text: traitText,
  evidence: z.number().int().min(0),
  kind: z.enum(['explicit', 'observed']),
})
const proposals = z.strictObject({ traits: z.array(proposal).max(12) })
export type Proposal = z.infer<typeof proposal>

/** Decode the auxiliary response before it can affect the document. */
export function parseProposals(output: string): Proposal[] {
  if (output.length > 10_000) return []
  try {
    const raw = output.trim().replace(/^```(?:json)?\s*([\s\S]*?)\s*```$/iu, '$1')
    return proposals.safeParse(JSON.parse(raw)).data?.traits ?? []
  } catch {
    return []
  }
}

/** Apply additive, bounded updates. An inferred change needs two distinct sessions. */
/**
 * Apply additive, bounded updates.
 *
 * Promotion follows Letta rather than a strict cross-session rule: an explicit
 * statement from the model takes effect immediately, and an observed candidate
 * is confirmed when the same observation appears again - in another session, or
 * twice in one conversation (`hits`). Matching stays exact on purpose: merging
 * merely similar texts would quietly turn two different preferences into one.
 */
export function mergeProposals(profile: Profile, updates: readonly Proposal[], signals: readonly Signal[]): Profile {
  let traits = profile.traits
  for (const update of updates) {
    const evidence = signals[update.evidence]
    const normalized = normalizeTrait(update.text)
    if (!evidence || !normalized || secret.test(update.text)) continue

    const same = traits.find(trait => trait.dimension === update.dimension && normalizeTrait(trait.text) === normalized)
    const previous = traits.find(trait => trait.id === update.id)
    if (update.id !== undefined && previous?.dimension !== update.dimension) continue
    const candidate = same?.status === 'candidate' ? same : undefined
    const target = candidate?.target ?? (previous?.status === 'active' ? previous.id : previous?.target)
    const active = traits.find(trait => trait.id === target && trait.status === 'active')
    if (same?.status === 'active' || active?.locked || candidate?.locked) continue

    // The model decides what is explicit; the cue regex only decides whether the
    // turn is worth a learning call at all.
    const explicit = update.kind === 'explicit'
    // A rephrasing confirms a candidate across sessions; within one session only
    // the exact same observation counts twice, so two different things said in
    // the same conversation are not merged into one another.
    const exact = candidate !== undefined && normalizeTrait(candidate.text) === normalized
    const hits = candidate === undefined ? 1 : (candidate.hits ?? 1) +
      (candidate.evidenceSession === evidence.session && exact ? 1 : 0)
    const corroborated = candidate !== undefined &&
      (candidate.evidenceSession !== evidence.session || (exact && hits >= 2))
    if (!explicit && !corroborated && candidate !== undefined) {
      // Keep the evidence count so a second observation can promote it later.
      traits = traits.map(trait => trait.id === candidate.id ? { ...trait, hits, updatedAt: Date.now() } : trait)
      continue
    }
    const change = explicit || corroborated
    const replacement: Trait = {
      id: (change ? active?.id : undefined) ?? candidate?.id ?? crypto.randomUUID(),
      dimension: update.dimension,
      text: update.text,
      source: explicit ? 'explicit' : 'observed',
      status: change ? 'active' : 'candidate',
      locked: false,
      updatedAt: Date.now(),
      ...(!change ? { evidenceSession: evidence.session, hits, ...(active ? { target: active.id } : {}) } : {}),
    }
    const remaining = traits.filter(trait => trait.id !== replacement.id && trait.id !== candidate?.id &&
      !(change && active && trait.target === active.id))
    const room = roomForTraits(change ? remaining : evictCandidates(remaining))
    if (room) traits = [...room, replacement]
  }
  return traits === profile.traits ? profile : { ...profile, traits }
}

/** Bound the unconfirmed pool so it cannot crowd out entries that are injected. */
function evictCandidates(traits: readonly Trait[]): Trait[] {
  const candidates = traits.filter(trait => trait.status === 'candidate' && !trait.locked)
    .sort((left, right) => left.updatedAt - right.updatedAt)
  const excess = candidates.length - (MAX_CANDIDATES - 1)
  if (excess <= 0) return [...traits]
  const dropped = new Set(candidates.slice(0, excess).map(trait => trait.id))
  return traits.filter(trait => !dropped.has(trait.id))
}

/**
 * Apply the one-shot initialization of an empty profile. Basic information drawn
 * from the first conversation takes effect immediately; later learning still
 * needs an explicit statement or corroboration across sessions.
 */
export function mergeBootstrap(profile: Profile, updates: readonly Proposal[]): Profile {
  if (profile.traits.length > 0) return profile
  let traits = profile.traits
  for (const update of updates.slice(0, BOOTSTRAP_LIMIT)) {
    if (update.evidence !== 0 || traits.length >= MAX_TRAITS) continue
    const normalized = normalizeTrait(update.text)
    if (!normalized || secret.test(update.text)) continue
    if (traits.some(trait => trait.dimension === update.dimension && normalizeTrait(trait.text) === normalized)) continue
    traits = [...traits, {
      id: crypto.randomUUID(),
      dimension: update.dimension,
      text: update.text,
      source: 'observed',
      status: 'active',
      locked: false,
      updatedAt: Date.now(),
    }]
  }
  return traits === profile.traits ? profile : { ...profile, traits }
}

/**
 * Add traits summarized from the user's own conversation history. The user asked
 * for this explicitly, so new entries take effect immediately; existing entries
 * are never rewritten and already covered traits are skipped.
 */
export function mergeHistoryTraits(profile: Profile, updates: readonly Proposal[]): Profile {
  let traits = profile.traits
  for (const update of updates) {
    if (update.evidence !== 0) continue
    const normalized = normalizeTrait(update.text)
    if (!normalized || secret.test(update.text)) continue
    if (traits.some(trait => normalizeTrait(trait.text) === normalized)) continue
    const room = roomForTraits(traits)
    if (!room) continue
    traits = [...room, {
      id: crypto.randomUUID(),
      dimension: update.dimension,
      text: update.text,
      source: 'observed',
      status: 'active',
      locked: false,
      updatedAt: Date.now(),
    }]
  }
  return traits === profile.traits ? profile : { ...profile, traits }
}
