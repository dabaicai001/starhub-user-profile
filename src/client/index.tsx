import type { Context } from '@deepseek-ai/cordis'
import type {} from '@deepseek-ai/dsh-client-locale/client'
import type { ConfigForm } from '@deepseek-ai/dsh-client-ui-settings/client'
import type {} from '@deepseek-ai/dsh-client-ui-renderer/client'
import { useCallback, useEffect, useId, useMemo, useRef, useState, useSyncExternalStore } from 'react'
import { decodeProfile, DIMENSIONS, manualChange, MAX_TRAIT_LENGTH, NAMESPACE, renderProfile, saveTrait } from '../profile.ts'
import type { Dimension, Profile, Trait } from '../profile.ts'
import {
  manualMemory, MAX_EPISODIC, MAX_MEMORIES, MEMORY_COMPACT_TO, MEMORY_KINDS, MEMORY_TIERS, tierOf,
} from '../memory.ts'
import type { MemoryKind, MemoryTier } from '../memory.ts'
import type { HistoryStatus } from '../host/history.ts'
import { messages } from './messages.ts'
import style from './settings.module.css'

const HISTORY_URL = '/starhub-user-profile/history'
const LEARNING_URL = '/starhub-user-profile/learning'
const COMPACT_URL = '/starhub-user-profile/compact'
/** Long memory stores render in pages so opening Settings stays responsive. */
const MEMORY_PAGE = 40

interface LearningStatus {
  state: 'idle' | 'running' | 'done' | 'skipped' | 'failed'
  at: number
  added: number
  reason?: string
  memories?: number
}

interface Draft {
  dimension: Dimension
  text: string
  original?: Trait
}

interface SettingsProps {
  form: ConfigForm<{ document: string }>
  language: string
}

interface ToggleRowProps {
  title: string
  description: string
  checked: boolean
  disabled: boolean
  onChange: (checked: boolean) => void
}

function ToggleRow({ title, description, checked, disabled, onChange }: ToggleRowProps) {
  const id = useId()
  return <label className={style.toggleRow}>
    <span className={style.toggleCopy}>
      <span id={`${id}-label`} className={style.toggleTitle}>{title}</span>
      <span id={`${id}-hint`} className={style.muted}>{description}</span>
    </span>
    <span className={style.switch}>
      <input type="checkbox" role="switch" aria-labelledby={`${id}-label`} aria-describedby={`${id}-hint`}
        checked={checked} disabled={disabled} onChange={event => onChange(event.currentTarget.checked)} />
      <span className={style.track} aria-hidden="true" />
    </span>
  </label>
}

type Copy = ReturnType<typeof messages>

function historyProgress(copy: Copy, job: HistoryStatus): string {
  return job.phase === 'summarizing'
    ? copy.historySummarizing(job.processed, job.total)
    : copy.historyCollecting(job.processed, job.total)
}

function historyResult(copy: Copy, job: HistoryStatus): string {
  if (job.note === 'no-sessions') return copy.historyNoSessions
  if (job.note === 'partial') return copy.historyPartial(job.sessions, job.learned, job.failed ?? 0)
  if (job.error === 'model-unavailable') return copy.historyModel
  if (job.error === 'llm-failed') return copy.historyModelFailed
  if (job.state === 'failed') return copy.historyFailed
  if (job.state === 'cancelled') return copy.historyCancelled
  return copy.historyDone(job.sessions, job.learned)
}

function Settings({ form, language }: SettingsProps) {
  const copy = messages(language)
  const id = useId()
  const snapshot = useSyncExternalStore(listener => form.subscribe(listener), () => form.getSnapshot())
  const profile = useMemo(() => decodeProfile(snapshot.value?.document), [snapshot.value?.document])
  const [draft, setDraft] = useState<Draft>()
  const [filter, setFilter] = useState<Dimension | 'all'>('all')
  const [saving, setSaving] = useState(false)
  const [error, setError] = useState('')
  const [notice, setNotice] = useState('')
  const [confirmClear, setConfirmClear] = useState(false)
  const [job, setJob] = useState<HistoryStatus>()
  const [starting, setStarting] = useState(false)
  const [historyUnavailable, setHistoryUnavailable] = useState(false)
  const [learning, setLearning] = useState<LearningStatus>()
  const [memoryQuery, setMemoryQuery] = useState('')
  const [memoryTier, setMemoryTier] = useState<MemoryTier | 'all'>('all')
  const [memoryLimit, setMemoryLimit] = useState(MEMORY_PAGE)
  const [memoryDraft, setMemoryDraft] = useState<{ text: string; kind: MemoryKind }>()
  const draftInput = useRef<HTMLInputElement>(null)
  const draftOpen = draft !== undefined
  useEffect(() => { if (draftOpen) draftInput.current?.focus() }, [draftOpen])

  const readLearning = useCallback(async () => {
    try {
      const response = await fetch(LEARNING_URL, { credentials: 'same-origin', cache: 'no-store' })
      if (response.ok) setLearning(await response.json() as LearningStatus)
    } catch { /* the status line is optional */ }
  }, [])
  useEffect(() => { void readLearning() }, [readLearning])
  useEffect(() => {
    const timer = setInterval(() => { void readLearning() }, 5_000)
    return () => clearInterval(timer)
  }, [readLearning])

  const readJob = useCallback(async () => {
    try {
      const response = await fetch(HISTORY_URL, { credentials: 'same-origin', cache: 'no-store' })
      if (!response.ok) throw new Error(`HTTP ${response.status}`)
      setJob(await response.json() as HistoryStatus)
      setHistoryUnavailable(false)
    } catch {
      setHistoryUnavailable(true)
    }
  }, [])

  useEffect(() => { void readJob() }, [readJob])
  useEffect(() => { setMemoryLimit(MEMORY_PAGE) }, [memoryQuery, memoryTier])
  const running = job?.state === 'running'
  useEffect(() => {
    if (!running) return
    const timer = setInterval(() => { void readJob() }, 800)
    return () => clearInterval(timer)
  }, [running, readJob])

  if (snapshot.status !== 'ready') return <p role="status">{snapshot.status === 'loading' ? copy.loading : copy.unavailable}</p>
  if (!profile) return <p role="alert">{copy.invalid}</p>
  const disabled = saving || !snapshot.writable
  const preview = renderProfile(profile)
  const visibleTraits = profile.traits.filter(trait => filter === 'all' || trait.dimension === filter)
  const percent = job && job.total > 0 ? Math.min(100, Math.round(job.processed / job.total * 100)) : 0
  const memories = profile.memories ?? []
  const semanticCount = memories.filter(memory => tierOf(memory) === 'semantic').length
  const episodicCount = memories.filter(memory => tierOf(memory) === 'episodic').length
  const compacting = learning?.state === 'running' && learning.reason === 'compact'
  const normalizedQuery = memoryQuery.trim().toLowerCase()
  const visibleMemories = memories
    .filter(memory => memoryTier === 'all' || tierOf(memory) === memoryTier)
    .filter(memory => normalizedQuery === '' ||
      `${memory.text} ${memory.project ?? ''} ${memory.tags.join(' ')}`.toLowerCase().includes(normalizedQuery))
  const shownMemories = visibleMemories.slice(0, memoryLimit)
  const learningText = learning === undefined || learning.state === 'idle'
    ? copy.learningIdle
    : learning.state === 'running'
      ? compacting ? copy.compacting : copy.learningRunning
      : learning.state === 'done'
        // The background tidy-up reports itself through `reason`, so a pass that
        // only compacted memories does not read as "added 0 memories".
        ? `${copy.learningDone(learning.added)}${learning.reason === undefined ? '' : ` · ${learning.reason}`}`
        : learning.state === 'skipped'
          ? copy.learningSkipped(learning.reason ?? 'disabled')
          : copy.learningFailed(learning.reason ?? 'unknown')

  async function postHistory(action: 'start' | 'cancel'): Promise<void> {
    try {
      await fetch(HISTORY_URL, {
        method: 'POST',
        credentials: 'same-origin',
        headers: { 'content-type': 'application/json' },
        body: JSON.stringify({ action }),
      })
      await readJob()
    } catch {
      setHistoryUnavailable(true)
    }
  }

  async function startHistory(): Promise<void> {
    setStarting(true)
    try {
      await postHistory('start')
    } finally {
      setStarting(false)
    }
  }

  async function write(next: Profile | undefined): Promise<boolean> {
    setNotice('')
    if (!next) { setError(copy.validation); return false }
    setError('')
    setSaving(true)
    try {
      const accepted = await form.mutate([{ op: 'set', path: ['document'], value: JSON.stringify(next) }], snapshot.revision)
      if (!accepted) { setError(copy.conflict); return false }
      setNotice(copy.saved)
      return true
    } catch {
      setError(copy.failed)
      return false
    } finally {
      setSaving(false)
    }
  }

  async function compactMemories(): Promise<void> {
    setNotice('')
    setError('')
    try {
      const response = await fetch(COMPACT_URL, { method: 'POST', credentials: 'same-origin' })
      if (!response.ok) { setError(copy.compactFailed); return }
      const result = await response.json() as { started?: boolean }
      setNotice(result.started === true ? copy.compactStarted : copy.compactNothing)
      await readLearning()
    } catch {
      setError(copy.compactFailed)
    }
  }

  return <div className={style.page}>
    <header className={style.heading}>
      <h2>{copy.title}</h2>
      <p className={style.muted}>{copy.intro}</p>
    </header>

    <section className={style.controls} aria-label={copy.preferences}>
      <ToggleRow title={copy.enable} description={copy.historyHint} checked={profile.enabled} disabled={disabled}
        onChange={enabled => void write(manualChange(profile, { enabled }))} />
      <ToggleRow title={copy.learn} description={copy.learnHint} checked={profile.autoLearn} disabled={disabled}
        onChange={autoLearn => void write(manualChange(profile, { autoLearn }))} />
      <ToggleRow title={copy.sshSummary} description={copy.sshHint} checked={profile.sshSummary} disabled={disabled}
        onChange={sshSummary => void write(manualChange(profile, { sshSummary }))} />
    </section>
    {!snapshot.writable && <p className={style.muted}>{copy.readOnly}</p>}

    <section className={style.history} aria-labelledby={`${id}-history`}>
      <header className={style.historyHeader}>
        <h3 id={`${id}-history`}>{copy.historyTitle}</h3>
        <p className={style.muted}>{copy.historyIntro}</p>
      </header>
      {job?.state === 'running' ? (
        <div className={style.historyRunning}>
          <div className={style.progress} role="progressbar" aria-valuemin={0} aria-valuemax={Math.max(job.total, 1)}
            aria-valuenow={job.processed} aria-label={copy.historyTitle}>
            <span className={style.progressFill} style={{ width: `${percent}%` }} />
          </div>
          <div className={style.historyMeta}>
            <span role="status">{historyProgress(copy, job)}</span>
            <span className={style.muted}>{copy.historyLearned(job.learned)}</span>
          </div>
          <div className={style.actions}>
            <button type="button" className={style.button} onClick={() => void postHistory('cancel')}>{copy.historyCancel}</button>
          </div>
        </div>
      ) : (
        <div className={style.historyActions}>
          <button type="button" className={`${style.button} ${style.primary}`} disabled={disabled || starting}
            onClick={() => void startHistory()}>{starting ? copy.historyStarting : copy.historyStart}</button>
          {historyUnavailable
            ? <p className={style.muted}>{copy.historyUnavailable}</p>
            : job && job.state !== 'idle'
              ? <p className={job.state === 'failed' ? style.error : style.notice} role="status">{historyResult(copy, job)}</p>
              : null}
        </div>
      )}
    </section>

    <section className={style.traitSection} aria-labelledby={`${id}-traits`}>
      <header className={style.traitHeader}>
        <h3 id={`${id}-traits`}>{copy.traits}</h3>
        <button type="button" className={`${style.button} ${style.primary}`} disabled={disabled || draftOpen}
          onClick={() => setDraft({ dimension: filter === 'all' ? DIMENSIONS[0] : filter, text: '' })}>
          <span aria-hidden="true" className={style.plus}>+</span>{copy.add}
        </button>
      </header>
      <div className={style.filters} role="group" aria-label={copy.dimension}>
        <button type="button" aria-pressed={filter === 'all'} onClick={() => setFilter('all')}>{copy.all}</button>
        {DIMENSIONS.map(dimension => <button key={dimension} type="button" aria-pressed={filter === dimension}
          onClick={() => setFilter(dimension)}>{copy.dimensions[dimension]}</button>)}
      </div>
      {error && <p role="alert" className={style.error}>{error}</p>}
      {draft && <form className={style.editor} onSubmit={event => {
        event.preventDefault()
        const original = draft.original
        if (original && JSON.stringify(profile.traits.find(trait => trait.id === original.id)) !== JSON.stringify(original)) {
          setError(copy.conflict)
          return
        }
        void write(saveTrait(profile, draft, original)).then(ok => {
          if (!ok) return
          if (filter !== 'all') setFilter(draft.dimension)
          setDraft(undefined)
        })
      }}>
        <h4>{draft.original ? copy.editTrait : copy.add}</h4>
        <div className={style.fields}>
          <label>{copy.dimension}
            <select value={draft.dimension} disabled={disabled} onChange={event => {
              const dimension = DIMENSIONS.find(value => value === event.target.value)
              if (dimension) setDraft({ ...draft, dimension })
            }}>{DIMENSIONS.map(dimension => <option key={dimension} value={dimension}>{copy.dimensions[dimension]}</option>)}</select>
          </label>
          <label>{copy.description}
            <input ref={draftInput} value={draft.text} disabled={disabled} required maxLength={MAX_TRAIT_LENGTH}
              onChange={event => setDraft({ ...draft, text: event.target.value })} />
          </label>
        </div>
        <div className={`${style.actions} ${style.editorActions}`}>
          <button type="button" className={style.button} disabled={saving} onClick={() => setDraft(undefined)}>{copy.cancel}</button>
          <button type="submit" className={`${style.button} ${style.primary}`} disabled={disabled}>{copy.save}</button>
        </div>
      </form>}

      {!draftOpen && visibleTraits.length === 0 && <div className={style.emptyState}>
        {filter === 'all' ? <><p>{copy.empty}</p><p className={style.muted}>{copy.emptyHint}</p></> : <p>{copy.filteredEmpty}</p>}
      </div>}
      {DIMENSIONS.map(dimension => {
        const traits = visibleTraits.filter(trait => trait.dimension === dimension)
          .sort((a, b) => a.status.localeCompare(b.status) || b.updatedAt - a.updatedAt)
        if (traits.length === 0) return null
        return <section className={style.dimension} key={dimension}>
          <h4>{copy.dimensions[dimension]}</h4>
          <ul className={style.traits}>
            {traits.map(trait => <li key={trait.id}>
              <div className={style.traitBody}>
                <p>{trait.text}</p>
                <div className={style.traitMeta}>
                  <small>{copy.sources[trait.source]} · {new Date(trait.updatedAt).toLocaleString(language)}</small>
                  {trait.status === 'candidate' && <span className={`${style.badge} ${style.candidate}`}>{copy.candidate}</span>}
                  {trait.locked && <span className={style.badge}>{copy.locked}</span>}
                </div>
              </div>
              <div className={style.actions}>
                <button type="button" className={style.subtle} disabled={disabled || draftOpen}
                  onClick={() => setDraft({ dimension, text: trait.text, original: trait })}>{copy.edit}</button>
                {trait.status === 'candidate' ? <button type="button" className={`${style.subtle} ${style.emphasis}`} disabled={disabled}
                  onClick={() => void write(saveTrait(profile, trait, trait))}>{copy.approve}</button>
                  : <button type="button" className={style.subtle} disabled={disabled} onClick={() => void write(manualChange(profile, {
                    traits: profile.traits.map(item => item.id === trait.id ? { ...item, locked: !item.locked, updatedAt: Date.now() } : item),
                  }))}>{trait.locked ? copy.unlock : copy.lock}</button>}
                <button type="button" className={`${style.subtle} ${style.danger}`} disabled={disabled} onClick={() => void write(manualChange(profile, {
                  traits: profile.traits.filter(item => item.id !== trait.id && item.target !== trait.id),
                }))}>{copy.remove}</button>
              </div>
            </li>)}
          </ul>
        </section>
      })}
    </section>

    <section className={style.traitSection} aria-labelledby={`${id}-memory`}>
      <header className={style.traitHeader}>
        <h3 id={`${id}-memory`}>{copy.memoryTitle}</h3>
        <button type="button" className={`${style.button} ${style.primary}`} disabled={disabled || memoryDraft !== undefined}
          onClick={() => setMemoryDraft({ text: '', kind: 'fact' })}>
          <span aria-hidden="true" className={style.plus}>+</span>{copy.memoryAdd}
        </button>
      </header>
      <p className={style.muted}>{copy.memoryIntro}</p>
      <div className={style.historyMeta}>
        <span role="status">{copy.learningTitle}: {learningText}</span>
        <span className={style.muted}>{copy.memoryCapacity(semanticCount, MAX_MEMORIES, episodicCount, MAX_EPISODIC)}</span>
      </div>
      {semanticCount > MEMORY_COMPACT_TO && <div className={style.historyActions}>
        <button type="button" className={style.button} disabled={disabled || compacting}
          onClick={() => void compactMemories()}>
          {compacting ? copy.compacting : copy.compactStart}
        </button>
      </div>}
      <div className={style.fields}>
        <label>{copy.memorySearch}
          <input value={memoryQuery} disabled={disabled}
            onChange={event => setMemoryQuery(event.currentTarget.value)} />
        </label>
      </div>
      <div className={style.filters} role="group" aria-label={copy.memoryTitle}>
        <button type="button" aria-pressed={memoryTier === 'all'} onClick={() => setMemoryTier('all')}>{copy.all}</button>
        {MEMORY_TIERS.map(tier => <button key={tier} type="button" aria-pressed={memoryTier === tier}
          onClick={() => setMemoryTier(tier)}>{copy.memoryTier[tier]}</button>)}
      </div>
      <p className={style.muted}>{copy.memoryTierHint}</p>
      {memoryDraft && <form className={style.editor} onSubmit={event => {
        event.preventDefault()
        const text = memoryDraft.text.trim()
        if (text === '') { setError(copy.validation); return }
        void write(manualChange(profile, { memories: [...memories, manualMemory(text, memoryDraft.kind)] })).then(ok => {
          if (!ok) return
          setMemoryDraft(undefined)
          void readLearning()
        })
      }}>
        <h4>{copy.memoryAdd}</h4>
        <div className={style.fields}>
          <label>{copy.dimension}
            <select value={memoryDraft.kind} disabled={disabled} onChange={event => {
              const kind = MEMORY_KINDS.find(value => value === event.target.value)
              if (kind) setMemoryDraft({ ...memoryDraft, kind })
            }}>{MEMORY_KINDS.map(kind =>
              <option key={kind} value={kind}>{copy.memoryKind[kind]}</option>)}</select>
          </label>
          <label>{copy.description}
            <input value={memoryDraft.text} disabled={disabled} required maxLength={240}
              onChange={event => setMemoryDraft({ ...memoryDraft, text: event.currentTarget.value })} />
          </label>
        </div>
        <p className={style.muted}>{copy.memoryManualHint} {copy.memoryTierHint}</p>
        <div className={`${style.actions} ${style.editorActions}`}>
          <button type="button" className={style.button} disabled={saving} onClick={() => setMemoryDraft(undefined)}>{copy.cancel}</button>
          <button type="submit" className={`${style.button} ${style.primary}`} disabled={disabled}>{copy.save}</button>
        </div>
      </form>}
      {visibleMemories.length === 0
        ? <div className={style.emptyState}>
          <p>{copy.memoryEmpty}</p>
          <p className={style.muted}>{copy.memoryEmptyHint}</p>
        </div>
        : <ul className={style.traits}>
          {shownMemories.map(memory => <li key={memory.id}>
            <div className={style.traitBody}>
              <p>{memory.text}</p>
              <div className={style.traitMeta}>
                <small>
                  <span className={`${style.badge}${tierOf(memory) === 'episodic' ? ` ${style.candidate}` : ''}`}>
                    {copy.memoryTier[tierOf(memory)]}
                  </span>
                  {memory.project === undefined ? copy.memoryGlobal : `${copy.memoryProject}: ${memory.project}`} ·{' '}
                  {copy.memoryKind[memory.kind]} · {copy.sources[memory.source]} · {new Date(memory.occurredAt ?? memory.updatedAt).toLocaleString(language)}
                  {tierOf(memory) === 'episodic' ? ` · ${copy.memoryOutcome[memory.outcome ?? 'pending']}` : ''}
                  {memory.pinned === true ? ` · ${copy.memoryPinned}` : ''}
                </small>
              </div>
            </div>
            <div className={style.actions}>
              <button type="button" className={style.subtle} disabled={disabled}
                onClick={() => void write(manualChange(profile, {
                  memories: memories.map(item => item.id === memory.id ? { ...item, pinned: !memory.pinned } : item),
                }))}>{memory.pinned ? copy.memoryUnpin : copy.memoryPin}</button>
              <button type="button" className={`${style.subtle} ${style.danger}`} disabled={disabled}
                onClick={() => void write(manualChange(profile, {
                  memories: memories.filter(item => item.id !== memory.id),
                }))}>{copy.memoryDelete}</button>
            </div>
          </li>)}
        </ul>}
      {visibleMemories.length > memoryLimit && <div className={style.historyActions}>
        <button type="button" className={style.button} onClick={() => setMemoryLimit(limit => limit + MEMORY_PAGE)}>
          {copy.memoryShowMore(visibleMemories.length - memoryLimit)}
        </button>
      </div>}
    </section>

    <details className={style.preview}>
      <summary>{copy.preview}</summary>
      <pre>{preview || copy.previewEmpty}</pre>
    </details>
    <footer className={style.footer}>
      <p role="status" className={style.notice}>{notice}</p>
      <div className={confirmClear ? style.confirm : style.actions}>
        {confirmClear ? <>
          <p className={style.muted}>{copy.clearConfirm}</p>
          <div className={style.actions}>
            <button type="button" className={style.button} disabled={saving} onClick={() => setConfirmClear(false)}>{copy.cancel}</button>
            <button type="button" className={`${style.button} ${style.danger}`} disabled={disabled}
              onClick={() => void write(manualChange(profile, { traits: [] })).then(ok => {
                if (ok) { setDraft(undefined); setConfirmClear(false) }
              })}>{copy.clear}</button>
          </div>
        </> : <button type="button" className={`${style.subtle} ${style.danger}`} disabled={disabled}
          onClick={() => setConfirmClear(true)}>{copy.clear}</button>}
      </div>
    </footer>
  </div>
}

export const inject = ['slots', 'configForms', 'locale']

/** Mount the profile form in the standard DSH Settings navigation. */
export function apply(ctx: Context): void {
  const form = ctx.configForms.get<{ document: string }>(NAMESPACE)
  ctx.slots.inject('settings.section', () => {
    function register() {
      const language = ctx.locale.getSnapshot().active
      return ctx.slots.register({
        name: 'settings.section', id: NAMESPACE, order: 35, label: messages(language).title,
      }, () => <Settings form={form} language={language} />)
    }
    let dispose = register()
    const stop = ctx.on('locale/change', () => {
      dispose()
      dispose = register()
    })
    return () => { stop(); dispose() }
  })
}
