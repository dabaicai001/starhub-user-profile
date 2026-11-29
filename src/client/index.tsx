import type { Context } from '@deepseek-ai/cordis'
import type {} from '@deepseek-ai/dsh-client-locale/client'
import type { ConfigForm } from '@deepseek-ai/dsh-client-ui-settings/client'
import type {} from '@deepseek-ai/dsh-client-ui-renderer/client'
import { useEffect, useId, useMemo, useRef, useState, useSyncExternalStore } from 'react'
import { decodeProfile, DIMENSIONS, manualChange, MAX_TRAIT_LENGTH, NAMESPACE, renderProfile, saveTrait } from '../profile.ts'
import type { Dimension, Profile, Trait } from '../profile.ts'
import { messages } from './messages.ts'
import style from './settings.module.css'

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
  const draftInput = useRef<HTMLInputElement>(null)
  const draftOpen = draft !== undefined
  useEffect(() => { if (draftOpen) draftInput.current?.focus() }, [draftOpen])

  if (snapshot.status !== 'ready') return <p role="status">{snapshot.status === 'loading' ? copy.loading : copy.unavailable}</p>
  if (!profile) return <p role="alert">{copy.invalid}</p>
  const disabled = saving || !snapshot.writable
  const preview = renderProfile(profile)
  const visibleTraits = profile.traits.filter(trait => filter === 'all' || trait.dimension === filter)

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
