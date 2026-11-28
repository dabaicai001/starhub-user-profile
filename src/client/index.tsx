import type { Context } from '@deepseek-ai/cordis'
import type { ConfigForm } from '@deepseek-ai/dsh-client-ui-settings/client'
import type {} from '@deepseek-ai/dsh-client-ui-renderer/client'
import { useId, useMemo, useState, useSyncExternalStore } from 'react'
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

function Settings({ form, language }: SettingsProps) {
  const copy = messages(language)
  const id = useId()
  const snapshot = useSyncExternalStore(listener => form.subscribe(listener), () => form.getSnapshot())
  const profile = useMemo(() => decodeProfile(snapshot.value?.document), [snapshot.value?.document])
  const [draft, setDraft] = useState<Draft>()
  const [saving, setSaving] = useState(false)
  const [error, setError] = useState('')
  const [notice, setNotice] = useState('')
  const [confirmClear, setConfirmClear] = useState(false)

  if (snapshot.status !== 'ready') return <p role="status">{snapshot.status === 'loading' ? copy.loading : copy.unavailable}</p>
  if (!profile) return <p role="alert">{copy.invalid}</p>
  const disabled = saving || !snapshot.writable
  const preview = renderProfile(profile)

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
    <h2>{copy.title}</h2>
    <div className={style.controls}>
      <label><input type="checkbox" checked={profile.enabled} disabled={disabled}
        onChange={event => void write(manualChange(profile, { enabled: event.target.checked }))} /> {copy.enable}</label>
      <label><input type="checkbox" checked={profile.autoLearn} disabled={disabled}
        onChange={event => void write(manualChange(profile, { autoLearn: event.target.checked }))} /> {copy.learn}</label>
      <p className={style.muted}>{copy.learnHint} {copy.historyHint}</p>
      <label><input type="checkbox" checked={profile.sshSummary} disabled={disabled}
        onChange={event => void write(manualChange(profile, { sshSummary: event.target.checked }))} /> {copy.sshSummary}</label>
      <p className={style.muted}>{copy.sshHint}</p>
      {!snapshot.writable && <p className={style.muted}>{copy.readOnly}</p>}
    </div>

    <div className={style.status}>
      {error && <p role="alert" className={style.error}>{error}</p>}
      {notice && <p role="status">{notice}</p>}
    </div>

    <button type="button" disabled={disabled} onClick={() => setDraft({ dimension: DIMENSIONS[0], text: '' })}>{copy.add}</button>
    {draft && <form className={style.editor} onSubmit={event => {
      event.preventDefault()
      const original = draft.original
      if (original && JSON.stringify(profile.traits.find(trait => trait.id === original.id)) !== JSON.stringify(original)) {
        setError(copy.conflict)
        return
      }
      void write(saveTrait(profile, draft, original)).then(ok => { if (ok) setDraft(undefined) })
    }}>
      <label htmlFor={`${id}-dimension`}>{copy.dimension}</label>
      <select id={`${id}-dimension`} value={draft.dimension} disabled={disabled} onChange={event => {
        const dimension = DIMENSIONS.find(value => value === event.target.value)
        if (dimension) setDraft({ ...draft, dimension })
      }}>{DIMENSIONS.map(dimension => <option key={dimension} value={dimension}>{copy.dimensions[dimension]}</option>)}</select>
      <label htmlFor={`${id}-text`}>{copy.description}</label>
      <input id={`${id}-text`} value={draft.text} disabled={disabled} required maxLength={MAX_TRAIT_LENGTH}
        onChange={event => setDraft({ ...draft, text: event.target.value })} />
      <div className={style.actions}>
        <button type="submit" disabled={disabled}>{copy.save}</button>
        <button type="button" onClick={() => setDraft(undefined)}>{copy.cancel}</button>
      </div>
    </form>}

    {DIMENSIONS.map(dimension => {
      const traits = profile.traits.filter(trait => trait.dimension === dimension)
        .sort((a, b) => a.status.localeCompare(b.status) || b.updatedAt - a.updatedAt)
      return <section className={style.dimension} key={dimension}>
        <h3>{copy.dimensions[dimension]}</h3>
        {traits.length === 0 ? <p className={style.muted}>{copy.empty}</p> : <ul className={style.traits}>
          {traits.map(trait => <li key={trait.id}>
            <p>{trait.text}</p>
            <small className={style.muted}>
              {[copy.sources[trait.source], new Date(trait.updatedAt).toLocaleString(language),
                trait.status === 'candidate' && copy.candidate, trait.locked && copy.locked].filter(Boolean).join(' · ')}
            </small>
            <div className={style.actions}>
              <button type="button" disabled={disabled} onClick={() => setDraft({ dimension, text: trait.text, original: trait })}>{copy.edit}</button>
              {trait.status === 'candidate' ? <button type="button" disabled={disabled}
                onClick={() => void write(saveTrait(profile, trait, trait))}>{copy.approve}</button>
                : <button type="button" disabled={disabled} onClick={() => void write(manualChange(profile, {
                  traits: profile.traits.map(item => item.id === trait.id ? { ...item, locked: !item.locked, updatedAt: Date.now() } : item),
                }))}>{trait.locked ? copy.unlock : copy.lock}</button>}
              <button type="button" disabled={disabled} onClick={() => void write(manualChange(profile, {
                traits: profile.traits.filter(item => item.id !== trait.id && item.target !== trait.id),
              }))}>{copy.remove}</button>
            </div>
          </li>)}
        </ul>}
      </section>
    })}

    <details className={style.dimension}>
      <summary>{copy.preview}</summary>
      <pre>{preview || copy.previewEmpty}</pre>
    </details>
    <div className={style.actions}>
      {confirmClear ? <>
        <span>{copy.clearConfirm}</span>
        <button type="button" disabled={disabled} onClick={() => void write(manualChange(profile, { traits: [] })).then(ok => {
          if (ok) { setDraft(undefined); setConfirmClear(false) }
        })}>{copy.clear}</button>
        <button type="button" onClick={() => setConfirmClear(false)}>{copy.cancel}</button>
      </> : <button type="button" disabled={disabled} onClick={() => setConfirmClear(true)}>{copy.clear}</button>}
    </div>
  </div>
}

export const inject = ['slots', 'configForms']

/** Mount the profile form in the standard DSH Settings navigation. */
export function apply(ctx: Context): void {
  const language = document.documentElement.lang || navigator.language
  const form = ctx.configForms.get<{ document: string }>(NAMESPACE)
  ctx.slots.inject('settings.section', () => ctx.slots.register({
    name: 'settings.section', id: NAMESPACE, order: 35, label: messages(language).title,
  }, () => <Settings form={form} language={language} />))
}
