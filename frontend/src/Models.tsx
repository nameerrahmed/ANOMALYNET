import { useEffect, useState } from 'react'
import { count, pct, windowText } from './api.ts'
import type { CaptureInfo, Config, Meta, Report } from './api.ts'
import { SIZES } from './Analyze.tsx'
import { Bars, PrCurves } from './charts.tsx'

type Props = {
  meta: Meta; captures: CaptureInfo[]; config: Config; report: Report; training: boolean
  onTrain: (c: Config) => void; model: string; onModel: (m: string) => void
}

const SOURCE = { generated: 'generated', cic: 'CIC-IDS2017', both: 'generated and CIC-IDS2017' }

export function Models({ meta, captures, config, report, training, onTrain, model, onModel }: Props) {
  const [draft, setDraft] = useState(config)
  useEffect(() => setDraft(config), [config])
  const set = (patch: Partial<Config>) => setDraft((d) => ({ ...d, ...patch }))

  const feats = meta.features[draft.level]
  // An empty list means "all", which is how the server reads it too.
  const chosen = new Set(draft.features.length ? draft.features : feats.map((f) => f.key))
  const toggle = (keys: string[], on: boolean) => {
    const next = new Set(chosen)
    keys.forEach((k) => (on ? next.add(k) : next.delete(k)))
    if (next.size < 2) return
    set({ features: next.size === feats.length ? [] : [...next] })
  }
  const groups = [...new Set(feats.map((f) => f.group))]
  const uploads = captures.filter((c) => c.source === 'upload')
  const focus = report.results.find((r) => r.key === model) ?? report.results[0]
  const best = Math.max(...report.results.map((r) => r.f1))
  const attacks = Object.keys(focus.per_attack)
  const hidden = report.config.holdout
  const unit = report.level

  return (
    <div className="page">
      <form className="card setup" onSubmit={(e) => { e.preventDefault(); onTrain(draft) }}>
        <h2>Training setup</h2>
        <div className="field"><span>Predict on</span>
          <div className="seg">
            {(['packet', 'window'] as const).map((lv) => (
              <button key={lv} type="button" className={draft.level === lv ? 'on' : ''} aria-pressed={draft.level === lv}
                onClick={() => draft.level !== lv && set({ level: lv, features: [] })}>
                {lv === 'packet' ? 'Single packets' : 'Windows'}</button>
            ))}
          </div>
        </div>
        {draft.level === 'window' && (
          <label className="field"><span>Window size</span>
            <select value={`${draft.mode}:${draft.size}`} onChange={(e) => {
              const [mode, size] = e.target.value.split(':')
              set({ mode: mode as 'time' | 'count', size: Number(size) })
            }}>{SIZES.map((s) => <option key={s.text} value={`${s.mode}:${s.size}`}>{s.text}</option>)}</select>
          </label>
        )}
        <div className="pair">
          <label className="field"><span>Train on</span>
            <select value={draft.train_on} disabled={!meta.cic} onChange={(e) => set({ train_on: e.target.value as Config['train_on'], holdout: null })}>
              <option value="generated">Generated</option><option value="cic">CIC-IDS2017</option><option value="both">Both</option>
            </select>
          </label>
          <label className="field"><span>Test on</span>
            <select value={draft.test_on} disabled={!meta.cic} onChange={(e) => set({ test_on: e.target.value as Config['test_on'] })}>
              <option value="generated">Generated</option><option value="cic">CIC-IDS2017</option>
            </select>
          </label>
          <small>{meta.cic ? 'Different choices show how well a model carries over to another network.' : 'CIC-IDS2017 becomes available after its import. See the README.'}</small>
        </div>
        <label className="field"><span>False-alarm target</span>
          <select value={draft.fpr} onChange={(e) => set({ fpr: Number(e.target.value) })}>
            {[0.001, 0.005, 0.01, 0.02, 0.05].map((v) => <option key={v} value={v}>{pct(v, v < 0.01 ? 1 : 0)} of normal {draft.level}s</option>)}
          </select>
        </label>
        <label className="field"><span>Hide one attack from training</span>
          <select value={draft.holdout ?? ''} onChange={(e) => set({ holdout: e.target.value || null })}>
            <option value="">None hidden</option>
            {Object.entries(meta.attacks).filter(([k]) => draft.train_on === 'both' || k.startsWith('cic_') === (draft.train_on === 'cic')).map(([k, v]) => <option key={k} value={k}>{v}</option>)}
          </select>
          <small>Tests which models still catch an attack they were never shown.</small>
        </label>
        <label className="field"><span>Your normal traffic</span>
          <select value={draft.baseline ?? ''} onChange={(e) => set({ baseline: e.target.value || null })} disabled={!uploads.length}>
            <option value="">{uploads.length ? 'Generated traffic only' : 'Upload a capture first'}</option>
            {uploads.map((c) => <option key={c.id} value={c.id}>{c.title}</option>)}
          </select>
          <small>Add an attack-free capture of your own network to cut false alarms on it.</small>
        </label>
        <fieldset><legend>Models</legend>
          {meta.models.map((m) => (
            <label key={m.key} className="check" title={m.about}>
              <input type="checkbox" checked={draft.models.includes(m.key)}
                onChange={(e) => set({ models: meta.models.map((x) => x.key).filter((k) => (k === m.key ? e.target.checked : draft.models.includes(k))) })} />
              {m.label}<span className="muted">{{ supervised: 'needs labels', unsupervised: 'normal only', both: 'both' }[m.kind]}</span>
            </label>
          ))}
        </fieldset>
        <fieldset><legend>Features from the PCAP ({chosen.size} of {feats.length})</legend>
          {groups.map((g) => {
            const mine = feats.filter((f) => f.group === g)
            const on = mine.filter((f) => chosen.has(f.key)).length
            return (
              <details key={g}>
                <summary>{g}<span className="muted">{on} of {mine.length}</span></summary>
                <button type="button" className="link" onClick={() => toggle(mine.map((f) => f.key), on < mine.length)}>{on < mine.length ? 'Select all' : 'Clear all'}</button>
                {mine.map((f) => (
                  <label key={f.key} className="check" title={f.about}>
                    <input type="checkbox" checked={chosen.has(f.key)} onChange={(e) => toggle([f.key], e.target.checked)} />{f.label}
                  </label>
                ))}
              </details>
            )
          })}
        </fieldset>
        <button type="submit" className="primary" disabled={training || !draft.models.length}>{training ? 'Training…' : 'Train and compare'}</button>
      </form>

      <div className={training ? 'stack stale' : 'stack'} aria-busy={training}>
        <div className="board wide"><div className="stack">
        <section className="card">
          <h2>Model comparison</h2>
          <p className="sub">
            {unit === 'window' ? `Windows of ${windowText(report.config)}` : 'Single packets'}, {report.features.length} features.
            Trained on {SOURCE[report.config.train_on]}, tested on separate {SOURCE[report.config.test_on]} captures: {count(report.summary.test_rows)} {unit}s, {count(report.summary.test_attacks)} of them attacks.
          </p>
          <div className="scroll-x">
            <table>
              <thead><tr>
                <th>Model</th><th className="num" title="Of the alerts, how many were real">Precision</th>
                <th className="num" title="Of the attacks, how many were caught">Recall</th><th className="num" title="Balance of precision and recall">F1</th>
                <th className="num" title="Normal traffic wrongly flagged">False alarms</th><th className="num" title="Area under the precision-recall curve">PR-AUC</th>
                <th className="num">Training</th></tr></thead>
              <tbody>
                {report.results.map((r) => (
                  <tr key={r.key} className={r.key === focus.key ? 'on' : ''} onClick={() => onModel(r.key)}>
                    <td><button type="button" className="link" onClick={() => onModel(r.key)}>{r.label}</button>{r.f1 === best && <span className="badge">Best F1</span>}</td>
                    <td className="num">{pct(r.precision, 1)}</td><td className="num">{pct(r.recall, 1)}</td><td className="num"><b>{pct(r.f1, 1)}</b></td>
                    <td className="num">{pct(r.fpr, 1)}</td><td className="num">{r.pr_auc.toFixed(3)}</td>
                    <td className="num">{r.fit_ms < 1000 ? `${Math.round(r.fit_ms)} ms` : `${(r.fit_ms / 1000).toFixed(1)} s`}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <p className="note">The target of {pct(report.config.fpr, 1)} is set with normal traffic each model had not seen. The rate on new traffic will differ, as the table shows.</p>
        </section>

        <section className="card">
          <h2>Precision against recall</h2>
          <p className="sub">Closer to the top right is better. Each line shows what a model could do at every possible alert line. Blue is {focus.label}; click another name to compare it.</p>
          <PrCurves results={report.results} selected={focus.key} />
        </section>
          <section className="card">
            <h2>What {focus.label} relies on</h2>
            <p className="sub">Share of the total effect on attack scores</p>
            <Bars items={report.features.map((f, k) => ({ label: f.label, value: focus.importance[k], text: pct(focus.importance[k], 1) }))
              .sort((a, b) => b.value - a.value).slice(0, 10)} />
          </section>
        </div>
        <div className="stack">
        <section className="card">
          <h2>Attacks caught, by type</h2>
          {hidden && <p className="sub"><b>{meta.attacks[hidden]}</b> was hidden from training. Compare the supervised models with the ones that only learned normal traffic.</p>}
          <div className="scroll-x">
            <table className="heat">
              <thead><tr><th>Attack</th>{report.results.map((r) => <th key={r.key}>{r.label.replace('Autoencoder', 'Auto-encoder')}</th>)}</tr></thead>
              <tbody>
                {attacks.map((a) => (
                  <tr key={a}>
                    <th>{meta.attacks[a]}{a === hidden && <span className="badge">Hidden</span>}</th>
                    {report.results.map((r) => {
                      const { caught, total } = r.per_attack[a]
                      const v = caught / total
                      return <td key={r.key} className={v > 0.85 ? 'deep' : ''} style={{ '--v': v } as React.CSSProperties}
                        title={`${r.label}: ${count(caught)} of ${count(total)} ${unit}s caught`}>{pct(v)}</td>
                    })}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>

          <section className="card">
            <h2>{focus.label}: right and wrong</h2>
            <p className="sub">{meta.models.find((m) => m.key === focus.key)?.about}</p>
            <table className="confusion">
              <thead><tr><td /><th>Flagged</th><th>Not flagged</th></tr></thead>
              <tbody>
                <tr><th>Attack</th><td className="good"><b>{count(focus.tp)}</b>✓ caught</td><td className="bad"><b>{count(focus.fn)}</b>✕ missed</td></tr>
                <tr><th>Normal</th><td className="bad"><b>{count(focus.fp)}</b>✕ false alarms</td><td className="good"><b>{count(focus.tn)}</b>✓ left alone</td></tr>
              </tbody>
            </table>
          </section>
        </div></div>
      </div>
    </div>
  )
}
