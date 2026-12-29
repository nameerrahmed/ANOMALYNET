import { useEffect, useState } from 'react'
import { api, count, pct, withUnit } from './api.ts'
import type { Guide, GuideAttack, Level, Meta, Report } from './api.ts'
import { Bars } from './charts.tsx'

type Part = 'attacks' | 'features' | 'models'
const PARTS: [Part, string][] = [['attacks', 'Attacks'], ['features', 'Features'], ['models', 'Models']]
const LEARNS = {
  unsupervised: 'Learns from normal traffic only',
  supervised: 'Learns from normal traffic and labeled attacks',
  both: 'Joins models of both kinds',
}

export function Learn({ meta, report }: { meta: Meta; report: Report | null }) {
  const [part, setPart] = useState<Part>('attacks')
  const [guide, setGuide] = useState<Guide | null>(null)
  const [picked, setPicked] = useState('syn_flood')
  const [error, setError] = useState('')
  const [attempt, setAttempt] = useState(0)

  useEffect(() => {
    let current = true
    setError('')
    api.guide().then((g) => { if (current) setGuide(g) }).catch((e: Error) => { if (current) setError(e.message) })
    return () => { current = false }
  }, [attempt])

  const show = (key: string) => { setPicked(key); setPart('attacks'); window.scrollTo(0, 0) }

  return (
    <div className="stack learn">
      <section className="card">
        <h2>How the machine learning part works</h2>
        <ol className="steps">
          <li><b>Packets</b><span>Traffic is cut into windows of 2 seconds.</span></li>
          <li><b>Features</b><span>Each window becomes {meta.features.window.length} numbers, such as packets per second.</span></li>
          <li><b>Model</b><span>It compares these numbers with what it learned.</span></li>
          <li><b>Score</b><span>0 is typical traffic. Above 1 is an alert.</span></li>
        </ol>
        <div className="seg" role="group" aria-label="Topic">
          {PARTS.map(([key, label]) => (
            <button key={key} type="button" className={part === key ? 'on' : ''} aria-pressed={part === key} onClick={() => setPart(key)}>{label}</button>
          ))}
        </div>
      </section>

      {error && <div className="error" role="alert"><span>{error}</span><button type="button" onClick={() => setAttempt((n) => n + 1)}>Try again</button></div>}
      {part === 'models' ? <ModelCards meta={meta} />
        : !guide ? !error && <div className="loading"><i className="spin" /><b>Measuring what every attack changes</b><span>This compares attack traffic with normal traffic and can take a moment.</span></div>
          : part === 'attacks' ? <Attacks guide={guide} picked={picked} onPick={setPicked} report={report} />
            : <Features guide={guide} meta={meta} onPick={show} />}
    </div>
  )
}

function Attacks({ guide, picked, onPick, report }: { guide: Guide; picked: string; onPick: (key: string) => void; report: Report | null }) {
  const attack = guide.attacks.find((a) => a.key === picked) ?? guide.attacks[0]
  const groups: [string, GuideAttack[]][] = [
    ['Generated traffic', guide.attacks.filter((a) => a.source === 'generated')],
    ['CIC-IDS2017 dataset', guide.attacks.filter((a) => a.source === 'cic')],
  ]
  return (
    <div className="page">
      <div className="stack">
        {groups.filter(([, list]) => list.length).map(([title, list]) => (
          <section key={title} className="card">
            <h2>{title}</h2>
            <ul className="names">
              {list.map((a) => (
                <li key={a.key}><button type="button" className={a.key === attack.key ? 'on' : ''} aria-pressed={a.key === attack.key} onClick={() => onPick(a.key)}>{a.label}</button></li>
              ))}
            </ul>
          </section>
        ))}
      </div>
      <AttackCard guide={guide} attack={attack} report={report} />
    </div>
  )
}

function AttackCard({ guide, attack, report }: { guide: Guide; attack: GuideAttack; report: Report | null }) {
  const feature = (key: string) => guide.features.find((f) => f.key === key)!
  const strongest = Math.max(...attack.changes.map((c) => Math.abs(c.shift)), 1e-9)
  const results = report?.results.filter((r) => r.per_attack[attack.key]) ?? []
  return (
    <div className="stack">
      <section className="card">
        <h2 className="title">{attack.label}</h2>
        <h3>What it does</h3>
        <p className="prose">{attack.does}</p>
        <h3>How it shows in the features</h3>
        <p className="prose">{attack.shows}</p>
      </section>

      <section className="card">
        <h2>Features it changes</h2>
        {attack.changes.length === 0 ? (
          <p className="empty">{attack.windows === 0
            ? 'The training data has no clear window of this attack, so nothing could be measured.'
            : 'In a typical window of this attack, no single feature leaves its usual range, so it is hard to detect.'}</p>
        ) : (
          <>
            <div className="scroll-x">
              <table>
                <thead><tr><th>Feature</th><th className="num">Normal range</th><th className="num">During attack</th><th>Size of the change</th></tr></thead>
                <tbody>
                  {attack.changes.map((c) => {
                    const f = feature(c.key)
                    return (
                      <tr key={c.key}>
                        <td className="what"><b>{f.label}</b><small>{f.about}</small></td>
                        <td className="num muted">{withUnit(c.low, f.unit)} – {withUnit(c.high, f.unit)}</td>
                        <td className="num"><b>{c.shift > 0 ? '▲' : '▼'} {withUnit(c.during, f.unit)}</b></td>
                        <td><div className="effect"><i style={{ width: `${(Math.abs(c.shift) / strongest) * 100}%` }} /><em>{Math.abs(c.shift).toFixed(1)}</em></div></td>
                      </tr>
                    )
                  })}
                </tbody>
              </table>
            </div>
            <p className="note">
              Measured on {count(attack.windows)} windows of this attack in the training captures; “During attack” is the middle value. Size of the change: 0 is typical, and about 2.6 is as rare as the most extreme 0.5% of normal traffic.
              {attack.windows < 10 && ' With so few windows, these values are only a rough guide.'}
              {attack.source === 'cic' && ' Real traffic also changes for other reasons, so not every change has to come from the attack.'}
            </p>
          </>
        )}
      </section>

      {results.length > 0 && report && (
        <section className="card">
          <h2>How often each model catches it</h2>
          <p className="sub">Share of this attack’s {report.level}s that were flagged in the test captures, from the latest training{report.config.holdout === attack.key ? '. This attack was hidden from training' : ''}</p>
          <Bars items={results.map((r) => {
            const { caught, total } = r.per_attack[attack.key]
            return { label: r.label, value: caught / total, text: pct(caught / total), title: `${count(caught)} of ${count(total)}` }
          })} />
        </section>
      )}
    </div>
  )
}

function Features({ guide, meta, onPick }: { guide: Guide; meta: Meta; onPick: (key: string) => void }) {
  const [level, setLevel] = useState<Level>('window')
  const list = meta.features[level]
  const groups = [...new Set(list.map((f) => f.group))]
  const movers = (key: string) => guide.attacks.filter((a) => a.source === 'generated' && a.changes.some((c) => c.key === key))
  return (
    <section className="card">
      <div className="head">
        <h2>{level === 'window' ? 'The numbers that describe a window' : 'The numbers that describe a single packet'}</h2>
        <div className="seg" role="group" aria-label="Feature set">
          {(['window', 'packet'] as const).map((lv) => (
            <button key={lv} type="button" className={level === lv ? 'on' : ''} aria-pressed={level === lv} onClick={() => setLevel(lv)}>
              {lv === 'window' ? 'Windows' : 'Single packets'} ({meta.features[lv].length})</button>
          ))}
        </div>
      </div>
      <p className="sub">{level === 'window'
        ? 'A feature is one number that a model looks at. Choose an attack to see what else it changes.'
        : 'Used when “Predict on” is set to single packets. This finds packets that are odd by themselves, but not floods or repeated logins.'}</p>
      <div className="scroll-x">
        <table>
          <thead><tr><th>Feature</th><th>What it measures</th>{level === 'window' && <th>Changed by (generated attacks)</th>}</tr></thead>
          {groups.map((g) => (
            <tbody key={g}>
              <tr><th colSpan={3} scope="rowgroup" className="group">{g}</th></tr>
              {list.filter((f) => f.group === g).map((f) => (
                <tr key={f.key}>
                  <td><b>{f.label}</b></td><td>{f.about}</td>
                  {level === 'window' && <td><div className="chips">
                    {movers(f.key).map((a) => <button key={a.key} type="button" className="chip" onClick={() => onPick(a.key)}>{a.label}</button>)}
                    {movers(f.key).length === 0 && <span className="muted">None clearly</span>}
                  </div></td>}
                </tr>
              ))}
            </tbody>
          ))}
        </table>
      </div>
    </section>
  )
}

function ModelCards({ meta }: { meta: Meta }) {
  return (
    <section className="card">
      <h2>The models</h2>
      <p className="sub">Models that learn from normal traffic only can also notice attacks nobody has labeled. Models that learn from labeled attacks are weaker on types they were never shown. See “Train and compare” for their results.</p>
      <div className="scroll-x">
        <table>
          <thead><tr><th>Model</th><th>How it decides</th><th>Training</th></tr></thead>
          <tbody>{meta.models.map((m) => <tr key={m.key}><td><b>{m.label}</b></td><td>{m.about}</td><td className="muted">{LEARNS[m.kind]}</td></tr>)}</tbody>
        </table>
      </div>
    </section>
  )
}
