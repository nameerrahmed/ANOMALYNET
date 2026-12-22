import { useEffect, useRef, useState } from 'react'
import { api, count, pct, windowText, withUnit } from './api.ts'
import type { Analysis, CaptureInfo, Config, Detail, Level, Meta, Report, SecondOpinion } from './api.ts'
import { Bars, Timeline } from './charts.tsx'

type Props = {
  meta: Meta; captures: CaptureInfo[]; captureId: string
  onCapture: (id: string) => void; onUpload: (c: CaptureInfo) => void; onRemove: (id: string) => void
  config: Config; report: Report; training: boolean; onTrain: (c: Config) => void
  model: string; onModel: (m: string) => void
}

const SIZES: { text: string; mode: 'time' | 'count'; size: number }[] = [
  { text: '1 second', mode: 'time', size: 1 },
  { text: '2 seconds', mode: 'time', size: 2 },
  { text: '5 seconds', mode: 'time', size: 5 },
  { text: '10 seconds', mode: 'time', size: 10 },
  { text: '50 packets', mode: 'count', size: 50 },
  { text: '100 packets', mode: 'count', size: 100 },
  { text: '250 packets', mode: 'count', size: 250 },
]
export { SIZES }
const KIND = {
  unsupervised: 'learned normal traffic only',
  supervised: 'learned from labeled attacks',
  both: 'normal traffic and labeled attacks',
}

export function Analyze(p: Props) {
  const { meta, captures, captureId, config, report, model } = p
  const capture = captures.find((c) => c.id === captureId) ?? captures[0]
  const [loaded, setLoaded] = useState<{ key: string; data: Analysis } | null>(null)
  const [selected, setSelected] = useState<number | null>(null)
  const [error, setError] = useState('')
  const [all, setAll] = useState(false)
  const id = capture.id
  // Results only count for the exact capture, training run and model they were made with.
  const key = `${id}/${report.id}/${model}`
  const analysis = loaded?.key === key ? loaded.data : null

  useEffect(() => {
    let live = true
    setError('')
    setSelected(null)
    api.analyze(id, report.id, model).then((a) => {
      if (!live) return
      setLoaded({ key, data: a })
      const top = a.rows.filter((r) => r.flagged).sort((x, y) => y.score - x.score)[0]
      setSelected(top?.i ?? null)
    }).catch((e: Error) => { if (live) setError(e.message) })
    return () => { live = false }
  }, [id, report.id, model, key])

  const unit = report.level === 'window' ? 'window' : 'packet'
  const rows = analysis ? [...analysis.rows].filter((r) => all || r.flagged)
    .sort(all ? (a, b) => a.i - b.i : (a, b) => b.score - a.score).slice(0, 500) : []
  const modelInfo = meta.models.find((m) => m.key === model)!

  return (
    <div className="page">
      <aside className="side">
        <Upload limit={meta.limits.upload_mb} onDone={p.onUpload} />
        <h2>Captures</h2>
        <ul className="captures">
          {captures.map((c) => (
            <li key={c.id}>
              <button type="button" className={c.id === id ? 'on' : ''} aria-pressed={c.id === id} onClick={() => p.onCapture(c.id)}>
                <b>{c.title}</b><span>{c.about}</span>
              </button>
              <div className="under"><small>{count(c.packets)} packets, {Math.round(c.duration)} s</small>
                {c.source === 'demo' && <a href={`/api/captures/${c.id}/file`} download>Download PCAP</a>}
                {c.source === 'upload' && <button type="button" className="link" onClick={() => p.onRemove(c.id)}>Remove</button>}
              </div>
            </li>
          ))}
        </ul>
        <p className="note">The example captures are generated, so the true attacks are known.</p>
      </aside>

      <div className="stack">
        <div className="topline">
        <section className="card controls" aria-label="Detection settings">
          <div className="field"><span>Predict on</span>
            <div className="seg">
              {(['packet', 'window'] as const).map((lv) => (
                <button key={lv} type="button" className={config.level === lv ? 'on' : ''} aria-pressed={config.level === lv}
                  onClick={() => config.level !== lv && p.onTrain({ ...config, level: lv, features: [] })}>
                  {lv === 'packet' ? 'Single packets' : 'Windows'}
                </button>
              ))}
            </div>
          </div>
          {config.level === 'window' && (
            <label className="field"><span>Window size</span>
              <select value={`${config.mode}:${config.size}`} onChange={(e) => {
                const [mode, size] = e.target.value.split(':')
                p.onTrain({ ...config, mode: mode as 'time' | 'count', size: Number(size) })
              }}>
                {SIZES.map((s) => <option key={s.text} value={`${s.mode}:${s.size}`}>{s.text}</option>)}
              </select>
            </label>
          )}
          <label className="field"><span>Model</span>
            <select value={model} onChange={(e) => p.onModel(e.target.value)}>
              {report.results.map((r) => <option key={r.key} value={r.key}>{r.label}</option>)}
            </select>
          </label>
          {p.training && <span className="busy" role="status"><i className="spin" />Training models</span>}
        </section>

        <ol className="pipeline" aria-label="How this capture was processed">
          <li><b>{count(capture.packets)}</b><span>packets read</span></li>
          <li><b>{analysis ? count(analysis.total) : '…'}</b><span>{unit === 'window' ? `windows of ${windowText(report.config)}` : 'packets scored one by one'}</span></li>
          <li><b>{report.features.length}</b><span>features per {unit}</span></li>
          <li><b>{modelInfo.label}</b><span>{KIND[modelInfo.kind]}</span></li>
          <li className={analysis?.flagged ? 'hit' : ''}><b>{analysis ? count(analysis.flagged) : '…'}</b><span>{analysis?.flagged === 1 ? 'alert' : 'alerts'}</span></li>
        </ol>
        </div>

        {(capture.truncated || capture.skipped > 0) && (
          <p className="note">
            {capture.truncated && `Only the first ${count(capture.packets)} packets could be used. `}
            {capture.skipped > 0 && `${count(capture.skipped)} packets that are not IP or ARP were skipped.`}
          </p>
        )}
        {error && <div className="error" role="alert"><span>{error}</span>{error.includes('too short') && config.level === 'window'
          ? <button type="button" onClick={() => p.onTrain({ ...config, level: 'packet', features: [] })}>Use single packets</button>
          : <button type="button" onClick={() => p.onTrain(config)}>Train again</button>}</div>}

        {analysis && (
          <div className="board"><div className="stack">
            <section className="card">
              <h2>Anomaly score over time</h2>
              <Timeline rows={analysis.rows} level={report.level} selected={selected} onSelect={setSelected} attacks={meta.attacks} />
              {analysis.shown < analysis.total && (
                <p className="note">Showing {count(analysis.shown)} of {count(analysis.total)} {unit}s: the strongest alerts and an even sample of the rest.</p>
              )}
              {analysis.truth && (
                <p className="truth">
                  Checked against the known answers: <b>{count(analysis.truth.caught)} of {count(analysis.truth.attacks)}</b> attack {unit}s caught, <b>{count(analysis.truth.false_alarms)}</b> false {analysis.truth.false_alarms === 1 ? 'alarm' : 'alarms'}.
                </p>
              )}
              {capture.source === 'upload' && !report.config.baseline && analysis.flagged / analysis.total > 0.2 && (
                <p className="hint">
                  Many alerts? The models learned from generated traffic, and your network may simply look different.
                  Upload a capture of your network while it is healthy, then choose it as “Your normal traffic” under Train and compare.
                </p>
              )}
            </section>

              <section className="card">
                <div className="head"><h2>{all ? `All ${unit}s` : 'Alerts'}</h2>
                  {analysis.flagged > 0 && <a className="aside" href={api.csv(id, report.id, model)} download>Export CSV</a>}
                  <label className="check"><input type="checkbox" checked={all} onChange={(e) => setAll(e.target.checked)} />Include normal</label>
                </div>
                {rows.length === 0 ? <p className="empty">No {unit} crossed the alert line.</p> : (
                  <div className="scroll">
                    <table>
                      <thead><tr><th>Time</th><th className="num">Score</th>{unit === 'window' && <th>Looks like</th>}{analysis.truth && <th>Actually</th>}</tr></thead>
                      <tbody>
                        {rows.map((r) => (
                          <tr key={r.i} className={r.i === selected ? 'on' : ''} onClick={() => setSelected(r.i)}>
                            <td><button type="button" className="link" onClick={() => setSelected(r.i)}>{r.flagged ? '▲ ' : ''}{r.start.toFixed(unit === 'window' ? 1 : 3)} s</button></td>
                            <td className="num">{r.score.toFixed(2)}</td>
                            {unit === 'window' && <td>{r.guess ? meta.attacks[r.guess] : ''}</td>}
                            {analysis.truth && <td>{r.label === '' ? 'Borderline' : meta.attacks[r.label ?? ''] ?? 'Normal'}</td>}
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                )}
              </section>
              </div>
              <Why capture={id} report={report} model={model} index={selected} meta={meta} />
          </div>
        )}
        {!analysis && !error && <div className="loading"><i className="spin" /><b>Scoring the capture</b></div>}
      </div>
    </div>
  )
}

function Why({ capture, report, model, index, meta }: {
  capture: string; report: Report; model: string; index: number | null; meta: Meta
}) {
  const [d, setD] = useState<Detail | null>(null)
  const [error, setError] = useState('')
  useEffect(() => {
    let live = true
    setError('')
    if (index === null) { setD(null); return }
    api.detail(capture, report.id, model, index)
      .then((x) => { if (live) setD(x) })
      .catch((e: Error) => { if (live) { setD(null); setError(e.message) } })
    return () => { live = false }
  }, [capture, report.id, model, index])

  if (error) return <section className="card"><h2>Why</h2><p className="empty">{error}</p></section>
  if (index === null || !d) return <section className="card"><h2>Why</h2><p className="empty">Choose a {report.level} to see what drove its score.</p></section>
  return (
    <div className="stack">
      <Explained d={d} level={report.level} meta={meta} />
      {meta.bert && <SecondOpinionCard key={`${capture}/${report.id}/${index}`} unit={report.level} ask={() => api.secondOpinion(capture, report.id, model, index)} />}
    </div>
  )
}

function SecondOpinionCard({ unit, ask }: { unit: Level; ask: () => Promise<SecondOpinion> }) {
  const [answer, setAnswer] = useState<SecondOpinion | null>(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const go = async () => {
    setBusy(true)
    setError('')
    try { setAnswer(await ask()) } catch (e) { setError((e as Error).message) } finally { setBusy(false) }
  }
  return (
    <section className="card">
      <div className="head"><h2>Second opinion: pretrained BERT</h2>
        <button type="button" className="secondary" disabled={busy} onClick={() => void go()}>{busy ? 'Reading packets…' : answer ? 'Ask again' : `Ask about this ${unit}`}</button>
      </div>
      <p className="note">A Hugging Face model that reads the bytes of single TCP packets with data. It learned from other networks, and in our test it recognized none of the generated attacks, so do not rely on it alone.</p>
      {error && <p className="field-error" role="alert">{error}</p>}
      {answer && (answer.asked === 0
        ? <p role="status">It cannot judge this {unit}: there are no TCP packets with data in it.</p>
        : <div role="status"><p className="sub">{answer.asked} of {count(answer.usable)} suitable packets read:</p>
            <Bars items={answer.labels.map((l) => ({ label: l.label, value: l.count, text: String(l.count) }))} /></div>)}
    </section>
  )
}

export function Explained({ d, level, meta, live }: {
  d: Pick<Detail, 'score' | 'guess' | 'guess_p' | 'features' | 'packets' | 'packet_total'>; level: Level; meta: Meta; live?: boolean
}) {
  const [marked, setMarked] = useState(false)
  const alert = d.score > 1
  const drivers = d.features.filter((f) => f.effect > 0.01).slice(0, 6)
  const max = Math.max(...drivers.map((f) => f.effect), 1e-9)
  const packets = marked ? d.packets.filter((x) => x.notes.length) : d.packets
  const notes = new Map<string, number>()
  d.packets.forEach((x) => x.notes.forEach((n) => notes.set(n, (notes.get(n) ?? 0) + 1)))

  return (
    <section className="card why">
      <div className="head">
        <h2>{alert ? 'Why this is an alert' : 'What shaped this score'}</h2>
        <span className={alert ? 'badge alert' : 'badge'}>{alert ? '▲ Alert' : 'Normal'}, {d.score.toFixed(2)}</span>
      </div>
      {alert && d.guess && <p className="guess">Looks like <b>{meta.attacks[d.guess]}</b> <span className="muted">({pct(d.guess_p)} of the type classifier’s votes)</span></p>}
      {drivers.length === 0 ? <p className="empty">No single feature stands out: changing any one of them back to normal barely moves the score.</p> : (
        <table className="drivers">
          <thead><tr><th>Feature</th><th className="num">Here</th><th className="num">Usual range</th><th>Effect on score</th></tr></thead>
          <tbody>
            {drivers.map((f) => (
              <tr key={f.key} title={f.about}>
                <td>{f.label}</td>
                <td className="num"><b>{withUnit(f.value, f.unit)}</b></td>
                <td className="num muted">{withUnit(f.low, f.unit)} – {withUnit(f.high, f.unit)}</td>
                <td><div className="effect"><i style={{ width: `${(f.effect / max) * 100}%` }} /><em>+{f.effect.toFixed(2)}</em></div></td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
      <p className="note">Effect: how much this feature adds to the score, measured by swapping it with its typical value.</p>

      <div className="head">
        <h3>{level === 'window' ? 'Packets in this window' : 'This packet and its neighbours'}</h3>
        {notes.size > 0 && <label className="check"><input type="checkbox" checked={marked} onChange={(e) => setMarked(e.target.checked)} />Only marked</label>}
      </div>
      {notes.size > 0 && <p className="chips">{[...notes].map(([n, k]) => <span key={n} className="mark">{n}: {k}</span>)}</p>}
      <div className="scroll packets">
        <table>
          <thead><tr><th className="num">No.</th><th className="num">Time</th><th>From</th><th>To</th><th>Type</th><th className="num">Bytes</th><th>Notes</th></tr></thead>
          <tbody>
            {packets.map((x, k) => (
              <tr key={k} className={level === 'packet' && x.focus ? 'on' : ''}>
                <td className="num">{x.frame || 'sim'}</td><td className="num">{x.t.toFixed(3)}</td>
                <td>{x.src}{x.sport ? `:${x.sport}` : ''}</td><td>{x.dst}{x.dport ? `:${x.dport}` : ''}</td>
                <td>{x.proto} <span className="muted">{x.flags}</span></td><td className="num">{count(x.length)}</td>
                <td>{x.notes.map((n) => <span key={n} className="mark">{n}</span>)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {d.packet_total > d.packets.length && <p className="note">First {d.packets.length} of {count(d.packet_total)} packets.{!live && ' Use the frame number to find the rest in Wireshark.'}</p>}
    </section>
  )
}

function Upload({ limit, onDone }: { limit: number; onDone: (c: CaptureInfo) => void }) {
  const input = useRef<HTMLInputElement>(null)
  const [busy, setBusy] = useState(false)
  const [over, setOver] = useState(false)
  const [error, setError] = useState('')
  const send = async (file?: File) => {
    if (!file || busy) return
    if (file.size > limit * 2 ** 20) { setError(`The file is larger than ${limit} MB. Export a shorter part from Wireshark.`); return }
    setBusy(true)
    setError('')
    try { onDone(await api.upload(file)) } catch (e) { setError((e as Error).message) } finally {
      setBusy(false)
      if (input.current) input.current.value = ''
    }
  }
  return (
    <div className={over ? 'drop over' : 'drop'}
      onDragOver={(e) => { e.preventDefault(); setOver(true) }} onDragLeave={() => setOver(false)}
      onDrop={(e) => { e.preventDefault(); setOver(false); void send(e.dataTransfer.files[0]) }}>
      <button type="button" className="primary" disabled={busy} onClick={() => input.current?.click()}>
        {busy ? 'Reading packets…' : 'Upload PCAP'}
      </button>
      <span>or drop a .pcap or .pcapng file here, up to {limit} MB</span>
      <input ref={input} type="file" accept=".pcap,.pcapng,.cap" hidden onChange={(e) => void send(e.target.files?.[0])} />
      {error && <p className="field-error" role="alert">{error}</p>}
    </div>
  )
}
