import { useCallback, useEffect, useState } from 'react'
import { api, count } from './api.ts'
import type { Live as State, LiveAlert, LiveAlertDetail, Meta, Phase, Sensitivity, Sources } from './api.ts'
import { Explained } from './Analyze.tsx'
import { LiveChart } from './charts.tsx'

const PHASE: Record<Phase, string> = {
  off: 'Not watching', preparing: 'Preparing models', learning: 'Learning normal traffic', watching: 'Watching',
  reconnecting: 'Reconnecting', finished: 'Replay finished', error: 'Stopped',
}
const SENSITIVITY: Record<Sensitivity, { text: string; about: string }> = {
  high: { text: 'High', about: 'Fastest, with the most false alarms.' },
  balanced: { text: 'Balanced', about: 'Needs three suspicious checks in a row.' },
  low: { text: 'Low', about: 'Fewest false alarms. Weak attacks can be missed.' },
}
const clock = (t: number) => {
  const d = new Date(t * 1000)
  const time = d.toLocaleTimeString()
  return d.toDateString() === new Date().toDateString() ? time : `${d.toLocaleDateString()} ${time}`
}
const lasted = (s: number) => (s < 1 ? 'under 1 s' : s < 90 ? `${Math.round(s)} s` : `${Math.round(s / 60)} min`)
export const running = (p?: Phase) => p === 'preparing' || p === 'learning' || p === 'watching' || p === 'reconnecting'
export const alertName = (a: LiveAlert, meta: Meta) => (a.share >= 0.5 && meta.attacks[a.type]) || 'Unusual traffic'

export function Live({ meta, live, onLive }: { meta: Meta; live: State; onLive: (s: State) => void }) {
  const [sources, setSources] = useState<Sources | null>(null)
  const [source, setSource] = useState(live.source ?? '')
  const [size, setSize] = useState(live.size ?? 2)
  const [sensitivity, setSensitivity] = useState<Sensitivity>(live.sensitivity ?? 'balanced')
  const [notify, setNotify] = useState(live.notify ?? true)
  const [speed, setSpeed] = useState(live.speed ?? 1)
  const [learn, setLearn] = useState(0)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const [picked, setPicked] = useState<string | null>(null)

  const scan = useCallback(() => {
    api.sources().then((s) => {
      setSources(s)
      setSource((cur) => ([...s.adapters, ...s.replays].some((x) => x.id === cur) ? cur : (s.adapters[0] ?? s.replays[0]).id))
      setError('')
    }).catch((e: Error) => setError(e.message))
  }, [])
  useEffect(scan, [scan, live.phase === 'watching'])

  const act = async (work: () => Promise<State>) => {
    setBusy(true)
    setError('')
    try { onLive(await work()) } catch (e) { setError((e as Error).message) } finally { setBusy(false) }
  }
  const active = running(live.phase)
  const adapter = source.startsWith('adapter:')
  const learned = sources?.learned?.source === source ? sources.learned : null
  const open = live.alerts.filter((a) => a.ended === null).length
  const shown = live.alerts.find((a) => a.id === picked) ?? live.alerts[0]
  const mine = live.started ? live.alerts.filter((a) => a.opened >= live.started!).length : 0
  const history = live.history ?? []
  const last = history[history.length - 1]
  const percent = Math.round((live.progress ?? 0) * 100)

  return (
    <div className="page">
      <aside className="side">
      <section className="card">
        <h2>Background monitor</h2>
        {active ? <>
          <p className="sub"><b>{live.title}</b><br />
            Last {live.size} s checked every {live.size! / 4} s. {SENSITIVITY[live.sensitivity!].text} sensitivity. Notifications {live.notify ? 'on' : 'off'}.</p>
          <p className="note">It keeps watching for as long as AnomalyNet is running. Stop it to change these settings.</p>
        </> : <>
        <p className="note">It keeps watching for as long as AnomalyNet is running, also while the window is minimized.</p>
        <label className="field"><span>Watch</span>
          <select value={source} disabled={!sources} onChange={(e) => { setSource(e.target.value); setLearn(0) }}>
            {sources && sources.adapters.length > 0 && (
              <optgroup label="This computer's network">
                {sources.adapters.map((a) => (
                  <option key={a.id} value={a.id}>{a.title}{a.address && ` (${a.address})`}{a.main ? ', in use' : a.connected ? '' : ', not connected'}</option>
                ))}
              </optgroup>
            )}
            <optgroup label="Replay an example in real time">
              {sources?.replays.map((r) => <option key={r.id} value={r.id}>{r.title}</option>)}
            </optgroup>
          </select>
        </label>
        {sources && !sources.npcap && (
          <div className="hint">
            To watch real traffic, Windows needs the free Npcap driver. Install it from{' '}
            <a href="https://npcap.com/#download" target="_blank" rel="noreferrer">npcap.com</a> with its default options, then{' '}
            <button type="button" className="link" onClick={scan}>check again</button>. Until then you can replay an example.
          </div>
        )}
        {sources?.npcap && sources.adapters.length === 0 && (
          <p className="hint">Npcap is installed but shows no adapters. If it was installed for administrators only, start AnomalyNet as administrator.</p>
        )}
        {adapter && (
          <label className="field"><span>Normal traffic of this network</span>
            <select value={learn} onChange={(e) => setLearn(Number(e.target.value))}>
              <option value={0}>{learned ? 'Use what was learned' : 'Do not learn, start now'}</option>
              <option value={5}>Learn for 5 minutes first</option>
              <option value={15}>Learn for 15 minutes first</option>
              <option value={60}>Learn for 1 hour first</option>
            </select>
            <small className="muted">
              {learned
                ? <>Learned {new Date(learned.when * 1000).toLocaleString()} from {count(learned.packets)} packets.{' '}
                  <button type="button" className="link" onClick={() => void api.forgetLearned().then(scan, (e: Error) => setError(e.message))}>Forget</button></>
                : 'Strongly recommended. Otherwise ordinary traffic of your network can look unusual. Learn only while nothing is wrong.'}
            </small>
          </label>
        )}
        {!adapter && (
          <label className="field"><span>Speed</span>
            <select value={speed} onChange={(e) => setSpeed(Number(e.target.value))}>
              <option value={1}>Real time</option>
              <option value={4}>4 times faster</option>
            </select>
          </label>
        )}
        <label className="field"><span>Window size</span>
          <select value={size} onChange={(e) => setSize(Number(e.target.value))}>
            {[1, 2, 5, 10].map((s) => <option key={s} value={s}>{s} {s === 1 ? 'second' : 'seconds'}</option>)}
          </select>
          <small className="muted">Checked every {size / 4} s.</small>
        </label>
        <label className="field"><span>Sensitivity</span>
          <select value={sensitivity} onChange={(e) => setSensitivity(e.target.value as Sensitivity)}>
            {Object.entries(SENSITIVITY).map(([k, v]) => <option key={k} value={k}>{v.text}</option>)}
          </select>
          <small className="muted">{SENSITIVITY[sensitivity].about}</small>
        </label>
        <label className="check"><input type="checkbox" checked={notify} onChange={(e) => setNotify(e.target.checked)} />Windows notification for each new alert</label>
        </>}
        {error && <p className="field-error" role="alert">{error}</p>}
        {active
          ? <button type="button" className="primary stop" disabled={busy} onClick={() => void act(api.liveStop)}>Stop</button>
          : <button type="button" className="primary" disabled={busy || !source}
              onClick={() => void act(() => api.liveStart({ source, size, sensitivity, learn: adapter ? learn : 0, notify, speed: adapter ? 1 : speed }))}>
              {learn && adapter ? 'Learn, then watch' : 'Start watching'}
            </button>}
      </section>
      <Inject meta={meta} live={live} onLive={onLive} onShow={setPicked} />
      </aside>

      <div className="stack">
        <ol className="stats" aria-label="Monitor status">
          <li className={live.phase === 'watching' ? 'ok' : ''}><b role="status">{live.phase === 'watching' && <i className="pulse" />}{PHASE[live.phase]}</b><span>{live.title ?? 'Choose a source and start'}</span></li>
          <li><b>{count(live.packets ?? 0)}</b><span>packets read</span></li>
          <li><b>{count(Math.round(last?.pps ?? 0))}</b><span>packets per second</span></li>
          <li><b>{count(live.checks ?? 0)}</b><span>windows checked</span></li>
          <li className={mine ? 'hit' : ''}><b>{count(mine)}</b><span>{mine === 1 ? 'alert' : 'alerts'} this session{open > 0 && `, ${open} going on`}</span></li>
        </ol>
        {live.message && <div className="error" role="alert"><span>{live.message}{live.phase === 'reconnecting' && ' Trying again every few seconds.'}</span></div>}
        {(live.dropped ?? 0) > 0 && <p className="note">{count(live.dropped!)} packets arrived faster than they could be read and were lost.</p>}

        <div className="board"><div className="stack">
        <section className="card">
          <h2>Anomaly score, live</h2>
          {live.phase === 'learning' || live.phase === 'preparing' ? (
            <div className="loading small"><i className="spin" /><b>{PHASE[live.phase]}</b>
              <span>{live.phase === 'learning' ? `${percent}% done. Use the network as usual.` : 'This takes a few seconds, or up to a minute with new settings.'}</span></div>
          ) : history.length ? <LiveChart checks={history} now={active ? live.now : last.t} line={live.line ?? 1} span={Math.max(60, Math.round(((live.size ?? 2) / 4 / (live.speed ?? 1)) * 240 / 60) * 60)} />
            : <p className="empty">{active ? 'Waiting for the first packets.' : 'Start watching to see every window scored as it happens.'}</p>}
        </section>

          <section className="card">
            <div className="head"><h2>Alerts</h2>
              {live.alerts.length > 0 && <button type="button" className="link" onClick={() => void act(async () => { await api.liveClear(); return api.live() })}>Clear list</button>}
            </div>
            {live.alerts.length === 0 ? <p className="empty">No alerts yet. They are kept here, also after a restart.</p> : (
              <div className="scroll">
                <table>
                  <thead><tr><th>Time</th><th>Looks like</th><th>Busiest target</th><th className="num">Score</th></tr></thead>
                  <tbody>
                    {live.alerts.map((a) => (
                      <tr key={a.id} className={a.id === shown?.id ? 'on' : 'row'} onClick={() => setPicked(a.id)}>
                        <td><button type="button" className="link" aria-pressed={a.id === shown?.id}>{clock(a.opened)}</button><br />
                          <small className="muted">{a.ended === null ? <span className="badge alert flush">Going on</span> : lasted(a.last - a.opened)}</small></td>
                        <td>{alertName(a, meta)}{(a.replay || a.simulated) && <><br /><small className="muted">{a.simulated ? 'simulated' : 'replay'}</small></>}</td>
                        <td className="addr">{a.target}</td>
                        <td className="num"><b>{a.score.toFixed(1)}</b></td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </section>
          </div>
          <AlertWhy alert={shown} meta={meta} />
        </div>
      </div>
    </div>
  )
}

const STRENGTH = [{ v: 0.3, text: 'Weak' }, { v: 0.6, text: 'Medium' }, { v: 0.95, text: 'Strong' }]

function Inject({ meta, live, onLive, onShow }: { meta: Meta; live: State; onLive: (s: State) => void; onShow: (id: string) => void }) {
  const [kind, setKind] = useState('port_scan')
  const [strength, setStrength] = useState(0.6)
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)
  const ready = live.phase === 'watching'
  const it = live.injection
  const going = !!it && it.ended === null
  // The monitor needs a full window after the last packet before "missed" is certain.
  const over = !!it && it.ended !== null && live.now - it.ended > (live.size ?? 2) + 1
  const send = async () => {
    setBusy(true)
    setError('')
    try { onLive(await api.liveInject(kind, strength)) } catch (e) { setError((e as Error).message) } finally { setBusy(false) }
  }
  return (
    <section className="card">
      <h2>Inject a simulated attack</h2>
      <p className="note">Mixes made-up packets into what the monitor reads, for about 9 seconds. Nothing is sent over the network.</p>
      <label className="field"><span>Attack</span>
        <select value={kind} onChange={(e) => setKind(e.target.value)}>
          {Object.entries(meta.simulated).map(([k, v]) => <option key={k} value={k}>{v}</option>)}
        </select>
      </label>
      <div className="field"><span>Strength</span>
        <div className="seg">
          {STRENGTH.map((s) => <button key={s.v} type="button" className={s.v === strength ? 'on' : ''} aria-pressed={s.v === strength} onClick={() => setStrength(s.v)}>{s.text}</button>)}
        </div>
      </div>
      <button type="button" className="primary" disabled={!ready || busy || going} onClick={() => void send()}>{going ? 'Injecting…' : 'Inject attack'}</button>
      {!ready && <p className="note">Start watching first.</p>}
      {error && <p className="field-error" role="alert">{error}</p>}
      {it && ready && (
        <p className="hint" role="status">
          <b>{meta.simulated[it.kind]}</b>, {count(it.packets)} packets.{' '}
          {it.found ? <>▲ Detected after {it.found.after.toFixed(1)} s. <button type="button" className="link" onClick={() => onShow(it.found!.id)}>Show alert</button></>
            : over ? 'Not detected: no new alert was raised. On a busy network it can disappear in the ordinary traffic.'
            : 'Waiting for the monitor to notice…'}
        </p>
      )}
    </section>
  )
}

function AlertWhy({ alert, meta }: { alert?: LiveAlert; meta: Meta }) {
  const [d, setD] = useState<LiveAlertDetail | null>(null)
  const id = alert?.id, score = alert?.score
  useEffect(() => {
    let current = true
    if (!id) { setD(null); return }
    api.liveAlert(id).then((x) => { if (current) setD(x) }).catch(() => { if (current) setD(null) })
    return () => { current = false }
  }, [id, score]) // a stronger window replaces the explanation
  if (!alert || !d || d.id !== id) return <section className="card"><h2>Why</h2><p className="empty">Choose an alert to see what caused it.</p></section>
  return (
    <div className="stack">
      <p className="hint">Strongest window of this alert, {d.window} s long. Busiest sender <b>{d.sender}</b>, busiest target <b>{d.target}</b>. On {d.source}.{d.simulated && ' Contains simulated packets.'}</p>
      <Explained d={{ ...d, guess: d.type, guess_p: d.share }} level="window" meta={meta} live />
    </div>
  )
}
