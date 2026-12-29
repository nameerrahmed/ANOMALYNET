import { useCallback, useEffect, useRef, useState } from 'react'
import { api } from './api.ts'
import type { CaptureInfo, Config, Live as LiveState, Meta, Report } from './api.ts'
import { Analyze } from './Analyze.tsx'
import { Learn } from './Learn.tsx'
import { Live, running } from './Live.tsx'
import { Models } from './Models.tsx'

type Tab = 'live' | 'analyze' | 'models' | 'learn'

const START: Config = {
  level: 'window', mode: 'time', size: 2, features: [],
  models: ['iforest', 'lof', 'ocsvm', 'zscore', 'autoenc', 'vae', 'svdd', 'rf', 'logreg', 'mlp', 'combined'],
  holdout: null, fpr: 0.01, baseline: null, train_on: 'generated', test_on: 'generated',
}

export default function App() {
  const [tab, setTab] = useState<Tab>(location.hash === '#models' ? 'models' : location.hash === '#live' ? 'live' : location.hash === '#learn' ? 'learn' : 'analyze')
  const [live, setLive] = useState<LiveState | null>(null)
  const [meta, setMeta] = useState<Meta | null>(null)
  const [captures, setCaptures] = useState<CaptureInfo[]>([])
  const [captureId, setCaptureId] = useState('demo-mixed')
  const [config, setConfig] = useState<Config>(START)
  const [report, setReport] = useState<Report | null>(null)
  const [model, setModel] = useState('combined')
  const [training, setTraining] = useState(true)
  const [error, setError] = useState('')
  const latest = useRef(0)

  const train = useCallback(async (next: Config) => {
    const run = ++latest.current
    setConfig(next)
    setTraining(true)
    setError('')
    try {
      const r = await api.train(next)
      if (run !== latest.current) return
      setReport(r)
      setModel((m) => (r.results.some((x) => x.key === m) ? m : r.results[0].key))
    } catch (e) {
      if (run === latest.current) setError((e as Error).message)
    } finally {
      if (run === latest.current) setTraining(false)
    }
  }, [])

  useEffect(() => { history.replaceState(null, '', tab === 'analyze' ? location.pathname : '#' + tab) }, [tab])

  // The monitor lives in the server. Ask once a second while it runs, rarely otherwise.
  const pace = running(live?.phase) ? 1000 : 5000
  useEffect(() => {
    let current = true, timer = 0
    const ask = async () => {
      try {
        const s = await api.live()
        if (current) setLive(s)
      } catch { /* the page shows its own message when the server is gone */ }
      if (current) timer = window.setTimeout(ask, pace)
    }
    void ask()
    return () => { current = false; clearTimeout(timer) }
  }, [pace])
  const ongoing = live?.alerts.filter((a) => a.ended === null).length ?? 0
  useEffect(() => { document.title = ongoing ? `(${ongoing}) Alert, AnomalyNet` : 'AnomalyNet' }, [ongoing])

  const load = useCallback(async () => {
    setError('')
    setTraining(true)
    try {
      setMeta(await api.meta())
      setCaptures(await api.captures())
    } catch (e) {
      setError((e as Error).message)
      setTraining(false)
      return
    }
    await train(START)
  }, [train])

  useEffect(() => { void load() }, [load])

  const addCapture = (c: CaptureInfo) => {
    setCaptures((old) => [c, ...old.filter((o) => o.id !== c.id)])
    setCaptureId(c.id)
  }

  const removeCapture = async (id: string) => {
    try {
      await api.remove(id)
    } catch (e) {
      setError((e as Error).message)
      return
    }
    setCaptures((old) => old.filter((o) => o.id !== id))
    setCaptureId((cur) => (cur === id ? 'demo-mixed' : cur))
    // Models trained with this capture stay valid, but it can no longer be chosen.
    setConfig((c) => (c.baseline === id ? { ...c, baseline: null } : c))
  }

  return (
    <>
      <header className="top">
        <div className="brand">
          <img src="/favicon.svg" alt="" width="30" height="30" />
          <div><b>AnomalyNet</b><span>Network traffic anomaly detection workbench</span></div>
        </div>
        <nav aria-label="Main">
          <button type="button" className={tab === 'live' ? 'on' : ''} aria-current={tab === 'live' ? 'page' : undefined} onClick={() => setTab('live')}>Live monitor
            {ongoing > 0 ? <span className="badge alert">▲ {ongoing}</span> : live?.phase === 'watching' && <span className="badge">On</span>}
          </button>
          <button type="button" className={tab === 'analyze' ? 'on' : ''} aria-current={tab === 'analyze' ? 'page' : undefined} onClick={() => setTab('analyze')}>Analyze capture</button>
          <button type="button" className={tab === 'models' ? 'on' : ''} aria-current={tab === 'models' ? 'page' : undefined} onClick={() => setTab('models')}>Train and compare</button>
          <button type="button" className={tab === 'learn' ? 'on' : ''} aria-current={tab === 'learn' ? 'page' : undefined} onClick={() => setTab('learn')}>Learn the ML</button>
        </nav>
        <Theme />
      </header>
      {error && (
        <div className="error" role="alert">
          <span>{error}</span>
          <button type="button" onClick={() => void (meta ? train(config) : load())}>Try again</button>
        </div>
      )}
      <main>
        {tab === 'live' && meta && live ? <Live meta={meta} live={live} onLive={setLive} /> : tab === 'learn' && meta ? <Learn meta={meta} report={report} /> : !meta || !report ? (
          !error && (
            <div className="loading"><i className="spin" />
              <b>Preparing the training traffic and models</b>
              <span>The first start generates labeled captures and can take up to three minutes. Later starts are quick.</span>
            </div>
          )
        ) : tab === 'analyze' ? (
          <Analyze meta={meta} captures={captures} captureId={captureId} onCapture={setCaptureId} onUpload={addCapture} onRemove={removeCapture}
            config={config} report={report} training={training} onTrain={train} model={model} onModel={setModel} />
        ) : (
          <Models meta={meta} captures={captures} config={config} report={report} training={training}
            onTrain={train} model={model} onModel={setModel} />
        )}
      </main>
    </>
  )
}

function Theme() {
  const [dark, setDark] = useState(() =>
    (localStorage.getItem('theme') ?? (matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light')) === 'dark')
  useEffect(() => {
    document.documentElement.dataset.theme = dark ? 'dark' : 'light'
  }, [dark])
  return (
    <button type="button" className="ghost" onClick={() => { localStorage.setItem('theme', dark ? 'light' : 'dark'); setDark(!dark) }}>
      {dark ? 'Light mode' : 'Dark mode'}
    </button>
  )
}
