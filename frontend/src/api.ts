export type Level = 'packet' | 'window'
export type FeatureInfo = { key: string; label: string; group: string; about: string }
export type ModelInfo = { key: string; label: string; kind: 'supervised' | 'unsupervised' | 'both'; about: string }
export type Meta = {
  features: Record<Level, FeatureInfo[]>
  models: ModelInfo[]
  attacks: Record<string, string>
  simulated: Record<string, string>
  cic: boolean
  bert: boolean
  limits: { upload_mb: number; packets: number }
}
export type CaptureInfo = {
  id: string; title: string; about: string; source: 'demo' | 'upload'
  packets: number; duration: number; bytes: number; hosts: number
  truncated: boolean; skipped: number; protocols: Record<string, number>; retransmissions: number
}
export type Config = {
  level: Level; mode: 'time' | 'count'; size: number; features: string[]; models: string[]
  holdout: string | null; fpr: number; baseline: string | null
  train_on: 'generated' | 'cic' | 'both'; test_on: 'generated' | 'cic'
}
export type Result = {
  key: string; label: string; kind: string; fit_ms: number; score_ms: number
  precision: number; recall: number; f1: number; fpr: number; pr_auc: number
  tp: number; fp: number; fn: number; tn: number
  curve: [number, number][]; importance: number[]
  per_attack: Record<string, { caught: number; total: number }>
}
export type Report = {
  id: string; level: Level; config: Config; features: { key: string; label: string }[]; results: Result[]
  summary: { normal_rows: number; own_rows: number; labeled_rows: number; test_rows: number; test_attacks: number }
}
export type Row = {
  i: number; start: number; end: number; n: number; score: number; flagged: boolean
  guess: string; guess_p: number; label: string | null
}
export type Analysis = {
  level: Level; total: number; flagged: number; shown: number; rows: Row[]
  truth: { attacks: number; caught: number; false_alarms: number } | null
}
export type Packet = {
  frame: number; t: number; src: string; dst: string; sport: number; dport: number
  proto: string; length: number; flags: string; notes: string[]; focus: boolean
}
export type DetailFeature = {
  key: string; label: string; about: string; unit: string
  value: number; typical: number; low: number; high: number; effect: number
}
export type Detail = {
  i: number; score: number; guess: string; guess_p: number
  features: DetailFeature[]; packets: Packet[]; packet_total: number
}

export type GuideAttack = {
  key: string; label: string; source: 'generated' | 'cic'; windows: number; does: string; shows: string
  changes: { key: string; usual: number; low: number; high: number; during: number; shift: number }[]
}
export type Guide = { size: number; features: (FeatureInfo & { unit: string })[]; attacks: GuideAttack[] }

export type Phase = 'off' | 'preparing' | 'learning' | 'watching' | 'reconnecting' | 'finished' | 'error'
export type SecondOpinion = {
  packets: number; usable: number; asked: number
  labels: { label: string; count: number }[]
}
export type Injection = {
  kind: string; strength: number; packets: number; began: number | null; ended: number | null
  found: { after: number; id: string } | null
}
export type LiveAlert = {
  simulated?: boolean
  id: string; source: string; replay: boolean; at: number; opened: number; last: number; ended: number | null
  type: string; share: number; score: number; sender: string; target: string; window: number; packet_total: number
}
export type LiveAlertDetail = LiveAlert & { features: DetailFeature[]; packets: Packet[] }
export type Check = { t: number; score: number | null; hit: boolean; pps: number }
export type Live = {
  phase: Phase; now: number; alerts: LiveAlert[]
  message?: string; source?: string; title?: string; size?: number; sensitivity?: Sensitivity; notify?: boolean
  speed?: number; started?: number; packets?: number; checks?: number; dropped?: number; progress?: number
  line?: number; history?: Check[]; injection?: Injection | null
}
export type Sensitivity = 'high' | 'balanced' | 'low'
export type Sources = {
  npcap: boolean
  adapters: { id: string; title: string; address: string; main: boolean; connected: boolean }[]
  replays: { id: string; title: string; about: string }[]
  learned: { id: string; source: string; title: string; minutes: number; packets: number; when: number } | null
}
export type LiveStart = { source: string; size: number; sensitivity: Sensitivity; learn: number; notify: boolean; speed: number }

async function call<T>(path: string, init?: RequestInit): Promise<T> {
  let res: Response
  try {
    res = await fetch('/api' + path, init)
  } catch {
    throw new Error('The analysis server is not answering. Check that the backend is running.')
  }
  const body = await res.json().catch(() => null)
  if (!res.ok) {
    const d = body?.detail
    throw new Error(typeof d === 'string' ? d : `The analysis server could not handle this request (${res.status}). Check that the backend is running.`)
  }
  return body as T
}

const q = (o: Record<string, string | number>) =>
  '?' + new URLSearchParams(Object.entries(o).map(([k, v]) => [k, String(v)]))

export const api = {
  meta: () => call<Meta>('/meta'),
  guide: () => call<Guide>('/guide'),
  captures: () => call<CaptureInfo[]>('/captures'),
  upload: (file: File) => {
    const body = new FormData()
    body.append('file', file)
    return call<CaptureInfo>('/captures', { method: 'POST', body })
  },
  remove: (id: string) => call<{ removed: string }>('/captures/' + encodeURIComponent(id), { method: 'DELETE' }),
  csv: (capture: string, experiment: string, model: string) => '/api/alerts.csv' + q({ capture, experiment, model }),
  secondOpinion: (capture: string, experiment: string, model: string, index: number) =>
    call<SecondOpinion>('/second-opinion' + q({ capture, experiment, model, index })),
  live: () => call<Live>('/live'),
  sources: () => call<Sources>('/live/sources'),
  liveStart: (s: LiveStart) =>
    call<Live>('/live/start', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(s) }),
  liveInject: (kind: string, strength: number) =>
    call<Live>('/live/inject', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ kind, strength }) }),
  liveStop: () => call<Live>('/live/stop', { method: 'POST' }),
  liveAlert: (id: string) => call<LiveAlertDetail>('/live/alerts/' + encodeURIComponent(id)),
  liveClear: () => call<{ cleared: boolean }>('/live/alerts', { method: 'DELETE' }),
  forgetLearned: () => call<{ removed: boolean }>('/live/learned', { method: 'DELETE' }),
  train: (c: Config) =>
    call<Report>('/train', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(c) }),
  analyze: (capture: string, experiment: string, model: string) =>
    call<Analysis>('/analyze' + q({ capture, experiment, model })),
  detail: (capture: string, experiment: string, model: string, index: number) =>
    call<Detail>('/detail' + q({ capture, experiment, model, index })),
}

export const count = (n: number) => n.toLocaleString('en-US')
export const pct = (v: number, digits = 0) => (v * 100).toFixed(digits) + '%'

const compact = (v: number) =>
  v >= 1e6 ? (v / 1e6).toFixed(1) + 'M' : v >= 1e4 ? (v / 1e3).toFixed(0) + 'K' : v >= 100 ? v.toFixed(0)
    : Number.isInteger(v) ? String(v) : v.toFixed(v < 1 ? 2 : 1)

export function withUnit(v: number, unit: string) {
  if (unit === '%') return pct(v, v > 0 && v < 0.1 ? 1 : 0)
  if (!unit) return compact(v)
  return compact(v) + (unit.startsWith('/') ? unit : ' ' + unit)
}
export const windowText = (c: Config) => (c.mode === 'time' ? `${c.size} s` : `${c.size} packets`)
