import { useLayoutEffect, useRef, useState } from 'react'
import type { PointerEvent, ReactNode } from 'react'
import { count, pct } from './api.ts'
import type { Check, Result, Row } from './api.ts'

export function useWidth() {
  const ref = useRef<HTMLDivElement>(null)
  const [width, setWidth] = useState(0)
  useLayoutEffect(() => {
    if (!ref.current) return
    setWidth(ref.current.getBoundingClientRect().width)
    const ro = new ResizeObserver(([e]) => setWidth(e.contentRect.width))
    ro.observe(ref.current)
    return () => ro.disconnect()
  }, [])
  return [ref, width] as const
}

function Tooltip({ x, y, width, children }: { x: number; y: number; width: number; children: ReactNode }) {
  const right = x > width / 2
  return (
    <div className="tip" style={{ top: y, ...(right ? { right: width - x + 12 } : { left: x + 12 }) }}>
      {children}
    </div>
  )
}

// Linear up to the alert line, logarithmic above it: a flood can score 100x a subtle scan.
const bend = (s: number) => (s <= 1 ? Math.max(s, 0) : 1 + Math.log2(s))

export function Timeline({ rows, level, selected, onSelect, attacks }: {
  rows: Row[]; level: string; selected: number | null
  onSelect: (i: number) => void; attacks: Record<string, string>
}) {
  const [ref, width] = useWidth()
  const [hover, setHover] = useState<Row | null>(null)
  const H = 230, L = 36, R = 12, T = 14, B = 34
  const end = Math.max(...rows.map((r) => r.end), 1)
  const top = Math.max(bend(Math.max(...rows.map((r) => r.score), 2)) * 1.05, 2)
  const x = (t: number) => L + (t / end) * (width - L - R)
  const y = (s: number) => T + (1 - bend(s) / top) * (H - T - B)
  const bars = level === 'window'
  const starts = rows.map((r) => r.start)
  const gaps = starts.slice(1).map((s, k) => s - starts[k]).sort((a, b) => a - b)
  const typicalGap = gaps[Math.floor(gaps.length / 2)] ?? end
  const barW = Math.max(1.5, Math.min(24, (typicalGap / end) * (width - L - R) - 2))
  const mid = (r: Row) => (bars ? Math.min(x(r.start) + barW / 2, width - R) : x(r.start))

  const all = [0, 1]
  for (let s = 2; bend(s) <= top; s *= 2) all.push(s)
  const step = Math.ceil((all.length - 2) / 4) || 1
  const ticks = all.filter((_, k) => k < 2 || (k - 1) % step === 0)
  const tStep = [1, 2, 5, 10, 20, 30, 60, 120, 300, 600, 1800, 3600, 7200, 21600].find((s) => end / s <= 8) ?? Math.ceil(end / 6)
  const tTicks = Array.from({ length: Math.floor(end / tStep) + 1 }, (_, k) => k * tStep)

  const nearest = (e: PointerEvent<SVGSVGElement>) => {
    const box = e.currentTarget.getBoundingClientRect()
    const px = e.clientX - box.left, py = e.clientY - box.top
    let best: Row | null = null, d = Infinity
    for (const r of rows) {
      const dist = Math.abs(mid(r) - px) + (bars ? 0 : Math.abs(y(r.score) - py))
      if (dist < d) { d = dist; best = r }
    }
    return best
  }
  const move = (dir: number) => {
    const k = rows.findIndex((r) => r.i === selected)
    const next = rows[Math.min(rows.length - 1, Math.max(0, k + dir))]
    if (next) onSelect(next.i)
  }

  return (
    <figure className="chart" ref={ref}>
      <div className="legend">
        <span><i className="sw normal" />Normal</span>
        <span><i className="sw alert" />▲ Alert</span>
        <span className="muted">Click a {bars ? 'window' : 'packet'}, or use the arrow keys, to see why</span>
      </div>
      {width > 0 && (
        <svg width={width} height={H} tabIndex={0} role="img"
          aria-label={`Anomaly score over time. ${rows.filter((r) => r.flagged).length} alerts shown.`}
          onPointerMove={(e) => setHover(nearest(e))} onPointerLeave={() => setHover(null)}
          onClick={(e) => { const r = nearest(e as unknown as PointerEvent<SVGSVGElement>); if (r) onSelect(r.i) }}
          onKeyDown={(e) => {
            if (e.key === 'ArrowRight') { e.preventDefault(); move(1) }
            if (e.key === 'ArrowLeft') { e.preventDefault(); move(-1) }
          }}>
          {ticks.map((s) => (
            <g key={s}>
              {s !== 1 && <line className={s === 0 ? 'axis' : 'grid'} x1={L} x2={width - R} y1={y(s)} y2={y(s)} />}
              <text x={L - 8} y={y(s) + 4} textAnchor="end">{count(s)}</text>
            </g>
          ))}
          {tTicks.map((t) => <text key={t} x={x(t)} y={H - 14} textAnchor="middle">{count(t)} s</text>)}
          {rows.map((r) => {
            const cls = (r.flagged ? 'alert' : 'normal') + (r.i === selected ? ' on' : '') + (hover?.i === r.i ? ' hover' : '')
            if (!bars) return <circle key={r.i} className={cls} cx={x(r.start)} cy={y(r.score)} r={r.i === selected ? 6 : r.flagged ? 4 : 2.5} />
            const h = Math.max(1.5, y(0) - y(r.score)), rad = Math.min(4, barW / 2, h)
            const x0 = x(r.start), y0 = y(0)
            return <path key={r.i} className={cls}
              d={`M${x0} ${y0}v${-(h - rad)}q0 ${-rad} ${rad} ${-rad}h${barW - 2 * rad}q${rad} 0 ${rad} ${rad}v${h - rad}z`} />
          })}
          <line className="ref" x1={L} x2={width - R} y1={y(1)} y2={y(1)} />
          <text className="halo" x={width - R} y={y(1) - 6} textAnchor="end">Alert line: 1</text>
          {rows.filter((r) => r.i === selected).map((r) => (
            <path key="sel" className="pin" d={`M${mid(r) - 5} ${y0Pin(H, B)}l5 -7l5 7z`} />
          ))}
        </svg>
      )}
      {hover && (
        <Tooltip x={mid(hover)} y={30} width={width}>
          <b>{hover.flagged ? '▲ Alert' : 'Normal'}, score {hover.score.toFixed(2)}</b>
          <span>{bars ? `${hover.start.toFixed(1)} to ${hover.end.toFixed(1)} s, ${count(hover.n)} packets` : `At ${hover.start.toFixed(3)} s`}</span>
          {hover.guess && <span>Looks like: {attacks[hover.guess]}</span>}
          {hover.label && <span>Actually: {attacks[hover.label] ?? 'Normal'}</span>}
        </Tooltip>
      )}
    </figure>
  )
}
const y0Pin = (H: number, B: number) => H - B + 9

export function PrCurves({ results, selected }: { results: Result[]; selected: string }) {
  const [ref, width] = useWidth()
  const [focus, setFocus] = useState<string | null>(null)
  const [at, setAt] = useState<number | null>(null)
  const H = 280, L = 44, R = 12, T = 10, B = 40
  const x = (v: number) => L + v * (width - L - R)
  const y = (v: number) => T + (1 - v) * (H - T - B)
  // Eleven colours cannot be told apart, so only the chosen model and one other stand out.
  const color = (k: string) => (k === selected ? 'var(--s1)' : k === focus ? 'var(--s2)' : 'var(--axis)')
  const layered = [...results].sort((a, b) => Number(a.key === focus) + 2 * Number(a.key === selected) - Number(b.key === focus) - 2 * Number(b.key === selected))
  // Best precision still available at this recall or more.
  const read = (r: Result, recall: number) => Math.max(...r.curve.filter((c) => c[0] >= recall).map((c) => c[1]), 0)
  const ticks = [0, 0.25, 0.5, 0.75, 1]
  return (
    <figure className="chart" ref={ref}>
      <div className="legend">
        {results.map((r) => (
          <button key={r.key} type="button" className={focus === r.key ? 'on' : ''}
            onClick={() => setFocus(focus === r.key ? null : r.key)} aria-pressed={focus === r.key}>
            <i className="key" style={{ background: color(r.key) }} />{r.label}
          </button>
        ))}
      </div>
      {width > 0 && (
        <svg width={width} height={H} role="img" aria-label="Precision against recall for each model"
          onPointerMove={(e) => {
            const v = (e.clientX - e.currentTarget.getBoundingClientRect().left - L) / (width - L - R)
            setAt(v >= 0 && v <= 1 ? v : null)
          }}
          onPointerLeave={() => setAt(null)}>
          {ticks.map((v) => (
            <g key={v}>
              <line className={v === 0 ? 'axis' : 'grid'} x1={L} x2={width - R} y1={y(v)} y2={y(v)} />
              <text x={L - 8} y={y(v) + 4} textAnchor="end">{pct(v)}</text>
              <text x={x(v)} y={H - 22} textAnchor={v === 1 ? 'end' : 'middle'}>{pct(v)}</text>
            </g>
          ))}
          <text x={(L + width - R) / 2} y={H - 5} textAnchor="middle">Recall: share of attacks caught</text>
          {layered.map((r) => (
            <polyline key={r.key} className="line" stroke={color(r.key)}
              points={r.curve.map(([a, b]) => `${x(a)},${y(b)}`).join(' ')} />
          ))}
          {at !== null && <line className="cross" x1={x(at)} x2={x(at)} y1={T} y2={H - B} />}
        </svg>
      )}
      {at !== null && (
        <Tooltip x={x(at)} y={60} width={width}>
          <b>Precision at {pct(at)} recall</b>
          {[...results].sort((a, b) => read(b, at) - read(a, at)).map((r) => (
            <span key={r.key}><i className="key" style={{ background: color(r.key) }} />{r.label} <b>{pct(read(r, at))}</b></span>
          ))}
        </Tooltip>
      )}
    </figure>
  )
}

export function Bars({ items }: { items: { label: string; value: number; text: string; title?: string }[] }) {
  const max = Math.max(...items.map((i) => i.value), 1e-9)
  return (
    <ul className="bars">
      {items.map((i) => (
        <li key={i.label} title={i.title}>
          <span>{i.label}</span>
          <div><i style={{ width: `${(Math.max(i.value, 0) / max) * 100}%` }} /><em>{i.text}</em></div>
        </li>
      ))}
    </ul>
  )
}

/** The latest checks of the background monitor, newest at the right edge. */
export function LiveChart({ checks, now, line, span }: { checks: Check[]; now: number; line: number; span: number }) {
  const [ref, width] = useWidth()
  const [at, setAt] = useState<number | null>(null)
  const H = 210, L = 36, R = 12, T = 14, B = 30
  const shown = checks.filter((c) => now - c.t <= span)
  const top = Math.max(bend(Math.max(...shown.map((c) => c.score ?? 0), 4)) * 1.05, 2)
  const x = (t: number) => L + (1 - (now - t) / span) * (width - L - R)
  const y = (s: number) => T + (1 - bend(s) / top) * (H - T - B)
  const slot = ((width - L - R) * (shown.length > 1 ? (shown[shown.length - 1].t - shown[0].t) / (shown.length - 1) : 1)) / span
  const w = Math.max(1.5, Math.min(12, slot - 1.5))
  const all = [0, 1]
  for (let s = 2; bend(s) <= top; s *= 2) all.push(s)
  const step = Math.ceil((all.length - 2) / 4) || 1
  const ticks = all.filter((_, k) => k < 2 || (k - 1) % step === 0)
  const hover = at === null || !shown.length ? null
    : shown.reduce((a, b) => (Math.abs(x(b.t) - at) < Math.abs(x(a.t) - at) ? b : a))
  const ago = (s: number) => (s < 1 ? 'now' : s >= 120 ? `${Math.round(s / 60)} min ago` : `${Math.round(s)} s ago`)

  return (
    <figure className="chart" ref={ref}>
      <div className="legend">
        <span><i className="sw normal" />Normal</span>
        <span><i className="sw alert" />Over the alert line</span>
      </div>
      {width > 0 && (
        <svg width={width} height={H} role="img" aria-label={`Anomaly score of the last ${ago(span)}. ${shown.filter((c) => c.hit).length} of ${shown.length} checks over the alert line.`}
          onPointerMove={(e) => setAt(e.clientX - e.currentTarget.getBoundingClientRect().left)} onPointerLeave={() => setAt(null)}>
          {ticks.map((s) => (
            <g key={s}>
              <line className={s === 0 ? 'axis' : 'grid'} x1={L} x2={width - R} y1={y(s)} y2={y(s)} />
              <text x={L - 8} y={y(s) + 4} textAnchor="end">{count(s)}</text>
            </g>
          ))}
          {[1, 0.75, 0.5, 0.25, 0].map((f) => (
            <text key={f} x={x(now - f * span)} y={H - 10} textAnchor={f === 1 ? 'start' : f === 0 ? 'end' : 'middle'}>{ago(f * span)}</text>
          ))}
          {shown.map((c) => c.score !== null && (
            <rect key={c.t} className={(c.hit ? 'alert' : 'normal') + (hover === c ? ' hover' : '')} rx={Math.min(2, w / 2)}
              x={x(c.t) - w} width={w} y={Math.min(y(c.score), y(0) - 1.5)} height={Math.max(1.5, y(0) - y(c.score))} />
          ))}
          <line className="ref" x1={L} x2={width - R} y1={y(line)} y2={y(line)} />
          <text className="halo" x={L + 6} y={y(line) - 6}>Alert line: {line}</text>
        </svg>
      )}
      {hover && (
        <Tooltip x={x(hover.t)} y={40} width={width}>
          <b>{ago(now - hover.t)}</b>
          <span>Score <b>{hover.score === null ? 'too little traffic' : hover.score.toFixed(2)}</b></span>
          <span>Packets per second <b>{count(Math.round(hover.pps))}</b></span>
        </Tooltip>
      )}
    </figure>
  )
}
