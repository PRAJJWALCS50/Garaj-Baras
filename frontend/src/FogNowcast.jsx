// Nowcast tab - FOG section (sits below the rain section, never mixed with it).
// Data: GET /nowcast/fog_scene?lat=&lon=  (backend/fog_nowcast.py)
//   history : recent Meteosat-9 fog maps around the place (every 30 min)
//   owner + patches : tracked fog patches with growth / drift (cells per hour)
//   slots   : fog outlook now .. +120 min (satellite tracking + ECMWF AIFS)
// The player replays the observed fog, then projects each patch forward with
// its own growth + drift - the same rule the slot numbers use.
import { useEffect, useMemo, useRef, useState } from 'react'
import axios from 'axios'
import { useT, tr } from './i18n'

const T_MAX = 120                      // forecast horizon (min)
const FOG_RGB = [229, 231, 235]        // neutral grey-white: never confused with rain colours
const UNK_RGB = [107, 91, 149]

function b64ToBytes(b64) {
  const bin = atob(b64)
  const out = new Uint8Array(bin.length)
  for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i)
  return out
}

function istPlus(mins) {
  const d = new Date(Date.now() + mins * 60000)
  return d.toLocaleTimeString('en-IN', { timeZone: 'Asia/Kolkata', hour: '2-digit', minute: '2-digit', hour12: false })
}

const STATUS_LABEL = {
  fog: ['Fog', 'कोहरा'],
  likely: ['Fog likely', 'कोहरा संभावित'],
  possible: ['Possible', 'संभव'],
  clear: ['No fog', 'कोहरा नहीं'],
  unknown: ['Can\'t see', 'दिख नहीं रहा'],
}
const WHY_LABEL = {
  'seen now': ['Seen by satellite', 'सैटेलाइट में दिखा'],
  persists: ['Staying', 'बना रहेगा'],
  clearing: ['Thinning', 'छँट रहा'],
  approaching: ['Patch approaching', 'कोहरा पास आ रहा'],
  'forming nearby': ['Forming nearby', 'पास में बन रहा'],
  forecast: ['ECMWF forecast', 'ECMWF पूर्वानुमान'],
  'cloud above': ['Cloud above', 'ऊपर बादल'],
}

function FogNowcastSlots({ slots }) {
  const t = useT()
  if (!Array.isArray(slots) || !slots.length) return null
  return (
    <div className="nc-slots fog-slots">
      {slots.map((s, i) => {
        const conf = s.confidence ?? 0
        const filled = Math.round(conf / 10)
        const lab = STATUS_LABEL[s.status] || STATUS_LABEL.unknown
        const why = WHY_LABEL[s.why]
        const foggy = s.status === 'fog' || s.status === 'likely' || s.status === 'possible'
        return (
          <div key={s.slot_mins} className={`nc-slot fog-slot fog-slot--${s.status}${i === 0 ? ' nc-slot--now' : ''}`}>
            <span className="nc-slot__time">{i === 0 ? t('Now', 'अभी') : istPlus(s.slot_mins)}</span>
            <div className="nc-slot__bar" aria-hidden>
              {Array.from({ length: 10 }, (_, j) => (
                <div key={j} className={`nc-slot__seg${j < filled ? ' nc-slot__seg--filled' : ''}`} />
              ))}
            </div>
            <span className="nc-slot__label">{t(lab[0], lab[1])}</span>
            <span className={`nc-slot__prob${!foggy ? ' nc-slot__prob--clear' : ''}`}>
              {foggy && s.confidence != null ? `${conf}%` : '—'}
            </span>
            {why && s.status !== 'clear' && <span className="fog-why">{t(why[0], why[1])}</span>}
          </div>
        )
      })}
    </div>
  )
}

function FogScenePlayer({ scene }) {
  const t = useT()
  const canvasRef = useRef(null)
  const trackRef = useRef(null)
  const tRef = useRef(null)
  const playingRef = useRef(true)
  const [playing, setPlaying] = useState(true)
  const [badge, setBadge] = useState({ time: '', mode: '' })

  const model = useMemo(() => {
    if (!scene?.history?.length) return null
    const { w, h, km_x: kmx, km_y: kmy } = scene.grid
    const mkCanvas = () => { const c = document.createElement('canvas'); c.width = w; c.height = h; return c }
    const paint = (canvas, fog) => {
      const g = canvas.getContext('2d')
      const img = g.createImageData(w, h)
      for (let i = 0; i < w * h; i++) {
        const v = fog[i]
        if (v === 1) { img.data.set(FOG_RGB, i * 4); img.data[i * 4 + 3] = 235 }
        else if (v === 2) { img.data.set(UNK_RGB, i * 4); img.data[i * 4 + 3] = 70 }
      }
      g.putImageData(img, 0, 0)
    }
    const history = scene.history.map((f) => {
      const fog = b64ToBytes(f.fog)
      const c = mkCanvas(); paint(c, fog)
      return { t: f.mins, timeIst: f.time_ist, fog, canvas: c }
    })
    const last = history[history.length - 1]
    const unk = mkCanvas()
    paint(unk, last.fog.map((v) => (v === 2 ? 2 : 0)))
    const patchByK = {}
    for (const p of scene.patches || []) patchByK[p.k] = p
    return {
      w, h, kmx, kmy, history, last, unk,
      owner: b64ToBytes(scene.owner),
      patchByK,
      tMin: history[0].t,
      userGx: scene.crop.user_gx, userGy: scene.crop.user_gy,
      places: scene.places || [],
      sim: mkCanvas(),
    }
  }, [scene])

  const drawFrame = (t) => {
    const m = model
    const cv = canvasRef.current
    if (!m || !cv) return
    const ctx = cv.getContext('2d')
    const S = cv.width
    const k = S / 480
    const scale = Math.min(S / m.w, S / m.h)
    const ox = (S - m.w * scale) / 2, oy = (S - m.h * scale) / 2
    const cx = ox + (m.userGx + 0.5) * scale, cy = oy + (m.userGy + 0.5) * scale
    ctx.fillStyle = '#08101f'
    ctx.fillRect(0, 0, S, S)
    // 50 / 100 / 150 km rings
    ctx.strokeStyle = '#16233c'; ctx.lineWidth = k
    for (const km of [50, 100, 150]) {
      ctx.beginPath(); ctx.ellipse(cx, cy, (km / m.kmx) * scale, (km / m.kmy) * scale, 0, 0, 7); ctx.stroke()
    }
    ctx.imageSmoothingEnabled = true
    ctx.imageSmoothingQuality = 'high'
    const blit = (src, alpha) => {
      ctx.globalAlpha = alpha
      ctx.filter = `blur(${Math.max(1, scale * 0.35)}px)`
      ctx.drawImage(src, ox, oy, m.w * scale, m.h * scale)
      ctx.filter = 'none'
      ctx.globalAlpha = 1
    }
    const lastT = m.last.t
    if (t <= lastT + 0.01) {
      let i = 0
      while (i < m.history.length - 1 && m.history[i + 1].t <= t) i++
      const a = m.history[i]
      const b = m.history[Math.min(i + 1, m.history.length - 1)]
      const wv = b.t > a.t ? Math.min(1, Math.max(0, (t - a.t) / (b.t - a.t))) : 0
      const e = wv * wv * (3 - 2 * wv)
      blit(a.canvas, 1 - e * 0.999)
      if (e > 0.004) blit(b.canvas, e)
    } else {
      // forecast: every fog cell follows its patch (grow/shrink about the centroid + drift)
      const hrs = (t - lastT) / 60
      const g = m.sim.getContext('2d')
      g.clearRect(0, 0, m.w, m.h)
      g.drawImage(m.unk, 0, 0)
      for (let y = 0; y < m.h; y++) {
        for (let x = 0; x < m.w; x++) {
          const i = y * m.w + x
          if (m.last.fog[i] !== 1) continue
          const p = m.patchByK[m.owner[i]]
          let px = x, py = y, sz = 1, a = 0.92
          if (p) {
            const s = p.r_cells > 0 ? Math.max(0, (p.r_cells + p.growth_cph * hrs) / p.r_cells) : 1
            if (s <= 0.02) continue
            px = p.cx + (x - p.cx) * s + p.vx_cph * hrs
            py = p.cy + (y - p.cy) * s + p.vy_cph * hrs
            sz = Math.max(1, s) + 0.7          // slight overlap: no gaps when a patch grows
          } else {
            a = Math.max(0.25, 0.92 - 0.6 * (hrs / 2))  // untracked specks: stay, fade
          }
          g.fillStyle = `rgba(${FOG_RGB[0]},${FOG_RGB[1]},${FOG_RGB[2]},${a})`
          g.fillRect(px - (sz - 1) / 2, py - (sz - 1) / 2, sz, sz)
        }
      }
      blit(m.sim, 1)
    }
    // place labels
    ctx.font = `600 ${10 * k}px ui-monospace, Consolas, monospace`
    for (const pl of m.places) {
      const px2 = ox + (pl.gx + 0.5) * scale, py2 = oy + (pl.gy + 0.5) * scale
      if (Math.hypot(px2 - cx, py2 - cy) < 16 * k) continue
      ctx.fillStyle = 'rgba(248,113,113,0.95)'
      ctx.fillRect(px2 - 2 * k, py2 - 2 * k, 4 * k, 4 * k)
      ctx.fillStyle = 'rgba(5,16,31,0.85)'
      ctx.fillText(pl.name, px2 + 6 * k, py2 + 4 * k)
      ctx.fillStyle = 'rgba(253,224,71,0.95)'
      ctx.fillText(pl.name, px2 + 5.5 * k, py2 + 3.5 * k)
    }
    // user marker
    ctx.fillStyle = '#fff'
    ctx.beginPath(); ctx.arc(cx, cy, 5 * k, 0, 7); ctx.fill()
    ctx.strokeStyle = 'rgba(255,255,255,0.7)'; ctx.lineWidth = 2 * k
    ctx.beginPath(); ctx.arc(cx, cy, 10 * k, 0, 7); ctx.stroke()
    // badge + thumb
    let timeLabel
    if (t <= lastT + 0.01) {
      let nearest = m.history[0]
      for (const hh of m.history) if (Math.abs(hh.t - t) < Math.abs(nearest.t - t)) nearest = hh
      timeLabel = `${nearest.timeIst} IST`
    } else {
      const tt = Math.round(t)
      timeLabel = tt <= 0 ? tr('NOW', 'अभी') : `+${tt} ${tr('MIN', 'मिनट')}`
    }
    const mode = t <= lastT + 0.01 ? 'OBSERVED' : 'FORECAST'
    setBadge((old) => (old.time === timeLabel && old.mode === mode ? old : { time: timeLabel, mode }))
    const track = trackRef.current
    if (track) track.style.setProperty('--pos', `${((t - m.tMin) / (T_MAX - m.tMin)) * 100}%`)
  }

  useEffect(() => {
    const cv = canvasRef.current
    if (!cv || typeof ResizeObserver === 'undefined') return
    const fit = () => {
      const rect = cv.getBoundingClientRect()
      if (!rect.width) return
      const dpr = Math.min(2.5, window.devicePixelRatio || 1)
      const px = Math.max(320, Math.round(rect.width * dpr))
      if (cv.width !== px) { cv.width = px; cv.height = px }
    }
    fit()
    const ro = new ResizeObserver(fit)
    ro.observe(cv)
    return () => ro.disconnect()
  }, [model])

  useEffect(() => {
    if (!model) return
    tRef.current = model.tMin
    let raf, last = performance.now()
    const loop = (now) => {
      const dt = now - last; last = now
      if (playingRef.current) {
        tRef.current += dt * 0.03           // ~30 timeline-min per second (fog moves slowly)
        if (tRef.current > T_MAX) tRef.current = model.tMin
      }
      drawFrame(tRef.current)
      raf = requestAnimationFrame(loop)
    }
    raf = requestAnimationFrame(loop)
    return () => cancelAnimationFrame(raf)
  }, [model]) // eslint-disable-line react-hooks/exhaustive-deps

  if (!model) return null
  const m = model
  const seek = (e) => {
    const el = trackRef.current
    if (!el) return
    const r = el.getBoundingClientRect()
    const frac = Math.min(1, Math.max(0, (e.clientX - r.left) / r.width))
    tRef.current = m.tMin + frac * (T_MAX - m.tMin)
    playingRef.current = false; setPlaying(false)
  }
  const pct = (x) => `${((x - m.tMin) / (T_MAX - m.tMin)) * 100}%`
  const jumps = [
    ...m.history.map((hh) => ({ t: hh.t, label: hh.timeIst })),
    ...[30, 60, 90, 120].map((x) => ({ t: x, label: `+${x}${t('m', 'मि')}` })),
  ]
  return (
    <>
      <div className="nc-forecast-stage rsp-stage fog-stage">
        <canvas ref={canvasRef} width={480} height={480} className="rsp-canvas" aria-label={t('Fog satellite animation', 'कोहरा सैटेलाइट एनिमेशन')} />
        <span className="rsp-badge rsp-badge--time">{badge.time}</span>
        <span className={`rsp-badge rsp-badge--mode rsp-mode-${badge.mode === 'FORECAST' ? 'fc' : 'obs'}`}>
          {badge.mode === 'FORECAST' ? t('FORECAST', 'पूर्वानुमान') : t('OBSERVED', 'देखा गया')}
        </span>
        <button
          type="button"
          className="nc-forecast-playbtn"
          onClick={() => { playingRef.current = !playingRef.current; setPlaying(playingRef.current) }}
          aria-label={playing ? t('Pause animation', 'एनिमेशन रोकें') : t('Play animation', 'एनिमेशन चलाएँ')}
        >
          {playing ? (
            <svg viewBox="0 0 20 20" width="16" height="16" fill="currentColor" aria-hidden>
              <rect x="4" y="3" width="4.5" height="14" rx="1" /><rect x="11.5" y="3" width="4.5" height="14" rx="1" />
            </svg>
          ) : (
            <svg viewBox="0 0 20 20" width="16" height="16" fill="currentColor" aria-hidden><path d="M6 3.5v13l11-6.5-11-6.5z" /></svg>
          )}
        </button>
      </div>
      <div
        ref={trackRef}
        className="rsp-track"
        onPointerDown={(e) => { e.currentTarget.setPointerCapture(e.pointerId); seek(e) }}
        onPointerMove={(e) => { if (e.buttons) seek(e) }}
        role="slider"
        aria-label={t('Timeline', 'समयरेखा')}
        tabIndex={0}
      >
        <div className="rsp-rail" style={{ '--zero': pct(m.last.t) }} />
        {jumps.map((j) => <span key={j.label} className="rsp-tick" style={{ left: pct(j.t) }} />)}
        <div className="rsp-thumb" />
      </div>
      <div className="nc-forecast-scrub">
        {jumps.map((j) => (
          <button key={j.label} type="button" className="nc-forecast-dot"
            onClick={() => { tRef.current = j.t; playingRef.current = false; setPlaying(false) }}>
            {j.label}
          </button>
        ))}
      </div>
      <div className="rsp-legend" aria-label={t('Fog map colors', 'कोहरा नक्शे के रंग')}>
        <span className="rsp-legend__item"><span className="rsp-legend__chip" style={{ background: 'rgb(229,231,235)' }} />{t('Fog / low cloud', 'कोहरा / निचले बादल')}</span>
        <span className="rsp-legend__item"><span className="rsp-legend__chip" style={{ background: 'rgba(107,91,149,0.8)' }} />{t('Hidden by higher cloud', 'ऊँचे बादलों से छिपा')}</span>
        <span className="rsp-legend__item"><span className="rsp-legend__chip" style={{ background: '#08101f', border: '1px solid #334155' }} />{t('Clear', 'साफ़')}</span>
      </div>
    </>
  )
}

export default function FogNowcastSection({ lat, lon, requestId, apiBase }) {
  const t = useT()
  const [scene, setScene] = useState(null)
  const [error, setError] = useState(null)

  useEffect(() => {
    if (lat == null || lon == null) return
    let alive = true
    setScene(null); setError(null)
    axios.get(`${apiBase}/nowcast/fog_scene`, { params: { lat, lon, _: requestId }, timeout: 60000 })
      .then((r) => { if (alive) setScene(r.data) })
      .catch(() => { if (alive) setError(t('Fog nowcast unavailable right now.', 'कोहरा पूर्वानुमान अभी उपलब्ध नहीं है।')) })
    return () => { alive = false }
  }, [lat, lon, requestId, apiBase]) // eslint-disable-line react-hooks/exhaustive-deps

  const foggy = scene?.slots?.some((s) => s.status === 'fog' || s.status === 'likely')
  const tone = foggy ? 'fog' : scene?.slots?.some((s) => s.status === 'possible') ? 'watch' : 'clear'
  const asOf = scene?.history?.length ? scene.history[scene.history.length - 1].time_ist : null

  return (
    <section className={`nc-section nc-section--fog fogcard fogcard--${tone === 'fog' ? 'fog' : tone === 'watch' ? 'watch' : 'clear'}`}
      aria-label={t('Fog nowcast', 'कोहरा पूर्वानुमान')}>
      <div className="nc-section__head">
        <span className="nc-section__title"><span aria-hidden>🌫</span> {t('Fog · next 2 hours', 'कोहरा · अगले 2 घंटे')}</span>
        {asOf && (
          <span className="nc-section__meta">
            {t('Satellite', 'सैटेलाइट')} {asOf} IST{scene.lag_mins != null ? ` · ${scene.lag_mins} ${t('min ago', 'मिनट पहले')}` : ''}
          </span>
        )}
      </div>
      {error && <p className="nc-forecast-note">{error}</p>}
      {!scene && !error && <p className="nc-forecast-note">{t('Loading satellite fog…', 'सैटेलाइट कोहरा लोड हो रहा है…')}</p>}
      {scene && (
        <>
          {scene.summary && <p className="fog-nc-summary">{scene.summary}</p>}
          {scene.in_region === false && scene.history?.length === 0 ? null : (
            <>
              {scene.state === 'daytime' && (
                <p className="nc-forecast-note">{t('Daytime: fog is checked with the visible-light method; slots also use the ECMWF forecast.', 'दिन में: कोहरा दृश्य-प्रकाश विधि से जाँचा जाता है; ECMWF पूर्वानुमान भी शामिल है।')}</p>
              )}
              {scene.state === 'stale' && (
                <p className="nc-forecast-note">{t('Satellite picture is delayed - showing the last one.', 'सैटेलाइट चित्र में देरी है - पिछला दिखा रहे हैं।')}</p>
              )}
              <FogNowcastSlots slots={scene.slots} />
              {scene.history?.length > 0 && (
                <div className="nc-forecast-card fog-forecast-card">
                  <div className="nc-section-label">{t('FOG SATELLITE · LAST 2.5 H + NEXT 2 H', 'कोहरा सैटेलाइट · पिछले 2.5 घं + अगले 2 घं')}</div>
                  <FogScenePlayer scene={scene} />
                </div>
              )}
              {scene.aifs_run && (
                <p className="nc-forecast-note">{t('Fog not yet formed comes from the ECMWF AIFS run of', 'अभी न बने कोहरे का अनुमान ECMWF AIFS रन से:')} {scene.aifs_run}{scene.aifs_state === 'stale' ? ` (${t('old', 'पुराना')})` : ''}.</p>
              )}
            </>
          )}
        </>
      )}
    </section>
  )
}
