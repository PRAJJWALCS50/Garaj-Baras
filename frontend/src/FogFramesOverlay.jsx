// Route map, Fog view: loops the last 3 Meteosat fog pictures over the map
// (GET /fog/satellite/frames for the route's box). Fog = grey-white haze,
// "hidden by higher cloud" = faint purple, clear = transparent.
import { useEffect, useMemo, useRef, useState } from 'react'
import { useMap } from 'react-leaflet'
import L from './leafletSetup'
import { useT } from './i18n'

const FRAME_MS = 900
const LAST_HOLD_MS = 1800

function frameUrl(b64, w, h) {
  const bin = atob(b64)
  const c = document.createElement('canvas')
  c.width = w; c.height = h
  const g = c.getContext('2d')
  const img = g.createImageData(w, h)
  for (let i = 0; i < w * h; i++) {
    const v = bin.charCodeAt(i)
    if (v === 1) { img.data[i * 4] = 236; img.data[i * 4 + 1] = 238; img.data[i * 4 + 2] = 242; img.data[i * 4 + 3] = 175 }
    else if (v === 2) { img.data[i * 4] = 124; img.data[i * 4 + 1] = 108; img.data[i * 4 + 2] = 170; img.data[i * 4 + 3] = 45 }
  }
  g.putImageData(img, 0, 0)
  return c.toDataURL('image/png')
}

export default function FogFramesOverlay({ apiBase, routeCoords, onFrame }) {
  const map = useMap()
  const [data, setData] = useState(null)
  const layerRef = useRef(null)

  const box = useMemo(() => {
    if (!Array.isArray(routeCoords) || !routeCoords.length) return null
    let a = 90, b = -90, c = 180, d = -180
    for (const [lat, lon] of routeCoords) { a = Math.min(a, lat); b = Math.max(b, lat); c = Math.min(c, lon); d = Math.max(d, lon) }
    return { lat_min: a.toFixed(3), lat_max: b.toFixed(3), lon_min: c.toFixed(3), lon_max: d.toFixed(3) }
  }, [routeCoords])

  useEffect(() => {
    if (!box || !apiBase) return undefined
    let alive = true
    fetch(`${apiBase}/fog/satellite/frames?${new URLSearchParams({ ...box, n: 3 })}`)
      .then((r) => r.json())
      .then((j) => {
        if (!alive || !j?.frames?.length || !j.bounds) return
        setData({ bounds: j.bounds, frames: j.frames.map((f) => ({ ...f, url: frameUrl(f.fog, j.w, j.h) })) })
      })
      .catch(() => {})
    return () => { alive = false }
  }, [box, apiBase])

  useEffect(() => {
    if (!data) return undefined
    const layer = L.imageOverlay(data.frames[0].url, data.bounds, { opacity: 1, interactive: false, className: 'fog-frames-overlay' })
    layer.addTo(map)
    layer.bringToBack()
    layerRef.current = layer
    let i = 0, timer
    const show = () => {
      layer.setUrl(data.frames[i].url)
      onFrame?.({ index: i, count: data.frames.length, timeIst: data.frames[i].time_ist, ageMin: data.frames[i].age_min })
      const last = i === data.frames.length - 1
      timer = setTimeout(() => { i = (i + 1) % data.frames.length; show() }, last ? LAST_HOLD_MS : FRAME_MS)
    }
    show()
    return () => { clearTimeout(timer); layer.remove(); layerRef.current = null; onFrame?.(null) }
  }, [data, map]) // eslint-disable-line react-hooks/exhaustive-deps

  return null
}

export function FogFrameBadge({ frame }) {
  const t = useT()
  if (!frame) return null
  return (
    <div className="fog-frame-badge" aria-live="off">
      <span aria-hidden>🛰</span> {frame.timeIst} IST
      <span className="fog-frame-badge__dots">
        {Array.from({ length: frame.count }, (_, k) => <i key={k} className={k === frame.index ? 'is-on' : ''} />)}
      </span>
      {frame.index === frame.count - 1 && <span className="fog-frame-badge__latest">{t('latest', 'नवीनतम')}</span>}
    </div>
  )
}
