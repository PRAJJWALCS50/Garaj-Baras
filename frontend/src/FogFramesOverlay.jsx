// Route map, Fog view: loops the last 3 Meteosat fog pictures over the map
// (GET /fog/satellite/frames for the route's box). Fog = grey-white haze,
// "hidden by higher cloud" = faint purple, clear = transparent.
import { useEffect, useRef, useState } from 'react'
import { useMap } from 'react-leaflet'
import L from './leafletSetup'
import { useT } from './i18n'

const FRAME_MS = 900
const LAST_HOLD_MS = 1800

const UP = 4   // pre-soften on a 4x canvas (no CSS blur: it leaves tile seams on phones)

async function decode(b64, enc) {
  const bin = atob(b64)
  const bytes = new Uint8Array(bin.length)
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i)
  if (enc !== 'zlib') return bytes
  const ds = new Blob([bytes]).stream().pipeThrough(new DecompressionStream('deflate'))
  return new Uint8Array(await new Response(ds).arrayBuffer())
}

function frameUrl(cells, w, h) {
  const c = document.createElement('canvas')
  c.width = w; c.height = h
  const g = c.getContext('2d')
  const img = g.createImageData(w, h)
  for (let i = 0; i < w * h; i++) {
    const v = cells[i]
    if (v === 1) { img.data[i * 4] = 236; img.data[i * 4 + 1] = 238; img.data[i * 4 + 2] = 242; img.data[i * 4 + 3] = 175 }
    else if (v === 2) { img.data[i * 4] = 124; img.data[i * 4 + 1] = 108; img.data[i * 4 + 2] = 170; img.data[i * 4 + 3] = 45 }
  }
  g.putImageData(img, 0, 0)
  const big = document.createElement('canvas')
  big.width = w * UP; big.height = h * UP
  const bg = big.getContext('2d')
  bg.imageSmoothingEnabled = true
  bg.imageSmoothingQuality = 'high'
  bg.filter = `blur(${UP * 0.6}px)`
  bg.drawImage(c, 0, 0, big.width, big.height)
  return big.toDataURL('image/png')
}

export default function FogFramesOverlay({ apiBase, onFrame }) {
  const map = useMap()
  const [data, setData] = useState(null)
  const layerRef = useRef(null)

  // Whole North India grid (compressed), so the fog fills the map at any zoom.
  useEffect(() => {
    if (!apiBase) return undefined
    let alive = true
    fetch(`${apiBase}/fog/satellite/frames?whole=true&n=3`)
      .then((r) => r.json())
      .then(async (j) => {
        if (!alive || !j?.frames?.length || !j.bounds) return
        const frames = []
        for (const f of j.frames) frames.push({ ...f, url: frameUrl(await decode(f.fog, j.enc), j.w, j.h) })
        if (alive) setData({ bounds: j.bounds, frames })
      })
      .catch(() => {})
    return () => { alive = false }
  }, [apiBase])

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
