import { useEffect, useRef } from 'react'

type Props = {
  data: number[][]
  recovered?: number[][]
  axes: [number, number]
  /** 0..1: how much of the data line to draw (the hero draws itself in) */
  progress?: number
  label: string
}

/** Reads a CSS custom property off the plot's own element, so dark mode just works. */
function token(el: Element, name: string) {
  return getComputedStyle(el).getPropertyValue(name).trim() || '#888'
}

/**
 * Phase portrait on a canvas: the data in blue ink, the recovered model's own
 * simulation in raspberry on top. Canvas rather than SVG because a trajectory
 * is a couple of thousand points and redraws on every slider move.
 */
export default function PhasePlot({ data, recovered, axes, progress = 1, label }: Props) {
  const ref = useRef<HTMLCanvasElement>(null)

  useEffect(() => {
    const canvas = ref.current
    if (!canvas) return
    const draw = () => {
      const rect = canvas.getBoundingClientRect()
      const dpr = window.devicePixelRatio || 1
      canvas.width = Math.round(rect.width * dpr)
      canvas.height = Math.round(rect.height * dpr)
      const ctx = canvas.getContext('2d')
      if (!ctx || data.length < 2) return
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0)
      ctx.clearRect(0, 0, rect.width, rect.height)

      const [a, b] = axes
      let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity
      for (const row of data) {
        if (row[a] < x0) x0 = row[a]
        if (row[a] > x1) x1 = row[a]
        if (row[b] < y0) y0 = row[b]
        if (row[b] > y1) y1 = row[b]
      }
      const pad = 14
      const w = rect.width - pad * 2
      const h = rect.height - pad * 2
      // equal scaling on both axes keeps the attractor's real shape
      const s = Math.min(w / (x1 - x0 || 1), h / (y1 - y0 || 1))
      const ox = pad + (w - (x1 - x0) * s) / 2
      const oy = pad + (h - (y1 - y0) * s) / 2
      const px = (v: number) => ox + (v - x0) * s
      const py = (v: number) => rect.height - (oy + (v - y0) * s)

      const line = (rows: number[][], n: number, color: string, width: number, alpha: number) => {
        ctx.beginPath()
        let pen = false
        for (let i = 0; i < n; i++) {
          const r = rows[i]
          const X = r[a], Y = r[b]
          if (!Number.isFinite(X) || !Number.isFinite(Y)) { pen = false; continue }
          const cx = px(X), cy = py(Y)
          if (cx < -rect.width || cx > rect.width * 2 || cy < -rect.height || cy > rect.height * 2) { pen = false; continue }
          if (pen) ctx.lineTo(cx, cy)
          else { ctx.moveTo(cx, cy); pen = true }
        }
        ctx.strokeStyle = color
        ctx.globalAlpha = alpha
        ctx.lineWidth = width
        ctx.lineJoin = 'round'
        ctx.stroke()
        ctx.globalAlpha = 1
      }

      const n = Math.max(2, Math.floor(data.length * Math.min(1, progress)))
      line(data, n, token(canvas, '--blue'), 1.1, recovered ? 0.5 : 0.85)
      if (recovered && progress >= 1) line(recovered, recovered.length, token(canvas, '--rasp'), 1.6, 0.95)
    }
    draw()
    const ro = new ResizeObserver(draw)
    ro.observe(canvas)
    return () => ro.disconnect()
  }, [data, recovered, axes, progress])

  return <canvas ref={ref} role="img" aria-label={label} />
}
