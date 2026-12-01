/** Threshold sliders are logarithmic: the interesting values span a few orders of magnitude. */
export function fromSlider(pos: number, [lo, hi]: [number, number]) {
  return lo * Math.pow(hi / lo, Math.min(1, Math.max(0, pos)))
}

export function toSlider(value: number, [lo, hi]: [number, number]) {
  return Math.log(value / lo) / Math.log(hi / lo)
}
