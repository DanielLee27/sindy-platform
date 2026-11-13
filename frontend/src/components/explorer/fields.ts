/**
 * Number inputs hold the text the user typed (so "-", "0." or an empty box
 * are possible while typing); this turns that text into a number, or an
 * error message, using the same ranges the backend enforces.
 */
export interface Range {
  min?: number
  max?: number
  int?: boolean
  /** strictly greater than min */
  exclusiveMin?: boolean
}

export function parseNum(text: string, r: Range = {}): { value: number | null; error: string | null } {
  if (text.trim() === '') return { value: null, error: 'Required' }
  const v = Number(text)
  if (!Number.isFinite(v)) return { value: null, error: 'Not a number' }
  if (r.int && !Number.isInteger(v)) return { value: null, error: 'Whole number' }
  if (r.min !== undefined && (r.exclusiveMin ? v <= r.min : v < r.min)) {
    return { value: null, error: r.exclusiveMin ? `> ${r.min}` : `≥ ${r.min}` }
  }
  if (r.max !== undefined && v > r.max) return { value: null, error: `≤ ${r.max}` }
  return { value: v, error: null }
}

/** Numbers -> the text the fields show. */
export function toText(obj: Record<string, number>): Record<string, string> {
  return Object.fromEntries(Object.entries(obj).map(([k, v]) => [k, String(+v.toPrecision(6))]))
}
