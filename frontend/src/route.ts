import { useEffect, useState } from 'react'

/**
 * Minimal hash routing: #/ (front page), #/explorer, #/compare,
 * #/compare/<batch_id>, #/history.
 * Hash URLs work with any static file server (no server-side rewrites) and
 * need no router library for a handful of views. Swap in react-router if the
 * app grows nested routes or route-level data loading.
 */
export type View = 'home' | 'explorer' | 'compare' | 'history'
export type Route = { view: View; param: string | null }

const VIEWS: View[] = ['home', 'explorer', 'compare', 'history']

export function parseHash(hash: string): Route {
  const [view, param] = hash.replace(/^#\/?/, '').split('/')
  // empty -> the front page; an unknown view also lands there
  return { view: VIEWS.includes(view as View) ? (view as View) : 'home', param: param || null }
}

export function useRoute(): Route {
  const [route, setRoute] = useState(() => parseHash(window.location.hash))
  useEffect(() => {
    const onChange = () => setRoute(parseHash(window.location.hash))
    window.addEventListener('hashchange', onChange)
    return () => window.removeEventListener('hashchange', onChange)
  }, [])
  return route
}
