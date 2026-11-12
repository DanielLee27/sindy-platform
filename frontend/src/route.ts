import { useEffect, useState } from 'react'

/**
 * Minimal hash routing: #/compare, #/compare/<batch_id>, #/history.
 * Hash URLs work with any static file server (no server-side rewrites) and
 * need no router library for a handful of views. Swap in react-router if the
 * app grows nested routes or route-level data loading.
 */
export type Route = { view: 'compare' | 'history'; param: string | null }

export function parseHash(hash: string): Route {
  const [view, param] = hash.replace(/^#\/?/, '').split('/')
  return { view: view === 'history' ? 'history' : 'compare', param: param || null }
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
