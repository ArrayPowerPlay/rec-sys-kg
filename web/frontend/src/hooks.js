import { useEffect, useState } from 'react'
import { api } from './api.js'

/** Load an API path; reloads when the path or `version` changes. Old data stays while reloading. */
export function useApi(path, version = 0) {
  const [state, setState] = useState({ data: null, error: null, loading: !!path, path })
  useEffect(() => {
    if (!path) {
      setState({ data: null, error: null, loading: false, path })
      return
    }
    let current = true
    setState((old) => ({ data: old.path === path ? old.data : null, error: null, loading: true, path }))
    api(path)
      .then((data) => current && setState({ data, error: null, loading: false, path }))
      .catch((error) => current && setState({ data: null, error: error.message, loading: false, path }))
    return () => {
      current = false
    }
  }, [path, version])
  return state
}
