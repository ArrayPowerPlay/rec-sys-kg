import { useEffect, useState } from 'react'
import { useSearchParams } from 'react-router-dom'
import { useApi } from '../hooks.js'
import { ArtistGrid, Status, TrackList } from '../components.jsx'

export default function Search() {
  const [params, setParams] = useSearchParams()
  const query = params.get('q') ?? ''
  const [text, setText] = useState(query)

  // Wait until typing pauses; the query lives in the URL so "back" restores it.
  useEffect(() => {
    const timer = setTimeout(() => {
      if (text.trim() !== query) setParams(text.trim() ? { q: text.trim() } : {}, { replace: true })
    }, 350)
    return () => clearTimeout(timer)
  }, [text, query, setParams])

  const { data, loading, error } = useApi(query.length >= 2 ? `/search?q=${encodeURIComponent(query)}` : null)

  return (
    <>
      <h1>Tìm kiếm</h1>
      <input type="search" autoFocus aria-label="Tên bài hát hoặc nghệ sĩ" placeholder="Tên bài hát hoặc nghệ sĩ…"
        value={text} onChange={(e) => setText(e.target.value)} />
      <Status loading={loading} error={error} />
      {data && (
        <>
          {data.artists.length > 0 && (
            <>
              <h2>Nghệ sĩ</h2>
              <ArtistGrid artists={data.artists} />
            </>
          )}
          <h2>Bài hát</h2>
          <TrackList tracks={data.tracks} empty="Không tìm thấy bài hát nào." />
        </>
      )}
    </>
  )
}
