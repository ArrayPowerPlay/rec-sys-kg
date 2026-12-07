import { Link } from 'react-router-dom'
import { useSession } from './session.js'

export function Status({ loading, error }) {
  if (error) return <p className="error" role="alert">{error}</p>
  if (loading) return <p className="status">Đang tải…</p>
  return null
}

export function LikeButton({ kind, id }) {
  const { isLiked, toggleLike } = useSession()
  const liked = isLiked(kind, id)
  return (
    <button className={liked ? 'like liked' : 'like'} aria-pressed={liked} onClick={() => toggleLike(kind, id)}>
      {liked ? '♥ Đã thích' : '♡ Thích'}
    </button>
  )
}

export function TrackList({ tracks, empty = 'Chưa có bài nào.' }) {
  if (!tracks.length) return <p className="status">{empty}</p>
  return (
    <ol className="tracks">
      {tracks.map((track) => (
        <li key={track.id}>
          <div className="info">
            <Link to={`/tracks/${track.id}`} className="title">{track.name}</Link>
            <div className="meta">
              <Link to={`/artists/${track.artist_id}`}>{track.artist_name}</Link>
              <span>{track.is_cold ? 'chưa ai nghe trong dữ liệu' : `${track.listeners} người nghe`}</span>
              {track.plays != null && <span>{track.plays} lượt nghe</span>}
            </div>
            {track.reason && <div className={`reason ${track.reason.type}`}>{track.reason.text}</div>}
          </div>
          <LikeButton kind="track" id={track.id} />
        </li>
      ))}
    </ol>
  )
}

export function ArtistGrid({ artists }) {
  return (
    <ul className="artists">
      {artists.map((artist) => (
        <li key={artist.id}>
          <Link to={`/artists/${artist.id}`} className="title">{artist.name}</Link>
          <div className="meta">{artist.tags.join(' · ') || 'chưa có tag'}</div>
          <LikeButton kind="artist" id={artist.id} />
        </li>
      ))}
    </ul>
  )
}

/** Tags the user can like, shown as toggle chips. */
export function TagPicker({ tags }) {
  const { isLiked, toggleLike } = useSession()
  return (
    <p className="tags">
      {tags.map((tag) => {
        const liked = isLiked('tag', tag.id)
        return (
          <button key={tag.id} className={liked ? 'chip liked' : 'chip'} aria-pressed={liked}
            onClick={() => toggleLike('tag', tag.id)}>
            {liked ? '✓ ' : ''}{tag.name}
          </button>
        )
      })}
    </p>
  )
}

export function Tags({ tags }) {
  return <p className="tags">{tags.map((tag) => <span key={tag}>{tag}</span>)}</p>
}

/** The dataset has no audio or cover art, so listening happens elsewhere. */
export function ExternalLinks({ query }) {
  const q = encodeURIComponent(query)
  return (
    <p className="meta">
      <a href={`https://www.youtube.com/results?search_query=${q}`} target="_blank" rel="noreferrer">Tìm trên YouTube</a>
      <a href={`https://www.last.fm/search?q=${q}`} target="_blank" rel="noreferrer">Tìm trên Last.fm</a>
    </p>
  )
}
