import { Link, useParams } from 'react-router-dom'
import { useApi } from '../hooks.js'
import { useSession } from '../session.js'
import { ArtistGrid, ExternalLinks, LikeButton, Status, Tags, TrackList } from '../components.jsx'

export default function Track() {
  const { id } = useParams()
  const { version } = useSession()
  const { data, loading, error } = useApi(`/tracks/${id}`, version)
  if (!data) return <Status loading={loading} error={error} />
  const { track, tags, similar_tracks: similar, similar_artists: artists, reason } = data

  return (
    <>
      <h1>{track.name}</h1>
      <p><Link to={`/artists/${track.artist_id}`}>{track.artist_name}</Link></p>
      <p className="meta">
        {track.is_cold ? 'Chưa ai nghe trong dữ liệu' : `${track.listeners} người nghe trong dữ liệu`}
      </p>
      <Tags tags={tags} />
      <div className={`reason ${reason.type}`}>Liên hệ với bạn: {reason.text}</div>
      <p><LikeButton kind="track" id={track.id} /></p>
      <ExternalLinks query={`${track.artist_name} ${track.name}`} />
      <h2>Bài tương tự</h2>
      <TrackList tracks={similar} empty="Bài này chưa có vector nên chưa tính được độ tương tự." />
      {artists.length > 0 && (
        <>
          <h2>Nghệ sĩ giống {track.artist_name}</h2>
          <ArtistGrid artists={artists} />
        </>
      )}
    </>
  )
}
