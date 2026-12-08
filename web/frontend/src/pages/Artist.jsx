import { useParams } from 'react-router-dom'
import { useApi } from '../hooks.js'
import { ArtistGrid, ExternalLinks, LikeButton, Status, Tags, TrackList } from '../components.jsx'

export default function Artist() {
  const { id } = useParams()
  const { data, loading, error } = useApi(`/artists/${id}`)
  if (!data) return <Status loading={loading} error={error} />
  const { artist, tracks, similar_artists: similar } = data

  return (
    <>
      <h1>{artist.name}</h1>
      <p className="meta">{artist.listeners} người nghe trong dữ liệu</p>
      <Tags tags={artist.tags} />
      <p><LikeButton kind="artist" id={artist.id} /></p>
      <ExternalLinks query={artist.name} />
      <h2>Bài được nghe nhiều</h2>
      <TrackList tracks={tracks} />
      {similar.length > 0 && (
        <>
          <h2>Nghệ sĩ giống</h2>
          <ArtistGrid artists={similar} />
        </>
      )}
    </>
  )
}
