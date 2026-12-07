import { useApi } from '../hooks.js'
import { useSession } from '../session.js'
import { ArtistGrid, Status, TagPicker, TrackList } from '../components.jsx'

export default function Profile() {
  const { user, likes } = useSession()
  const history = useApi(user.lastfm_user ? '/me/history?limit=50' : null)

  return (
    <>
      <h1>{user.username}</h1>
      <p className="meta">
        {user.lastfm_user ? `Đang đóng vai ${user.lastfm_user}` : 'Người dùng mới (không gắn với dữ liệu Last.fm)'}
      </p>
      <h2>Thể loại đã chọn</h2>
      {likes.tags.length ? <TagPicker tags={likes.tags} /> : <p className="status">Chưa chọn thể loại nào.</p>}
      <h2>Nghệ sĩ đã thích</h2>
      {likes.artists.length ? <ArtistGrid artists={likes.artists} /> : <p className="status">Chưa có nghệ sĩ nào.</p>}
      <h2>Bài đã thích</h2>
      <TrackList tracks={likes.tracks} />
      {user.lastfm_user && (
        <>
          <h2>Lịch sử Last.fm: 50 bài nghe nhiều nhất</h2>
          <Status loading={history.loading} error={history.error} />
          {history.data && <TrackList tracks={history.data} />}
        </>
      )}
    </>
  )
}
