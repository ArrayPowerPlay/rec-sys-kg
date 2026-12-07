import { Link } from 'react-router-dom'
import { useApi } from '../hooks.js'
import { useSession } from '../session.js'
import { ArtistGrid, Status, TagPicker } from '../components.jsx'

const WANTED = 5

export default function Onboarding() {
  const { likes } = useSession()
  const tags = useApi('/onboarding/tags?limit=30')
  const artists = useApi('/onboarding/artists?limit=48')
  const count = likes.artists.length + likes.tags.length + likes.tracks.length

  return (
    <>
      <h1>Bạn thích nghe gì?</h1>
      <p className="note">
        Chọn vài thể loại hoặc nghệ sĩ (đã chọn {count}). Từ {WANTED} lựa chọn trở lên, gợi ý chuyển sang dùng
        mô hình. Không thấy thì dùng <Link to="/search">tìm kiếm</Link>.
      </p>
      <p><Link to="/" className="button">{count ? 'Xem gợi ý' : 'Bỏ qua'}</Link></p>
      <h2>Thể loại</h2>
      <Status loading={tags.loading} error={tags.error} />
      {tags.data && <TagPicker tags={tags.data} />}
      <h2>Nghệ sĩ</h2>
      <Status loading={artists.loading} error={artists.error} />
      {artists.data && <ArtistGrid artists={artists.data} />}
    </>
  )
}
