import { Link } from 'react-router-dom'
import { useApi } from '../hooks.js'
import { useSession } from '../session.js'
import { ArtistGrid, Status } from '../components.jsx'

const WANTED = 5

export default function Onboarding() {
  const { likes } = useSession()
  const { data, loading, error } = useApi('/onboarding/artists?limit=48')
  const count = likes.artists.length

  return (
    <>
      <h1>Bạn thích nghệ sĩ nào?</h1>
      <p className="meta">
        Chọn khoảng {WANTED} nghệ sĩ (đã chọn {count}). Không thấy thì dùng <Link to="/search">tìm kiếm</Link>.
      </p>
      <p><Link to="/" className="button">{count ? 'Xem gợi ý' : 'Bỏ qua'}</Link></p>
      <Status loading={loading} error={error} />
      {data && <ArtistGrid artists={data} />}
    </>
  )
}
