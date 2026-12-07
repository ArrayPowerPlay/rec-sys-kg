import { Link } from 'react-router-dom'
import { useApi } from '../hooks.js'
import { useSession } from '../session.js'
import { Status, TrackList } from '../components.jsx'

const STRATEGY = {
  popular: 'Bạn chưa chọn sở thích nên đây là các bài được nhiều người nghe nhất.',
  artist_rule:
    'Bạn mới chọn ít sở thích nên đây là bài của nghệ sĩ và thể loại bạn chọn, mở rộng sang nghệ sĩ giống, ' +
    'rồi đến bài phổ biến. Chọn từ 5 mục trở lên để dùng mô hình.',
  fold_in: 'Dựa trên mô hình, từ các bài, nghệ sĩ và thể loại bạn thích.',
  trained: 'Dựa trên lịch sử nghe của người dùng Last.fm bạn đang đóng vai.',
  blend: 'Kết hợp lịch sử nghe Last.fm với các mục bạn thích thêm trên web.',
}

export default function Home() {
  const { version } = useSession()
  const { data, loading, error } = useApi('/recommendations?limit=20', version)

  return (
    <>
      <h1>Gợi ý cho bạn</h1>
      <Status loading={loading && !data} error={error} />
      {data && (
        <div className={loading ? 'stale' : undefined}>
          <p className="meta">
            {STRATEGY[data.strategy]}
            {data.strategy === 'popular' && <Link to="/onboarding">Chọn sở thích</Link>}
          </p>
          <TrackList tracks={data.items} />
          {data.cold.length > 0 && (
            <>
              <h2>Bài khác từ nghệ sĩ của bạn</h2>
              <p className="meta">Bài chưa ai nghe trong dữ liệu, chọn theo nghệ sĩ bạn nghe hoặc thích.</p>
              <TrackList tracks={data.cold} />
            </>
          )}
        </div>
      )}
    </>
  )
}
