import { useCallback, useEffect, useState } from 'react'
import { NavLink, Navigate, Route, Routes, useNavigate } from 'react-router-dom'
import { api, getToken, setToken } from './api.js'
import { Session } from './session.js'
import { useApi } from './hooks.js'
import Auth from './pages/Auth.jsx'
import Home from './pages/Home.jsx'
import Onboarding from './pages/Onboarding.jsx'
import Search from './pages/Search.jsx'
import Track from './pages/Track.jsx'
import Artist from './pages/Artist.jsx'
import Profile from './pages/Profile.jsx'

const emptyLikes = { tracks: [], artists: [], tags: [] }

export default function App() {
  const navigate = useNavigate()
  const [user, setUser] = useState(null)
  const [checking, setChecking] = useState(!!getToken())
  const [likes, setLikes] = useState(emptyLikes)
  const [version, setVersion] = useState(0) // bumps whenever likes change
  const [error, setError] = useState(null)
  const info = useApi('/info').data

  useEffect(() => {
    if (!getToken()) return
    api('/me')
      .then(setUser)
      .catch(() => setToken(null))
      .finally(() => setChecking(false))
  }, [])

  const loadLikes = useCallback(async () => {
    setLikes(await api('/me/likes'))
    setVersion((v) => v + 1)
  }, [])

  useEffect(() => {
    if (user) loadLikes().catch((e) => setError(e.message))
  }, [user, loadLikes])

  const isLiked = (kind, id) => likes[`${kind}s`].some((item) => item.id === id)

  const toggleLike = async (kind, id) => {
    try {
      await api(`/me/likes/${kind}/${id}`, { method: isLiked(kind, id) ? 'DELETE' : 'PUT' })
      await loadLikes()
      setError(null)
    } catch (e) {
      setError(e.message)
    }
  }

  const signIn = ({ token, user: signedIn }, isNew) => {
    setToken(token)
    setUser(signedIn)
    navigate(isNew && !signedIn.lastfm_user ? '/onboarding' : '/')
  }

  const signOut = async () => {
    await api('/auth/logout', { method: 'POST' }).catch(() => {})
    setToken(null)
    setUser(null)
    setLikes(emptyLikes)
    navigate('/')
  }

  if (checking) return <p className="status">Đang tải…</p>
  if (!user) return <Auth onSignIn={signIn} />

  return (
    <Session.Provider value={{ user, likes, version, isLiked, toggleLike }}>
      <header>
        <span className="brand">Gợi ý nhạc KG</span>
        <nav>
          <NavLink to="/" end>Gợi ý</NavLink>
          <NavLink to="/search">Tìm kiếm</NavLink>
          <NavLink to="/onboarding">Sở thích</NavLink>
          <NavLink to="/profile">{user.username}</NavLink>
        </nav>
        <button className="plain" onClick={signOut}>Đăng xuất</button>
      </header>
      {info?.source === 'svd' && (
        <p className="banner">
          Đang dùng vector tạm (SVD trên dữ liệu nghe, không dùng đồ thị tri thức). Chưa phải mô hình LightKG.
        </p>
      )}
      {error && <p className="error" role="alert">{error}</p>}
      <main>
        <Routes>
          <Route path="/" element={<Home />} />
          <Route path="/onboarding" element={<Onboarding />} />
          <Route path="/search" element={<Search />} />
          <Route path="/tracks/:id" element={<Track />} />
          <Route path="/artists/:id" element={<Artist />} />
          <Route path="/profile" element={<Profile />} />
          <Route path="*" element={<Navigate to="/" replace />} />
        </Routes>
      </main>
    </Session.Provider>
  )
}
