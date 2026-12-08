import { useState } from 'react'
import { api } from '../api.js'
import { useApi } from '../hooks.js'

export default function Auth({ onSignIn }) {
  const [mode, setMode] = useState('login')
  const [form, setForm] = useState({ username: '', password: '', lastfm_user: '' })
  const [error, setError] = useState(null)
  const [busy, setBusy] = useState(false)
  const registering = mode === 'register'
  const demoUsers = useApi(registering ? '/demo-users' : null).data ?? []
  const field = (name) => ({ value: form[name], onChange: (e) => setForm({ ...form, [name]: e.target.value }) })

  const submit = async (event) => {
    event.preventDefault()
    setBusy(true)
    setError(null)
    try {
      const body = { username: form.username, password: form.password }
      if (registering) body.lastfm_user = form.lastfm_user || null
      onSignIn(await api(`/auth/${mode}`, { method: 'POST', body }), registering)
    } catch (e) {
      setError(e.message)
      setBusy(false)
    }
  }

  return (
    <form className="auth" onSubmit={submit}>
      <h1>Gợi ý nhạc KG</h1>
      <p className="meta">Đồ án hệ gợi ý trên dữ liệu Last.fm-1K</p>
      <label>Tên đăng nhập<input required autoComplete="username" {...field('username')} /></label>
      <label>
        Mật khẩu
        <input required type="password" minLength={registering ? 6 : undefined}
          autoComplete={registering ? 'new-password' : 'current-password'} {...field('password')} />
      </label>
      {registering && (
        <label>
          Đóng vai một người dùng Last.fm (không bắt buộc)
          <select {...field('lastfm_user')}>
            <option value="">Không, tôi là người dùng mới</option>
            {demoUsers.map((u) => <option key={u.id} value={u.id}>{u.id} ({u.tracks} bài đã nghe)</option>)}
          </select>
        </label>
      )}
      {error && <p className="error" role="alert">{error}</p>}
      <button disabled={busy}>{registering ? 'Đăng ký' : 'Đăng nhập'}</button>
      <button type="button" className="plain"
        onClick={() => { setMode(registering ? 'login' : 'register'); setError(null) }}>
        {registering ? 'Đã có tài khoản? Đăng nhập' : 'Chưa có tài khoản? Đăng ký'}
      </button>
    </form>
  )
}
