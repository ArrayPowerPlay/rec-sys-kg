const TOKEN_KEY = 'token'

export const getToken = () => localStorage.getItem(TOKEN_KEY)
export const setToken = (token) =>
  token ? localStorage.setItem(TOKEN_KEY, token) : localStorage.removeItem(TOKEN_KEY)

export async function api(path, { method = 'GET', body } = {}) {
  const headers = {}
  const token = getToken()
  if (token) headers.Authorization = `Bearer ${token}`
  if (body) headers['Content-Type'] = 'application/json'
  const response = await fetch(`/api${path}`, { method, headers, body: body && JSON.stringify(body) })
  if (response.status === 204) return null
  const data = await response.json().catch(() => null)
  if (!response.ok) {
    // An expired session sends the user back to the login page.
    if (response.status === 401 && token && !path.startsWith('/auth/')) {
      setToken(null)
      window.location.reload()
    }
    const detail = data?.detail
    throw new Error(
      typeof detail === 'string'
        ? detail
        : Array.isArray(detail)
          ? 'Dữ liệu không hợp lệ: tên đăng nhập 3–30 ký tự (chữ, số, _ . -), mật khẩu từ 6 ký tự'
          : `Lỗi máy chủ (${response.status})`,
    )
  }
  return data
}
