// Thin API client. Maps every failure to a user-facing message by category.
const API_BASE = import.meta.env.VITE_API_BASE || 'http://localhost:8000'
const TIMEOUT_MS = Number(import.meta.env.VITE_TIMEOUT_MS || 95000)
const SESSION_KEY = 'mcp-agent-session-id'

export function getSessionId() {
  let id = localStorage.getItem(SESSION_KEY)
  if (!id) {
    id = crypto.randomUUID().replaceAll('-', '')
    localStorage.setItem(SESSION_KEY, id)
  }
  return id
}

export class ChatError extends Error {
  constructor(level, message) {
    super(message)
    this.level = level // 'warning' = user can fix / retry, 'error' = service problem
  }
}

const STATUS_MESSAGES = {
  422: ['warning', '请求无法处理'],
  502: ['error', '模型或工具服务暂时出错，请稍后重试'],
  503: ['error', '助手正在启动，请几秒后再试'],
  504: ['warning', '任务处理超时，可以把问题拆小一点再试'],
}

export async function sendChat(message, sessionId) {
  const ctrl = new AbortController()
  const timer = setTimeout(() => ctrl.abort(), TIMEOUT_MS)
  let res
  try {
    res = await fetch(`${API_BASE}/chat`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ message, session_id: sessionId }),
      signal: ctrl.signal,
    })
  } catch (e) {
    if (e.name === 'AbortError') throw new ChatError('warning', '等待时间过长，请求已取消，请重试')
    throw new ChatError('error', `无法连接后端服务（${API_BASE}），请确认后端已启动`)
  } finally {
    clearTimeout(timer)
  }
  if (res.ok) return res.json()
  let detail = ''
  try { detail = (await res.json()).detail } catch { /* non-JSON body */ }
  const [level, text] = STATUS_MESSAGES[res.status] || ['error', `服务异常（HTTP ${res.status}）`]
  throw new ChatError(level, typeof detail === 'string' && detail ? `${text}：${detail}` : text)
}

export async function resetSession(sessionId) {
  try { await fetch(`${API_BASE}/sessions/${sessionId}`, { method: 'DELETE' }) } catch { /* best effort */ }
  localStorage.removeItem(SESSION_KEY)
  return getSessionId()
}
