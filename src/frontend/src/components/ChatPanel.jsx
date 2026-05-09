import { useState, useRef, useEffect } from 'react'
import MessageBubble from './MessageBubble.jsx'
import styles from './ChatPanel.module.css'

// Module-level counter — guaranteed unique IDs regardless of timing
let msgCounter = 0
function nextId() { return ++msgCounter }

export default function ChatPanel({ apiBase, indexed, docName }) {
  const [messages, setMessages] = useState([])
  const [query, setQuery] = useState('')
  const [loading, setLoading] = useState(false)
  const bottomRef = useRef(null)
  const textareaRef = useRef(null)
  const historyRef = useRef([])

  // Clear chat and history whenever a new document is uploaded
  useEffect(() => {
    historyRef.current = []
    setMessages([])
  }, [docName])

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: 'smooth' })
  }, [messages])

  function autoResize() {
    const el = textareaRef.current
    if (!el) return
    el.style.height = 'auto'
    el.style.height = Math.min(el.scrollHeight, 120) + 'px'
  }

  async function handleSend() {
    const q = query.trim()
    if (!q || !indexed || loading) return

    // Use monotonic counter — Date.now() can return the same value twice
    // in the same millisecond, making userId === assistantId and causing
    // streamed tokens to overwrite the user bubble.
    const userId = nextId()
    const assistantId = nextId()

    setMessages(prev => [
      ...prev,
      { id: userId, role: 'user', content: q },
      { id: assistantId, role: 'assistant', content: '', isStreaming: true },
    ])
    setQuery('')
    if (textareaRef.current) textareaRef.current.style.height = 'auto'
    setLoading(true)

    let fullResponse = ''

    try {
      const res = await fetch(`${apiBase}/query`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          query: q,
          history: historyRef.current,
          k: 3,
        }),
      })

      if (!res.ok) {
        const err = await res.json()
        throw new Error(err.detail || 'Query failed')
      }

      const reader = res.body.getReader()
      const decoder = new TextDecoder()
      let buffer = ''

      while (true) {
        const { done, value } = await reader.read()
        if (done) break

        buffer += decoder.decode(value, { stream: true })
        const lines = buffer.split('\n')
        buffer = lines.pop()

        for (const line of lines) {
          if (!line.startsWith('data: ')) continue
          try {
            const data = JSON.parse(line.slice(6))

            if (data.error) {
              setMessages(prev =>
                prev.map(m => m.id === assistantId
                  ? { ...m, content: '⚠ ' + data.error, isStreaming: false }
                  : m
                )
              )
              break
            }
            if (data.token) {
              fullResponse += data.token
              setMessages(prev =>
                prev.map(m => m.id === assistantId
                  ? { ...m, content: m.content + data.token }
                  : m
                )
              )
            }
            if (data.done) {
              setMessages(prev =>
                prev.map(m => m.id === assistantId
                  ? { ...m, isStreaming: false }
                  : m
                )
              )
            }
          } catch {
            // skip malformed SSE lines
          }
        }
      }

      // Save completed turn into history for follow-up queries
      historyRef.current = [
        ...historyRef.current,
        { role: 'user', content: q },
        { role: 'assistant', content: fullResponse },
      ]

    } catch (err) {
      setMessages(prev =>
        prev.map(m => m.id === assistantId
          ? { ...m, content: '⚠ ' + err.message, isStreaming: false }
          : m
        )
      )
    }

    setLoading(false)
  }

  function handleKeyDown(e) {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault()
      handleSend()
    }
  }

  return (
    <div className={styles.panel}>
      <div className={styles.messages}>
        {messages.length === 0 && (
          <div className={styles.empty}>
            <svg width="28" height="28" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.3" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
              <path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z" />
            </svg>
            <p>{indexed ? 'Ask anything about your document' : 'Upload a PDF to get started'}</p>
          </div>
        )}

        {messages.map((msg) => (
          <MessageBubble
            key={msg.id}
            role={msg.role}
            content={msg.content}
            isLoading={msg.role === 'assistant' && msg.content === '' && msg.isStreaming}
            isStreaming={msg.isStreaming && msg.content !== ''}
          />
        ))}

        <div ref={bottomRef} />
      </div>

      <div className={styles.inputArea}>
        <textarea
          ref={textareaRef}
          className={styles.input}
          value={query}
          placeholder={indexed ? 'Ask a question about your document…' : 'Upload a PDF first…'}
          disabled={!indexed || loading}
          rows={1}
          onChange={(e) => { setQuery(e.target.value); autoResize() }}
          onKeyDown={handleKeyDown}
        />
        <button
          className={styles.sendBtn}
          onClick={handleSend}
          disabled={!indexed || loading || !query.trim()}
          aria-label="Send"
        >
          <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
            <line x1="22" y1="2" x2="11" y2="13" />
            <polygon points="22 2 15 22 11 13 2 9 22 2" />
          </svg>
        </button>
      </div>
    </div>
  )
}