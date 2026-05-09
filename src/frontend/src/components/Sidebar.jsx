import { useState } from 'react'
import DropZone from './DropZone.jsx'
import styles from './Sidebar.module.css'

function formatBytes(b) {
  if (b < 1024) return b + ' B'
  if (b < 1048576) return Math.round(b / 1024) + ' KB'
  return (b / 1048576).toFixed(1) + ' MB'
}

export default function Sidebar({ apiBase, onIndexed }) {
  const [file, setFile] = useState(null)
  const [status, setStatus] = useState(null) // { type: 'success'|'error', text }
  const [loading, setLoading] = useState(false)

  async function handleUpload() {
    if (!file) return
    setLoading(true)
    setStatus(null)

    const fd = new FormData()
    fd.append('file', file)

    try {
      const res = await fetch(`${apiBase}/upload`, { method: 'POST', body: fd })
      const data = await res.json()
      if (!res.ok) throw new Error(data.detail || 'Upload failed')
      setStatus({ type: 'success', text: data.message })
      onIndexed(file.name.replace('.pdf', ''))
    } catch (err) {
      setStatus({ type: 'error', text: err.message })
    }

    setLoading(false)
  }

  return (
    <aside className={styles.sidebar}>
      <p className={styles.sectionLabel}>Document</p>

      <DropZone onFile={setFile} />

      {file && (
        <div className={styles.fileInfo}>
          <p className={styles.fileName}>{file.name}</p>
          <p className={styles.fileMeta}>{formatBytes(file.size)}</p>
        </div>
      )}

      {file && (
        <button
          className={styles.uploadBtn}
          onClick={handleUpload}
          disabled={loading}
        >
          {loading ? 'Indexing…' : 'Upload & index'}
        </button>
      )}

      {status && (
        <p className={`${styles.statusMsg} ${status.type === 'error' ? styles.error : styles.success}`}>
          {status.type === 'success' ? '✓ ' : '✗ '}{status.text}
        </p>
      )}

      <div className={styles.divider} />

      <p className={styles.sectionLabel}>How it works</p>
      <ol className={styles.steps}>
        <li>Upload a PDF document</li>
        <li>It gets chunked &amp; embedded</li>
        <li>Ask questions in the chat</li>
        <li>Relevant chunks are returned</li>
      </ol>
    </aside>
  )
}