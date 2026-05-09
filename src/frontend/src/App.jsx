import { useState } from 'react'
import Sidebar from './components/Sidebar.jsx'
import ChatPanel from './components/ChatPanel.jsx'
import styles from './App.module.css'

const API_BASE = 'http://localhost:8000'

export default function App() {
  const [indexed, setIndexed] = useState(false)
  const [docName, setDocName] = useState(null)

  function handleIndexed(name) {
    setIndexed(false)
    setDocName(name)
    setTimeout(() => setIndexed(true), 0)
  }

  return (
    <div className={styles.shell}>
      <div className={styles.window}>
        <header className={styles.header}>
          <div className={styles.logo}>rag</div>
          <h1 className={styles.title}>PDF knowledge chat</h1>
          <span className={styles.badge}>
            {docName ? docName : 'no document'}
          </span>
        </header>

        <div className={styles.body}>
          <Sidebar
            apiBase={API_BASE}
            onIndexed={handleIndexed}
          />
          <ChatPanel apiBase={API_BASE} indexed={indexed} docName={docName} />
        </div>
      </div>
    </div>
  )
}