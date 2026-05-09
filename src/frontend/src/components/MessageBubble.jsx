import styles from './MessageBubble.module.css'

export default function MessageBubble({ role, content, isLoading, isStreaming }) {
  return (
    <div className={`${styles.wrapper} ${role === 'user' ? styles.user : styles.assistant}`}>
      <span className={styles.label}>{role === 'user' ? 'you' : 'assistant'}</span>
      <div className={styles.bubble}>
        {isLoading ? (
          <span className={styles.thinking}>
            <span className={styles.dot} />
            <span className={styles.dot} />
            <span className={styles.dot} />
          </span>
        ) : role === 'user' ? (
          <p>{content}</p>
        ) : (
          <p className={styles.assistantText}>
            {content}
            {isStreaming && <span className={styles.cursor} />}
          </p>
        )}
      </div>
    </div>
  )
}