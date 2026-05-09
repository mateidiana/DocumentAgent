import styles from './MessageBubble.module.css'

export default function MessageBubble({ role, content, isLoading }) {
  return (
    <div className={`${styles.wrapper} ${role === 'user' ? styles.user : styles.assistant}`}>
      <span className={styles.label}>{role === 'user' ? 'you' : 'results'}</span>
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
          <div className={styles.results}>
            {content.map((chunk, i) => (
              <div key={i} className={styles.chunk}>
                <p className={styles.chunkMeta}>
                  chunk {i + 1}
                  {chunk.page !== '' && chunk.page !== undefined
                    ? ` · page ${Number(chunk.page) + 1}`
                    : ''}
                </p>
                <p className={styles.chunkText}>{chunk.content}</p>
              </div>
            ))}
          </div>
        )}
      </div>
    </div>
  )
}