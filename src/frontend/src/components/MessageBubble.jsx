import { useState } from 'react'
import styles from './MessageBubble.module.css'

export default function MessageBubble({ role, content, isLoading, isStreaming, onFeedback }) {
  const [voted, setVoted] = useState(null) // 'up' | 'down' | null

  function handleVote(rating) {
    if (voted !== null) return // already voted
    setVoted(rating === 1 ? 'up' : 'down')
    onFeedback?.(rating)
  }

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

      {/* Feedback buttons — only on completed assistant messages */}
      {role === 'assistant' && !isLoading && !isStreaming && content && (
        <div className={styles.feedback}>
          <button
            className={`${styles.voteBtn} ${voted === 'up' ? styles.votedUp : ''}`}
            onClick={() => handleVote(1)}
            disabled={voted !== null}
            aria-label="Thumbs up"
            title="Good response"
          >
            👍
          </button>
          <button
            className={`${styles.voteBtn} ${voted === 'down' ? styles.votedDown : ''}`}
            onClick={() => handleVote(-1)}
            disabled={voted !== null}
            aria-label="Thumbs down"
            title="Bad response"
          >
            👎
          </button>
          {voted && (
            <span className={styles.votedLabel}>
              {voted === 'up' ? 'Thanks for the feedback!' : 'Thanks, we\'ll improve.'}
            </span>
          )}
        </div>
      )}
    </div>
  )
}