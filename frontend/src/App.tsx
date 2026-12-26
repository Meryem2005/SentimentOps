
import { useEffect, useState } from 'react'

type Prediction = {
  text: string
  sentiment: string
  label: number
  confidence: number
  model_version: string
}

type HistoryPrediction = Prediction & {
  id: number
  created_at: string
}

function App() {
  const [review, setReview] = useState('')
  const [result, setResult] = useState<Prediction | null>(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')

  const [history, setHistory] = useState<HistoryPrediction[]>([])
  const [historyLoading, setHistoryLoading] = useState(true)
  const [historyError, setHistoryError] = useState('')

  // Retrieve prediction history from the FastAPI backend
  async function fetchHistory() {
    setHistoryLoading(true)
    setHistoryError('')

    try {
      const response = await fetch(`${import.meta.env.VITE_API_URL || 'http://127.0.0.1:8000'}/history`)

      if (!response.ok) {
        throw new Error('Unable to load prediction history.')
      }

      const data: HistoryPrediction[] = await response.json()
      setHistory(data)
    } catch (err) {
      setHistoryError(
        err instanceof Error ? err.message : 'An unexpected error occurred.'
      )
    } finally {
      setHistoryLoading(false)
    }
  }

  // Load history when the dashboard opens
  useEffect(() => {
    void fetchHistory()
  }, [])

  async function analyzeReview() {
    setLoading(true)
    setError('')
    setResult(null)

    try {
      const response = await fetch(`${import.meta.env.VITE_API_URL || 'http://127.0.0.1:8000'}/predict`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ text: review }),
      })

      const data = await response.json()

      if (!response.ok) {
        throw new Error(
          typeof data.detail === 'string'
            ? data.detail
            : 'Unable to analyze this review.'
        )
      }

      setResult(data)

      // Refresh history after a successful prediction
      await fetchHistory()
    } catch (err) {
      setError(
        err instanceof Error
          ? err.message
          : 'An unexpected error occurred.'
      )
    } finally {
      setLoading(false)
    }
  }

  return (
    <div className="min-h-screen bg-slate-950 text-slate-100 flex">
      <aside className="w-64 min-h-screen bg-slate-900 border-r border-slate-800 p-6 hidden md:flex flex-col">
        <div className="flex items-center gap-3 mb-12">
          <div className="w-10 h-10 rounded-xl bg-indigo-600 flex items-center justify-center font-bold text-xl">
            S
          </div>
          <div>
            <h1 className="font-bold text-lg">SentimentOps</h1>
            <p className="text-xs text-slate-400">ML Operations Platform</p>
          </div>
        </div>

        <p className="text-xs uppercase tracking-widest text-slate-500 mb-4">
          Workspace
        </p>

        <nav className="space-y-2">
          <div className="bg-indigo-600/20 text-indigo-400 rounded-lg px-4 py-3 font-medium">
            ◈ Overview
          </div>
          <div className="text-slate-400 px-4 py-3">
            ◉ Sentiment Analysis
          </div>
          <div className="text-slate-400 px-4 py-3">
            ▤ Prediction History
          </div>
          <div className="text-slate-400 px-4 py-3">
            ◈ Model Monitoring
          </div>
          <div className="text-slate-400 px-4 py-3">
            ⚙ Settings
          </div>
        </nav>

        <div className="mt-auto border-t border-slate-800 pt-5">
          <p className="text-sm text-slate-400">SentimentOps</p>
          <p className="text-xs text-slate-600 mt-1">Version 1.0.0</p>
        </div>
      </aside>

      <main className="flex-1 p-6 md:p-10">
        <header className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-4 mb-10">
          <div>
            <p className="text-sm text-indigo-400 mb-2">
              MACHINE LEARNING WORKSPACE
            </p>
            <h2 className="text-3xl font-bold">Overview</h2>
            <p className="text-slate-400 mt-2">
              Analyze customer feedback using machine learning.
            </p>
          </div>

          <div className="flex items-center gap-2 bg-slate-900 border border-slate-800 rounded-full px-4 py-2 w-fit">
            <span className="w-2 h-2 rounded-full bg-emerald-400"></span>
            <span className="text-sm text-slate-300">Sentiment analysis</span>
          </div>
        </header>

        {/* Model information */}
        <section className="grid grid-cols-1 sm:grid-cols-3 gap-5 mb-8">
          <div className="bg-slate-900 border border-slate-800 rounded-2xl p-6">
            <p className="text-slate-400 text-sm">ML Model</p>
            <h3 className="text-xl font-semibold mt-3">Logistic Regression</h3>
            <p className="text-xs text-slate-500 mt-2">TF-IDF · Version 1.0.0</p>
          </div>

          <div className="bg-slate-900 border border-slate-800 rounded-2xl p-6">
            <p className="text-slate-400 text-sm">Test Accuracy</p>
            <h3 className="text-3xl font-bold mt-3">88.35%</h3>
            <p className="text-xs text-slate-500 mt-2">IMDb test dataset</p>
          </div>

          <div className="bg-slate-900 border border-slate-800 rounded-2xl p-6">
            <p className="text-slate-400 text-sm">Model Status</p>
            <h3 className="text-xl font-semibold mt-3 text-emerald-400">Trained</h3>
            <p className="text-xs text-slate-500 mt-2">Model artifact available</p>
          </div>
        </section>

        {/* Sentiment analyzer */}
        <section className="bg-slate-900 border border-slate-800 rounded-2xl p-6 md:p-8">
          <div className="mb-6">
            <p className="text-indigo-400 text-sm font-medium">
              AI SENTIMENT ANALYZER
            </p>
            <h3 className="text-2xl font-bold mt-2">
              Analyze a customer review
            </h3>
            <p className="text-slate-400 mt-2">
              Enter a review and let the trained ML model identify its sentiment.
            </p>
          </div>

          <textarea
            value={review}
            onChange={(e) => setReview(e.target.value)}
            placeholder="Example: This product is amazing. The quality is excellent and I am very satisfied..."
            className="w-full min-h-40 bg-slate-950 border border-slate-700 rounded-xl p-4 text-slate-100 placeholder:text-slate-600 focus:outline-none focus:border-indigo-500 resize-y"
          />

          <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-4 mt-4">
            <p className="text-xs text-slate-500">
              Minimum 3 characters · Maximum 10,000
            </p>

            <button
              onClick={analyzeReview}
              disabled={loading || review.trim().length < 3 || review.length > 10000}
              className="bg-indigo-600 hover:bg-indigo-500 disabled:opacity-40 disabled:cursor-not-allowed rounded-xl px-6 py-3 font-semibold transition"
            >
              {loading ? 'Analyzing...' : 'Analyze sentiment →'}
            </button>
          </div>

          {error && (
            <div className="mt-6 rounded-xl border border-red-500/30 bg-red-500/10 p-4 text-red-300">
              {error}
            </div>
          )}

          {result && (
            <div className="mt-6 rounded-xl border border-slate-700 bg-slate-950 p-6">
              <p className="text-sm text-slate-400">Prediction result</p>

              <h4 className={`text-3xl font-bold mt-3 ${
                result.sentiment === 'Positive'
                  ? 'text-emerald-400'
                  : 'text-rose-400'
              }`}>
                {result.sentiment}
              </h4>

              <p className="text-slate-300 mt-3">
                Confidence: {(result.confidence * 100).toFixed(2)}%
              </p>

              <p className="text-xs text-slate-500 mt-2">
                Model version: {result.model_version}
              </p>
            </div>
          )}
        </section>

        {/* Prediction history */}
        <section className="mt-8 bg-slate-900 border border-slate-800 rounded-2xl p-6 md:p-8">
          <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-4 mb-6">
            <div>
              <p className="text-indigo-400 text-sm font-medium">
                DATABASE RECORDS
              </p>
              <h3 className="text-2xl font-bold mt-2">
                Prediction History
              </h3>
              <p className="text-slate-400 text-sm mt-2">
                Previously analyzed reviews stored in PostgreSQL.
              </p>
            </div>

            <button
              onClick={fetchHistory}
              disabled={historyLoading}
              className="border border-slate-700 hover:bg-slate-800 disabled:opacity-50 rounded-xl px-4 py-2 text-sm transition"
            >
              {historyLoading ? 'Loading...' : '↻ Refresh'}
            </button>
          </div>

          {historyError && (
            <div className="rounded-xl border border-red-500/30 bg-red-500/10 p-4 text-red-300">
              {historyError}
            </div>
          )}

          {historyLoading && (
            <p className="text-slate-400 py-6 text-center">
              Loading prediction history...
            </p>
          )}

          {!historyLoading && !historyError && history.length === 0 && (
            <p className="text-slate-400 py-6 text-center">
              No predictions have been recorded yet.
            </p>
          )}

          {!historyLoading && history.length > 0 && (
            <div className="overflow-x-auto">
              <table className="w-full text-sm text-left">
                <thead className="text-xs uppercase text-slate-500 border-b border-slate-800">
                  <tr>
                    <th className="py-4 pr-4">Review</th>
                    <th className="py-4 px-4">Sentiment</th>
                    <th className="py-4 px-4">Confidence</th>
                    <th className="py-4 px-4">Model</th>
                    <th className="py-4 pl-4">Date</th>
                  </tr>
                </thead>

                <tbody>
                  {history.map((item) => (
                    <tr
                      key={item.id}
                      className="border-b border-slate-800 last:border-0 hover:bg-slate-800/40"
                    >
                      <td className="py-4 pr-4 min-w-48 max-w-xs">
                        <p className="text-slate-300 line-clamp-2">
                          {item.text}
                        </p>
                      </td>

                      <td className="py-4 px-4">
                        <span className={`inline-block rounded-full px-3 py-1 text-xs font-medium ${
                          item.sentiment === 'Positive'
                            ? 'bg-emerald-500/10 text-emerald-400'
                            : 'bg-rose-500/10 text-rose-400'
                        }`}>
                          {item.sentiment}
                        </span>
                      </td>

                      <td className="py-4 px-4 text-slate-300">
                        {(item.confidence * 100).toFixed(2)}%
                      </td>

                      <td className="py-4 px-4 text-slate-400">
                        v{item.model_version}
                      </td>

                      <td className="py-4 pl-4 text-slate-400 whitespace-nowrap">
                        {new Date(item.created_at).toLocaleString()}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}

          {!historyLoading && !historyError && history.length > 0 && (
            <p className="text-xs text-slate-500 mt-5">
              Showing {history.length} most recent predictions.
            </p>
          )}
        </section>

        <footer className="text-center text-xs text-slate-600 mt-10">
          SentimentOps · End-to-End Machine Learning Operations Platform
        </footer>
      </main>
    </div>
  )
}

export default App
