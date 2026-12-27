
import { useCallback, useEffect, useState } from 'react'

const API = (import.meta.env.VITE_API_URL || 'http://127.0.0.1:8000').replace(/\/$/, '')

type Page = 'Overview' | 'Sentiment Analysis' | 'Prediction History' | 'Model Monitoring' | 'Settings'

type Prediction = {
  id?: number
  text: string
  sentiment: string
  label: number
  confidence: number
  model_version: string
  created_at?: string
}

type Stats = {
  total_predictions: number
  positive_predictions: number
  negative_predictions: number
  positive_percentage: number
  negative_percentage: number
  average_confidence: number
}

type HistoryResponse = {
  items: Prediction[]
  total: number
  page: number
  page_size: number
  total_pages: number
}

type Monitoring = {
  model: {
    name: string
    version: string
    algorithm: string
    dataset: string
    created_at: string
    training_metrics: {
      accuracy: number
      precision: number
      recall: number
      f1_score: number
      training_duration_seconds: number
      train_samples: number
      test_samples: number
    }
  }
  runtime: {
    total_requests_since_restart: number
    average_inference_time_ms: number
    last_inference_time_ms: number
  }
  predictions: Stats
}

type Health = {
  status: string
  service: string
  model_status: string
  database_status: string
}

const navigation: { name: Page; icon: string; description: string }[] = [
  { name: 'Overview', icon: '◈', description: 'Dashboard' },
  { name: 'Sentiment Analysis', icon: '◉', description: 'Analyze reviews' },
  { name: 'Prediction History', icon: '▤', description: 'Saved predictions' },
  { name: 'Model Monitoring', icon: '⌁', description: 'Model performance' },
  { name: 'Settings', icon: '⚙', description: 'System information' },
]

const emptyStats: Stats = {
  total_predictions: 0,
  positive_predictions: 0,
  negative_predictions: 0,
  positive_percentage: 0,
  negative_percentage: 0,
  average_confidence: 0,
}

async function apiRequest<T>(path: string, options?: RequestInit): Promise<T> {
  const response = await fetch(`${API}${path}`, options)
  const data = await response.json().catch(() => ({}))

  if (!response.ok) {
    throw new Error(
      typeof data.detail === 'string'
        ? data.detail
        : `Request failed (${response.status})`
    )
  }

  return data as T
}

function formatDate(value?: string) {
  if (!value) return '—'
  const date = new Date(value)
  return Number.isNaN(date.getTime()) ? '—' : date.toLocaleString()
}

function percentage(value: number) {
  return `${(value * 100).toFixed(2)}%`
}

function Card({
  label,
  value,
  note,
  icon,
}: {
  label: string
  value: string
  note: string
  icon: string
}) {
  return (
    <div className="rounded-2xl border border-slate-800 bg-slate-900 p-5">
      <div className="flex items-center justify-between">
        <p className="text-sm text-slate-400">{label}</p>
        <span className="flex h-9 w-9 items-center justify-center rounded-xl bg-indigo-500/10 text-lg text-indigo-400">
          {icon}
        </span>
      </div>
      <p className="mt-4 text-3xl font-bold tracking-tight text-white">{value}</p>
      <p className="mt-2 text-xs text-slate-500">{note}</p>
    </div>
  )
}

function SectionTitle({
  eyebrow,
  title,
  description,
}: {
  eyebrow: string
  title: string
  description: string
}) {
  return (
    <div className="mb-7">
      <p className="mb-2 text-xs font-semibold uppercase tracking-[0.2em] text-indigo-400">
        {eyebrow}
      </p>
      <h2 className="text-3xl font-bold tracking-tight text-white">{title}</h2>
      <p className="mt-2 text-sm text-slate-400">{description}</p>
    </div>
  )
}

function SentimentBadge({ sentiment }: { sentiment: string }) {
  const positive = sentiment === 'Positive'

  return (
    <span className={`inline-flex rounded-full px-3 py-1 text-xs font-semibold ${
      positive
        ? 'bg-emerald-500/10 text-emerald-400'
        : 'bg-rose-500/10 text-rose-400'
    }`}>
      {sentiment}
    </span>
  )
}

function App() {
  const [page, setPage] = useState<Page>('Overview')

  const [stats, setStats] = useState<Stats>(emptyStats)
  const [monitoring, setMonitoring] = useState<Monitoring | null>(null)
  const [health, setHealth] = useState<Health | null>(null)
  const [recent, setRecent] = useState<Prediction[]>([])

  const [review, setReview] = useState('')
  const [result, setResult] = useState<Prediction | null>(null)
  const [predictionTime, setPredictionTime] = useState<number | null>(null)
  const [analyzing, setAnalyzing] = useState(false)
  const [analysisError, setAnalysisError] = useState('')

  const [history, setHistory] = useState<HistoryResponse>({
    items: [],
    total: 0,
    page: 1,
    page_size: 10,
    total_pages: 0,
  })
  const [search, setSearch] = useState('')
  const [filter, setFilter] = useState('')
  const [historyPage, setHistoryPage] = useState(1)
  const [historyLoading, setHistoryLoading] = useState(false)
  const [historyError, setHistoryError] = useState('')
  const [selectedPrediction, setSelectedPrediction] = useState<Prediction | null>(null)

  const [dashboardLoading, setDashboardLoading] = useState(true)
  const [dashboardError, setDashboardError] = useState('')

  const loadDashboard = useCallback(async () => {
    setDashboardLoading(true)
    setDashboardError('')

    try {
      const [statsData, monitoringData, healthData, historyData] = await Promise.all([
        apiRequest<Stats>('/stats'),
        apiRequest<Monitoring>('/monitoring'),
        apiRequest<Health>('/health'),
        apiRequest<HistoryResponse>('/history?page=1&page_size=5'),
      ])

      setStats(statsData)
      setMonitoring(monitoringData)
      setHealth(healthData)
      setRecent(historyData.items)
    } catch (error) {
      setDashboardError(error instanceof Error ? error.message : 'Unable to load dashboard.')
    } finally {
      setDashboardLoading(false)
    }
  }, [])

  const loadHistory = useCallback(async () => {
    setHistoryLoading(true)
    setHistoryError('')

    try {
      const params = new URLSearchParams({
        page: String(historyPage),
        page_size: '10',
        sort: 'desc',
      })

      if (search.trim()) params.set('q', search.trim())
      if (filter) params.set('sentiment', filter)

      const data = await apiRequest<HistoryResponse>(`/history?${params.toString()}`)
      setHistory(data)
    } catch (error) {
      setHistoryError(error instanceof Error ? error.message : 'Unable to load history.')
    } finally {
      setHistoryLoading(false)
    }
  }, [historyPage, search, filter])

  useEffect(() => {
  const timeoutId = window.setTimeout(() => {
    void loadDashboard()
  }, 0)

  return () => window.clearTimeout(timeoutId)
}, [loadDashboard])

useEffect(() => {
  if (page !== 'Prediction History') return

  const timeoutId = window.setTimeout(() => {
    void loadHistory()
  }, 0)

  return () => window.clearTimeout(timeoutId)
}, [page, loadHistory])

  async function analyzeReview() {
    if (review.trim().length < 3 || review.length > 10000) return

    setAnalyzing(true)
    setAnalysisError('')
    setResult(null)
    setPredictionTime(null)

    const start = performance.now()

    try {
      const data = await apiRequest<Prediction>('/predict', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ text: review.trim() }),
      })

      setPredictionTime(performance.now() - start)
      setResult(data)
      await loadDashboard()
    } catch (error) {
      setAnalysisError(error instanceof Error ? error.message : 'Prediction failed.')
    } finally {
      setAnalyzing(false)
    }
  }

  function exportHistory() {
    const params = new URLSearchParams()
    if (search.trim()) params.set('q', search.trim())
    if (filter) params.set('sentiment', filter)

    window.open(`${API}/history/export?${params.toString()}`, '_blank')
  }

  function openPage(nextPage: Page) {
    setPage(nextPage)
    setSelectedPrediction(null)
  }

  const model = monitoring?.model
  const metrics = model?.training_metrics

  return (
    <div className="min-h-screen bg-[#080d19] text-slate-100 md:flex">
      {/* Sidebar */}
      <aside className="flex w-full flex-col border-b border-slate-800 bg-[#0d1424] p-5 md:sticky md:top-0 md:h-screen md:w-64 md:shrink-0 md:border-b-0 md:border-r md:p-6">
        <div className="mb-7 flex items-center gap-3 md:mb-12">
          <div className="flex h-11 w-11 items-center justify-center rounded-xl bg-indigo-600 text-xl font-black shadow-lg shadow-indigo-950/50">
            S
          </div>
          <div>
            <h1 className="text-lg font-bold tracking-tight">SentimentOps</h1>
            <p className="text-xs text-slate-500">ML Operations Platform</p>
          </div>
        </div>

        <p className="mb-3 hidden text-[10px] font-bold uppercase tracking-[0.2em] text-slate-500 md:block">
          Workspace
        </p>

        <nav className="grid grid-cols-2 gap-2 sm:grid-cols-3 md:flex md:flex-col">
          {navigation.map((item) => (
            <button
              key={item.name}
              onClick={() => openPage(item.name)}
              className={`flex min-w-0 items-center gap-3 rounded-xl px-3 py-3 text-left text-sm transition ${
                page === item.name
                  ? 'bg-indigo-500/15 font-semibold text-indigo-300 ring-1 ring-indigo-500/20'
                  : 'text-slate-400 hover:bg-slate-800/70 hover:text-white'
              }`}
            >
              <span className="text-lg">{item.icon}</span>
              <span className="truncate">{item.name}</span>
            </button>
          ))}
        </nav>

        <div className="mt-6 hidden border-t border-slate-800 pt-5 md:mt-auto md:block">
          <div className="flex items-center gap-2">
            <span className={`h-2 w-2 rounded-full ${
              health?.status === 'healthy' ? 'bg-emerald-400' : 'bg-amber-400'
            }`} />
            <span className="text-xs text-slate-400">
              {health?.status === 'healthy' ? 'All systems operational' : 'System status unknown'}
            </span>
          </div>
          <p className="mt-3 text-xs text-slate-600">SentimentOps · Version 2.0.0</p>
        </div>
      </aside>

      {/* Main content */}
      <main className="min-w-0 flex-1 p-5 sm:p-8 lg:p-10">
        <header className="mb-8 flex flex-wrap items-center justify-between gap-4 border-b border-slate-800/80 pb-6">
          <div>
            <p className="text-[10px] font-bold uppercase tracking-[0.22em] text-indigo-400">
              Machine Learning Workspace
            </p>
            <h2 className="mt-2 text-xl font-semibold text-white">{page}</h2>
          </div>
          <div className="flex items-center gap-3">
            <div className="hidden rounded-full border border-slate-800 bg-slate-900 px-4 py-2 text-xs text-slate-400 sm:block">
              {model?.name || 'Sentiment model'}
            </div>
            <button
              onClick={() => void loadDashboard()}
              disabled={dashboardLoading}
              className="rounded-xl border border-slate-700 px-4 py-2 text-xs font-semibold text-slate-300 transition hover:bg-slate-800 disabled:opacity-50"
            >
              {dashboardLoading ? 'Refreshing...' : '↻ Refresh'}
            </button>
          </div>
        </header>

        {dashboardError && (
          <div className="mb-6 rounded-xl border border-rose-500/30 bg-rose-500/10 p-4 text-sm text-rose-300">
            Dashboard data could not be loaded: {dashboardError}
            <p className="mt-1 text-xs text-rose-300/70">
              Check that the backend and database containers are running.
            </p>
          </div>
        )}

        {/* OVERVIEW */}
        {page === 'Overview' && (
          <>
            <SectionTitle
              eyebrow="Workspace overview"
              title="Your ML dashboard"
              description="A real-time view of prediction activity and model information."
            />

            <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
              <Card
                label="Total predictions"
                value={dashboardLoading ? '...' : stats.total_predictions.toLocaleString()}
                note="Records stored in PostgreSQL"
                icon="▤"
              />
              <Card
                label="Positive reviews"
                value={dashboardLoading ? '...' : stats.positive_predictions.toLocaleString()}
                note={`${stats.positive_percentage.toFixed(1)}% of all predictions`}
                icon="↗"
              />
              <Card
                label="Negative reviews"
                value={dashboardLoading ? '...' : stats.negative_predictions.toLocaleString()}
                note={`${stats.negative_percentage.toFixed(1)}% of all predictions`}
                icon="↘"
              />
              <Card
                label="Average confidence"
                value={dashboardLoading ? '...' : percentage(stats.average_confidence)}
                note="Average prediction confidence"
                icon="◎"
              />
            </div>

            <div className="mt-6 grid gap-5 xl:grid-cols-3">
              <section className="rounded-2xl border border-slate-800 bg-slate-900 p-6 xl:col-span-2">
                <div className="mb-6 flex flex-wrap items-center justify-between gap-3">
                  <div>
                    <h3 className="font-semibold text-white">Sentiment distribution</h3>
                    <p className="mt-1 text-xs text-slate-500">Based on all saved predictions</p>
                  </div>
                  <span className="rounded-lg bg-slate-800 px-3 py-1.5 text-xs text-slate-400">
                    {stats.total_predictions} records
                  </span>
                </div>

                <div className="mb-3 flex justify-between text-sm">
                  <span className="text-emerald-400">Positive · {stats.positive_percentage}%</span>
                  <span className="text-rose-400">Negative · {stats.negative_percentage}%</span>
                </div>
                <div className="flex h-4 w-full overflow-hidden rounded-full bg-slate-800">
                  <div
                    className="bg-emerald-400 transition-all duration-700"
                    style={{ width: `${stats.positive_percentage}%` }}
                  />
                  <div
                    className="bg-rose-400 transition-all duration-700"
                    style={{ width: `${stats.negative_percentage}%` }}
                  />
                </div>

                {stats.total_predictions === 0 && (
                  <p className="mt-5 text-sm text-slate-500">
                    No predictions yet. Analyze your first review to populate this chart.
                  </p>
                )}

                <div className="mt-8 grid grid-cols-2 gap-4">
                  <div className="rounded-xl bg-slate-950/70 p-4">
                    <p className="text-xs text-slate-500">Positive predictions</p>
                    <p className="mt-2 text-2xl font-bold text-emerald-400">
                      {stats.positive_predictions}
                    </p>
                  </div>
                  <div className="rounded-xl bg-slate-950/70 p-4">
                    <p className="text-xs text-slate-500">Negative predictions</p>
                    <p className="mt-2 text-2xl font-bold text-rose-400">
                      {stats.negative_predictions}
                    </p>
                  </div>
                </div>
              </section>

              <section className="rounded-2xl border border-slate-800 bg-slate-900 p-6">
                <h3 className="font-semibold text-white">Model information</h3>
                <p className="mt-1 text-xs text-slate-500">Loaded model metadata</p>
                <div className="mt-6 space-y-5">
                  <div>
                    <p className="text-xs text-slate-500">Algorithm</p>
                    <p className="mt-1 text-sm font-medium text-slate-200">
                      {model?.algorithm || '—'}
                    </p>
                  </div>
                  <div>
                    <p className="text-xs text-slate-500">Model version</p>
                    <p className="mt-1 text-sm font-medium text-slate-200">
                      {model?.version || '—'}
                    </p>
                  </div>
                  <div>
                    <p className="text-xs text-slate-500">Test accuracy</p>
                    <p className="mt-1 text-2xl font-bold text-indigo-300">
                      {metrics ? percentage(metrics.accuracy) : '—'}
                    </p>
                  </div>
                  <div className="flex items-center justify-between border-t border-slate-800 pt-4">
                    <span className="text-xs text-slate-500">Model status</span>
                    <span className="rounded-full bg-emerald-500/10 px-3 py-1 text-xs text-emerald-400">
                      {health?.model_status || 'Unknown'}
                    </span>
                  </div>
                </div>
              </section>
            </div>

            <section className="mt-6 rounded-2xl border border-slate-800 bg-slate-900 p-6">
              <div className="mb-5 flex flex-wrap items-center justify-between gap-3">
                <div>
                  <h3 className="font-semibold text-white">Recent predictions</h3>
                  <p className="mt-1 text-xs text-slate-500">Latest records from PostgreSQL</p>
                </div>
                <button
                  onClick={() => openPage('Prediction History')}
                  className="text-xs font-semibold text-indigo-400 hover:text-indigo-300"
                >
                  View full history →
                </button>
              </div>

              {recent.length === 0 ? (
                <p className="py-8 text-center text-sm text-slate-500">
                  No predictions have been recorded yet.
                </p>
              ) : (
                <div className="overflow-x-auto">
                  <table className="w-full min-w-[550px] text-left text-sm">
                    <thead className="border-b border-slate-800 text-xs text-slate-500">
                      <tr>
                        <th className="pb-3 pr-4">Review</th>
                        <th className="px-4 pb-3">Sentiment</th>
                        <th className="px-4 pb-3">Confidence</th>
                        <th className="pb-3 pl-4">Date</th>
                      </tr>
                    </thead>
                    <tbody>
                      {recent.map((item) => (
                        <tr key={item.id} className="border-b border-slate-800/70 last:border-0">
                          <td className="max-w-xs py-4 pr-4 text-slate-300">
                            <p className="line-clamp-2">{item.text}</p>
                          </td>
                          <td className="px-4 py-4"><SentimentBadge sentiment={item.sentiment} /></td>
                          <td className="px-4 py-4 text-slate-300">{percentage(item.confidence)}</td>
                          <td className="whitespace-nowrap py-4 pl-4 text-xs text-slate-500">
                            {formatDate(item.created_at)}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
            </section>
          </>
        )}

        {/* SENTIMENT ANALYSIS */}
        {page === 'Sentiment Analysis' && (
          <>
            <SectionTitle
              eyebrow="Machine learning"
              title="Sentiment analyzer"
              description="Submit a review to obtain a prediction from the trained Logistic Regression model."
            />

            <section className="max-w-4xl rounded-2xl border border-slate-800 bg-slate-900 p-6 sm:p-8">
              <div className="mb-6 flex items-start gap-4">
                <div className="flex h-12 w-12 shrink-0 items-center justify-center rounded-xl bg-indigo-500/10 text-2xl text-indigo-300">
                  ◉
                </div>
                <div>
                  <h3 className="text-lg font-semibold text-white">Analyze a review</h3>
                  <p className="mt-1 text-sm text-slate-400">
                    The model classifies the text as Positive or Negative.
                  </p>
                </div>
              </div>

              <label htmlFor="review" className="mb-2 block text-sm font-medium text-slate-300">
                Review text
              </label>
              <textarea
                id="review"
                value={review}
                onChange={(event) => setReview(event.target.value)}
                maxLength={10000}
                placeholder="Example: This product is amazing. The quality is excellent and I am very satisfied..."
                className="min-h-48 w-full resize-y rounded-xl border border-slate-700 bg-slate-950 p-4 text-sm leading-6 text-white outline-none transition placeholder:text-slate-600 focus:border-indigo-500 focus:ring-2 focus:ring-indigo-500/10"
              />

              <div className="mt-3 flex flex-wrap items-center justify-between gap-3">
                <p className="text-xs text-slate-500">
                  {review.length.toLocaleString()} / 10,000 characters · Minimum 3
                </p>
                <button
                  onClick={() => setReview('')}
                  className="text-xs text-slate-500 hover:text-white"
                >
                  Clear text
                </button>
              </div>

              <button
                onClick={() => void analyzeReview()}
                disabled={analyzing || review.trim().length < 3 || review.length > 10000}
                className="mt-6 w-full rounded-xl bg-indigo-600 px-6 py-3.5 text-sm font-semibold text-white shadow-lg shadow-indigo-950/40 transition hover:bg-indigo-500 disabled:cursor-not-allowed disabled:opacity-40 sm:w-auto"
              >
                {analyzing ? 'Analyzing review...' : 'Run sentiment analysis  →'}
              </button>

              {analysisError && (
                <div className="mt-6 rounded-xl border border-rose-500/30 bg-rose-500/10 p-4 text-sm text-rose-300">
                  {analysisError}
                </div>
              )}

              {result && (
                <div className="mt-8 rounded-2xl border border-slate-700 bg-slate-950 p-6">
                  <div className="flex flex-wrap items-center justify-between gap-3">
                    <p className="text-xs font-semibold uppercase tracking-widest text-slate-500">
                      Prediction result
                    </p>
                    <span className="text-xs text-emerald-400">Saved to PostgreSQL</span>
                  </div>

                  <div className="mt-5 flex flex-wrap items-center justify-between gap-5">
                    <div>
                      <p className="text-xs text-slate-500">Detected sentiment</p>
                      <h3 className={`mt-2 text-4xl font-bold ${
                        result.sentiment === 'Positive' ? 'text-emerald-400' : 'text-rose-400'
                      }`}>
                        {result.sentiment}
                      </h3>
                    </div>
                    <div className="text-right">
                      <p className="text-xs text-slate-500">Confidence</p>
                      <p className="mt-2 text-3xl font-bold text-white">
                        {percentage(result.confidence)}
                      </p>
                    </div>
                  </div>

                  <div className="mt-6 h-2 overflow-hidden rounded-full bg-slate-800">
                    <div
                      className={`h-full rounded-full ${
                        result.sentiment === 'Positive' ? 'bg-emerald-400' : 'bg-rose-400'
                      }`}
                      style={{ width: `${result.confidence * 100}%` }}
                    />
                  </div>

                  <div className="mt-6 grid gap-4 border-t border-slate-800 pt-5 sm:grid-cols-2">
                    <div>
                      <p className="text-xs text-slate-500">Model version</p>
                      <p className="mt-1 text-sm text-slate-200">{result.model_version}</p>
                    </div>
                    <div>
                      <p className="text-xs text-slate-500">Frontend request duration</p>
                      <p className="mt-1 text-sm text-slate-200">
                        {predictionTime?.toFixed(2)} ms
                      </p>
                    </div>
                  </div>

                  <p className="mt-4 text-xs text-slate-500">
                    Request duration includes network communication and backend processing; it is not the model-only inference time.
                  </p>
                </div>
              )}
            </section>
          </>
        )}

        {/* PREDICTION HISTORY */}
        {page === 'Prediction History' && (
          <>
            <SectionTitle
              eyebrow="Database records"
              title="Prediction history"
              description="Search, filter and export the predictions saved in PostgreSQL."
            />

            <section className="rounded-2xl border border-slate-800 bg-slate-900 p-5 sm:p-6">
              <div className="mb-5 grid gap-3 md:grid-cols-[1fr_190px_auto_auto]">
                <input
                  value={search}
                  onChange={(event) => {
                    setSearch(event.target.value)
                    setHistoryPage(1)
                  }}
                  onKeyDown={(event) => {
                    if (event.key === 'Enter') void loadHistory()
                  }}
                  placeholder="Search review text..."
                  className="min-w-0 rounded-xl border border-slate-700 bg-slate-950 px-4 py-3 text-sm text-white outline-none placeholder:text-slate-600 focus:border-indigo-500"
                />
                <select
                  value={filter}
                  onChange={(event) => {
                    setFilter(event.target.value)
                    setHistoryPage(1)
                  }}
                  className="rounded-xl border border-slate-700 bg-slate-950 px-4 py-3 text-sm text-slate-300 outline-none focus:border-indigo-500"
                >
                  <option value="">All sentiments</option>
                  <option value="Positive">Positive</option>
                  <option value="Negative">Negative</option>
                </select>
                <button
                  onClick={() => void loadHistory()}
                  className="rounded-xl bg-indigo-600 px-5 py-3 text-sm font-semibold text-white hover:bg-indigo-500"
                >
                  Search
                </button>
                <button
                  onClick={exportHistory}
                  className="rounded-xl border border-slate-700 px-5 py-3 text-sm font-semibold text-slate-300 hover:bg-slate-800"
                >
                  ↓ Export CSV
                </button>
              </div>

              {historyError && (
                <div className="mb-4 rounded-xl border border-rose-500/30 bg-rose-500/10 p-4 text-sm text-rose-300">
                  {historyError}
                </div>
              )}

              {historyLoading ? (
                <p className="py-12 text-center text-sm text-slate-500">Loading records...</p>
              ) : history.items.length === 0 ? (
                <p className="py-12 text-center text-sm text-slate-500">
                  No matching predictions found.
                </p>
              ) : (
                <div className="overflow-x-auto">
                  <table className="w-full min-w-[700px] text-left text-sm">
                    <thead className="border-b border-slate-800 text-xs uppercase text-slate-500">
                      <tr>
                        <th className="pb-4 pr-4">ID</th>
                        <th className="px-4 pb-4">Review</th>
                        <th className="px-4 pb-4">Sentiment</th>
                        <th className="px-4 pb-4">Confidence</th>
                        <th className="px-4 pb-4">Model</th>
                        <th className="px-4 pb-4">Date</th>
                        <th className="pb-4 pl-4">Details</th>
                      </tr>
                    </thead>
                    <tbody>
                      {history.items.map((item) => (
                        <tr key={item.id} className="border-b border-slate-800/70 last:border-0 hover:bg-slate-800/30">
                          <td className="py-4 pr-4 text-xs text-slate-500">#{item.id}</td>
                          <td className="max-w-xs px-4 py-4 text-slate-300">
                            <p className="line-clamp-2">{item.text}</p>
                          </td>
                          <td className="px-4 py-4"><SentimentBadge sentiment={item.sentiment} /></td>
                          <td className="px-4 py-4 text-slate-300">{percentage(item.confidence)}</td>
                          <td className="px-4 py-4 text-xs text-slate-400">v{item.model_version}</td>
                          <td className="whitespace-nowrap px-4 py-4 text-xs text-slate-500">
                            {formatDate(item.created_at)}
                          </td>
                          <td className="py-4 pl-4">
                            <button
                              onClick={() => setSelectedPrediction(item)}
                              className="text-xs font-semibold text-indigo-400 hover:text-indigo-300"
                            >
                              View
                            </button>
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}

              <div className="mt-6 flex flex-wrap items-center justify-between gap-3 border-t border-slate-800 pt-5">
                <p className="text-xs text-slate-500">
                  {history.total} total records · Page {history.page} of {Math.max(history.total_pages, 1)}
                </p>
                <div className="flex gap-2">
                  <button
                    onClick={() => setHistoryPage((current) => Math.max(1, current - 1))}
                    disabled={historyPage <= 1 || historyLoading}
                    className="rounded-lg border border-slate-700 px-4 py-2 text-xs text-slate-300 hover:bg-slate-800 disabled:opacity-30"
                  >
                    ← Previous
                  </button>
                  <button
                    onClick={() => setHistoryPage((current) => Math.min(history.total_pages, current + 1))}
                    disabled={historyPage >= history.total_pages || historyLoading}
                    className="rounded-lg border border-slate-700 px-4 py-2 text-xs text-slate-300 hover:bg-slate-800 disabled:opacity-30"
                  >
                    Next →
                  </button>
                </div>
              </div>
            </section>

            {selectedPrediction && (
              <div className="mt-5 rounded-2xl border border-indigo-500/30 bg-slate-900 p-6">
                <div className="flex items-center justify-between gap-3">
                  <h3 className="font-semibold text-white">
                    Prediction details · #{selectedPrediction.id}
                  </h3>
                  <button
                    onClick={() => setSelectedPrediction(null)}
                    className="text-sm text-slate-400 hover:text-white"
                  >
                    Close ×
                  </button>
                </div>
                <p className="mt-5 whitespace-pre-wrap break-words text-sm leading-7 text-slate-300">
                  {selectedPrediction.text}
                </p>
                <div className="mt-5 flex flex-wrap items-center gap-4 border-t border-slate-800 pt-5 text-sm">
                  <SentimentBadge sentiment={selectedPrediction.sentiment} />
                  <span className="text-slate-400">
                    Confidence: {percentage(selectedPrediction.confidence)}
                  </span>
                  <span className="text-slate-400">
                    Model: v{selectedPrediction.model_version}
                  </span>
                  <span className="text-slate-500">
                    {formatDate(selectedPrediction.created_at)}
                  </span>
                </div>
              </div>
            )}
          </>
        )}

        {/* MODEL MONITORING */}
        {page === 'Model Monitoring' && (
          <>
            <SectionTitle
              eyebrow="MLOps observability"
              title="Model monitoring"
              description="Training evaluation metrics and runtime prediction activity."
            />

            {!monitoring ? (
              <div className="rounded-2xl border border-slate-800 bg-slate-900 p-8 text-sm text-slate-400">
                Monitoring data is unavailable. Check the backend connection.
              </div>
            ) : (
              <>
                <div className="mb-5 grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
                  <Card
                    label="Test accuracy"
                    value={percentage(monitoring.model.training_metrics.accuracy)}
                    note="Evaluation on test dataset"
                    icon="◎"
                  />
                  <Card
                    label="Precision"
                    value={percentage(monitoring.model.training_metrics.precision)}
                    note="Training evaluation metric"
                    icon="◈"
                  />
                  <Card
                    label="Recall"
                    value={percentage(monitoring.model.training_metrics.recall)}
                    note="Training evaluation metric"
                    icon="↗"
                  />
                  <Card
                    label="F1 score"
                    value={percentage(monitoring.model.training_metrics.f1_score)}
                    note="Training evaluation metric"
                    icon="⌁"
                  />
                </div>

                <div className="grid gap-5 xl:grid-cols-2">
                  <section className="rounded-2xl border border-slate-800 bg-slate-900 p-6">
                    <h3 className="font-semibold text-white">Model registry information</h3>
                    <p className="mt-1 text-xs text-slate-500">Loaded artifact metadata</p>
                    <div className="mt-6 space-y-5">
                      {[
                        ['Model name', monitoring.model.name],
                        ['Version', monitoring.model.version],
                        ['Algorithm', monitoring.model.algorithm],
                        ['Dataset', monitoring.model.dataset],
                        ['Created at', formatDate(monitoring.model.created_at)],
                      ].map(([label, value]) => (
                        <div key={label} className="flex flex-wrap justify-between gap-2 border-b border-slate-800 pb-3">
                          <span className="text-xs text-slate-500">{label}</span>
                          <span className="text-right text-sm text-slate-200">{value || '—'}</span>
                        </div>
                      ))}
                    </div>
                  </section>

                  <section className="rounded-2xl border border-slate-800 bg-slate-900 p-6">
                    <h3 className="font-semibold text-white">Runtime performance</h3>
                    <p className="mt-1 text-xs text-slate-500">
                      Measurements collected since backend restart
                    </p>
                    <div className="mt-6 grid grid-cols-2 gap-4">
                      <div className="rounded-xl bg-slate-950 p-4">
                        <p className="text-xs text-slate-500">Requests</p>
                        <p className="mt-2 text-2xl font-bold text-white">
                          {monitoring.runtime.total_requests_since_restart}
                        </p>
                      </div>
                      <div className="rounded-xl bg-slate-950 p-4">
                        <p className="text-xs text-slate-500">Average inference</p>
                        <p className="mt-2 text-2xl font-bold text-indigo-300">
                          {monitoring.runtime.average_inference_time_ms.toFixed(2)} ms
                        </p>
                      </div>
                      <div className="rounded-xl bg-slate-950 p-4">
                        <p className="text-xs text-slate-500">Last inference</p>
                        <p className="mt-2 text-2xl font-bold text-white">
                          {monitoring.runtime.last_inference_time_ms.toFixed(2)} ms
                        </p>
                      </div>
                      <div className="rounded-xl bg-slate-950 p-4">
                        <p className="text-xs text-slate-500">Training duration</p>
                        <p className="mt-2 text-2xl font-bold text-white">
                          {monitoring.model.training_metrics.training_duration_seconds.toFixed(2)} s
                        </p>
                      </div>
                    </div>
                    <p className="mt-5 text-xs leading-5 text-slate-500">
                      Runtime counters reset when the backend process restarts. They are not the same as the persistent prediction count in PostgreSQL.
                    </p>
                  </section>
                </div>

                <section className="mt-5 rounded-2xl border border-slate-800 bg-slate-900 p-6">
                  <h3 className="font-semibold text-white">Dataset evaluation</h3>
                  <p className="mt-1 text-xs text-slate-500">
                    Number of examples used during model training and testing
                  </p>
                  <div className="mt-6 grid gap-4 sm:grid-cols-2">
                    <div className="rounded-xl bg-slate-950 p-5">
                      <p className="text-xs text-slate-500">Training samples</p>
                      <p className="mt-2 text-2xl font-bold text-white">
                        {monitoring.model.training_metrics.train_samples.toLocaleString()}
                      </p>
                    </div>
                    <div className="rounded-xl bg-slate-950 p-5">
                      <p className="text-xs text-slate-500">Test samples</p>
                      <p className="mt-2 text-2xl font-bold text-white">
                        {monitoring.model.training_metrics.test_samples.toLocaleString()}
                      </p>
                    </div>
                  </div>
                </section>
              </>
            )}
          </>
        )}

        {/* SETTINGS */}
        {page === 'Settings' && (
          <>
            <SectionTitle
              eyebrow="Configuration"
              title="System settings"
              description="Application information, model configuration and service health."
            />

            <div className="grid gap-5 xl:grid-cols-2">
              <section className="rounded-2xl border border-slate-800 bg-slate-900 p-6">
                <h3 className="font-semibold text-white">Application information</h3>
                <p className="mt-1 text-xs text-slate-500">Project configuration</p>
                <div className="mt-6 space-y-5">
                  {[
                    ['Application', 'SentimentOps'],
                    ['Application version', '2.0.0'],
                    ['Frontend', 'React + TypeScript + Vite'],
                    ['Backend', 'FastAPI + Python'],
                    ['Database', 'PostgreSQL 16'],
                    ['Deployment', 'Docker Compose + Nginx'],
                  ].map(([label, value]) => (
                    <div key={label} className="flex flex-wrap justify-between gap-3 border-b border-slate-800 pb-3">
                      <span className="text-xs text-slate-500">{label}</span>
                      <span className="text-right text-sm text-slate-200">{value}</span>
                    </div>
                  ))}
                </div>
              </section>

              <section className="rounded-2xl border border-slate-800 bg-slate-900 p-6">
                <h3 className="font-semibold text-white">Model configuration</h3>
                <p className="mt-1 text-xs text-slate-500">Information loaded from metadata.json</p>
                <div className="mt-6 space-y-5">
                  {[
                    ['Model name', model?.name],
                    ['Model version', model?.version],
                    ['Algorithm', model?.algorithm],
                    ['Dataset', model?.dataset],
                    ['Accuracy', metrics ? percentage(metrics.accuracy) : '—'],
                  ].map(([label, value]) => (
                    <div key={label} className="flex flex-wrap justify-between gap-3 border-b border-slate-800 pb-3">
                      <span className="text-xs text-slate-500">{label}</span>
                      <span className="text-right text-sm text-slate-200">{value || '—'}</span>
                    </div>
                  ))}
                </div>
              </section>
            </div>

            <section className="mt-5 rounded-2xl border border-slate-800 bg-slate-900 p-6">
              <div className="flex flex-wrap items-center justify-between gap-3">
                <div>
                  <h3 className="font-semibold text-white">Service health</h3>
                  <p className="mt-1 text-xs text-slate-500">
                    Status returned by the backend health endpoint
                  </p>
                </div>
                <button
                  onClick={() => void loadDashboard()}
                  className="rounded-lg border border-slate-700 px-4 py-2 text-xs text-slate-300 hover:bg-slate-800"
                >
                  Check again
                </button>
              </div>

              <div className="mt-6 grid gap-4 sm:grid-cols-3">
                {[
                  ['API service', health?.status === 'healthy' ? 'Operational' : 'Unavailable', health?.status === 'healthy'],
                  ['ML model', health?.model_status || 'Unknown', health?.model_status === 'loaded'],
                  ['PostgreSQL', health?.database_status || 'Unknown', health?.database_status === 'healthy'],
                ].map(([label, value, healthy]) => (
                  <div key={String(label)} className="rounded-xl bg-slate-950 p-5">
                    <div className="flex items-center gap-2">
                      <span className={`h-2 w-2 rounded-full ${healthy ? 'bg-emerald-400' : 'bg-rose-400'}`} />
                      <p className="text-xs text-slate-500">{label}</p>
                    </div>
                    <p className={`mt-3 text-lg font-semibold ${healthy ? 'text-emerald-400' : 'text-rose-400'}`}>
                      {String(value)}
                    </p>
                  </div>
                ))}
              </div>
            </section>

            <div className="mt-5 rounded-2xl border border-amber-500/20 bg-amber-500/5 p-5">
              <h3 className="text-sm font-semibold text-amber-300">Configuration note</h3>
              <p className="mt-2 text-xs leading-6 text-slate-400">
                This page currently displays system information and health checks. It does not expose editable secrets or configuration values. Sensitive settings remain in environment variables.
              </p>
            </div>
          </>
        )}

        <footer className="mt-12 border-t border-slate-800/80 pt-6 text-center text-xs text-slate-600">
          SentimentOps · End-to-End Machine Learning Operations Platform
        </footer>
      </main>
    </div>
  )
}

export default App
