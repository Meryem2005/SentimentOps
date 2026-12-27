
import { render, waitFor } from '@testing-library/react'
import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest'
import App from './App'

const mockResponses = {
  stats: {
    total_predictions: 0,
    positive_predictions: 0,
    negative_predictions: 0,
    positive_percentage: 0,
    negative_percentage: 0,
    average_confidence: 0,
  },
  monitoring: {
    model_name: 'SentimentOps Logistic Regression',
    model_version: '1.0.0',
    algorithm: 'TF-IDF + Logistic Regression',
    metrics: {
      accuracy: 0.8835,
      precision: 0.8815,
      recall: 0.8871,
      f1_score: 0.8843,
      training_duration_seconds: 17.767,
      train_samples: 24904,
      test_samples: 24801,
    },
    runtime_metrics: {},
  },
  health: {
    status: 'healthy',
    model_status: 'loaded',
    database_status: 'connected',
  },
  history: {
    items: [],
    total: 0,
    page: 1,
    page_size: 5,
    total_pages: 0,
  },
}

describe('App', () => {
  beforeEach(() => {
    vi.stubGlobal(
      'fetch',
      vi.fn().mockImplementation(async (url: string) => {
        let data: unknown = {}

        if (url.includes('/stats')) data = mockResponses.stats
        else if (url.includes('/monitoring')) data = mockResponses.monitoring
        else if (url.includes('/health')) data = mockResponses.health
        else if (url.includes('/history')) data = mockResponses.history

        return {
          ok: true,
          json: async () => data,
        }
      })
    )
  })

  afterEach(() => {
    vi.unstubAllGlobals()
    vi.restoreAllMocks()
  })

  it('loads dashboard data from the API', async () => {
    render(<App />)

    await waitFor(() => {
      expect(fetch).toHaveBeenCalledWith(
        'http://127.0.0.1:8000/stats',
        undefined
      )
    })

    expect(fetch).toHaveBeenCalledWith(
      'http://127.0.0.1:8000/monitoring',
      undefined
    )

    expect(fetch).toHaveBeenCalledWith(
      'http://127.0.0.1:8000/health',
      undefined
    )

    expect(fetch).toHaveBeenCalledWith(
      'http://127.0.0.1:8000/history?page=1&page_size=5',
      undefined
    )
  })
})
