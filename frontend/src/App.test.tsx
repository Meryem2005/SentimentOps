
import { render, screen, waitFor, fireEvent } from '@testing-library/react'
import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest'
import App from './App'

const mockStats = {
  total_predictions: 12,
  positive_predictions: 7,
  negative_predictions: 5,
  positive_percentage: 58.3,
  negative_percentage: 41.7,
  average_confidence: 0.91,
}

const mockMonitoring = {
  model: {
    name: 'SentimentOps Logistic Regression',
    version: '1.0.0',
    algorithm: 'TF-IDF + Logistic Regression',
    dataset: 'stanfordnlp/imdb',
    created_at: '2026-12-01T10:00:00Z',
    training_metrics: {
      accuracy: 0.8835,
      precision: 0.8815,
      recall: 0.8871,
      f1_score: 0.8843,
      training_duration_seconds: 17.767,
      train_samples: 24904,
      test_samples: 24801,
    },
  },
  runtime: {
    total_requests_since_restart: 15,
    average_inference_time_ms: 24.16,
    last_inference_time_ms: 18.5,
  },
  predictions: mockStats,
}

const mockHealth = {
  status: 'healthy',
  service: 'SentimentOps API',
  model_status: 'loaded',
  database_status: 'healthy',
}

const mockPrediction = {
  id: 101,
  text: 'This movie is absolutely wonderful and amazing.',
  sentiment: 'Positive',
  label: 1,
  confidence: 0.9459,
  model_version: '1.0.0',
  created_at: '2026-12-27T10:00:00Z',
}

const mockHistory = {
  items: [mockPrediction],
  total: 1,
  page: 1,
  page_size: 10,
  total_pages: 1,
}

let fetchMock: ReturnType<typeof vi.fn>

function createResponse(data: unknown, ok = true, status = 200) {
  return {
    ok,
    status,
    json: async () => data,
  }
}

describe('SentimentOps App', () => {
  beforeEach(() => {
    fetchMock = vi.fn().mockImplementation(async (input: RequestInfo | URL) => {
      const url = String(input)

      if (url.includes('/predict')) {
        return createResponse(mockPrediction)
      }

      if (url.includes('/stats')) {
        return createResponse(mockStats)
      }

      if (url.includes('/monitoring')) {
        return createResponse(mockMonitoring)
      }

      if (url.includes('/health')) {
        return createResponse(mockHealth)
      }

      if (url.includes('/history')) {
        return createResponse(mockHistory)
      }

      return createResponse({})
    })

    vi.stubGlobal('fetch', fetchMock)
  })

  afterEach(() => {
    vi.unstubAllGlobals()
    vi.restoreAllMocks()
  })

  // 1. Dashboard
  it('loads dashboard data from the API', async () => {
    render(<App />)

    await screen.findByText('Your ML dashboard')

    await waitFor(() => {
      expect(fetchMock).toHaveBeenCalledWith(
        'http://127.0.0.1:8000/stats',
        undefined
      )

      expect(fetchMock).toHaveBeenCalledWith(
        'http://127.0.0.1:8000/monitoring',
        undefined
      )

      expect(fetchMock).toHaveBeenCalledWith(
        'http://127.0.0.1:8000/health',
        undefined
      )

      expect(fetchMock).toHaveBeenCalledWith(
        'http://127.0.0.1:8000/history?page=1&page_size=5',
        undefined
      )
    })

    expect(await screen.findByText('12')).toBeTruthy()
  })

  // 2. Navigation
  it('navigates to all application pages', async () => {
    render(<App />)

    await screen.findByText('Your ML dashboard')

    fireEvent.click(
      screen.getByRole('button', { name: /Sentiment Analysis/i })
    )
    expect(await screen.findByText('Sentiment analyzer')).toBeTruthy()

    fireEvent.click(
      screen.getByRole('button', { name: /Prediction History/i })
    )
    expect(await screen.findByText('Prediction history')).toBeTruthy()

    fireEvent.click(
      screen.getByRole('button', { name: /Model Monitoring/i })
    )
    expect(await screen.findByText('Model monitoring')).toBeTruthy()

    fireEvent.click(
      screen.getByRole('button', { name: /Settings/i })
    )
    expect(await screen.findByText('Application information')).toBeTruthy()

    fireEvent.click(
      screen.getByRole('button', { name: /Overview/i })
    )
    expect(await screen.findByText('Your ML dashboard')).toBeTruthy()
  })

  // 3. Sentiment prediction
  it('analyzes a review and displays the prediction result', async () => {
    render(<App />)

    await screen.findByText('Your ML dashboard')

    fireEvent.click(
      screen.getByRole('button', { name: /Sentiment Analysis/i })
    )

    const textarea = screen.getByLabelText('Review text')

    fireEvent.change(textarea, {
      target: {
        value: 'This movie is absolutely wonderful and amazing.',
      },
    })

    fireEvent.click(
      screen.getByRole('button', { name: /Run sentiment analysis/i })
    )

    expect(await screen.findByText('Prediction result')).toBeTruthy()
    expect(screen.getByText('Positive')).toBeTruthy()
    expect(screen.getByText('94.59%')).toBeTruthy()

    await waitFor(() => {
      const predictionCall = fetchMock.mock.calls.find(
        (call) => String(call[0]).includes('/predict')
      )

      expect(predictionCall).toBeTruthy()

      expect(predictionCall?.[1]).toMatchObject({
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          text: 'This movie is absolutely wonderful and amazing.',
        }),
      })
    })
  })

  // 4. Prediction history
  it('loads prediction history and displays saved records', async () => {
    render(<App />)

    await screen.findByText('Your ML dashboard')

    fireEvent.click(
      screen.getByRole('button', { name: /Prediction History/i })
    )

    expect(await screen.findByText('Prediction history')).toBeTruthy()

    expect(
      await screen.findByText(/This movie is absolutely wonderful/)
    ).toBeTruthy()

    expect(screen.getByText('94.59%')).toBeTruthy()
  })

  // 5. History search and filtering
  it('filters prediction history by search and sentiment', async () => {
    render(<App />)

    await screen.findByText('Your ML dashboard')

    fireEvent.click(
      screen.getByRole('button', { name: /Prediction History/i })
    )

    await screen.findByText('Prediction history')

    fireEvent.change(
      screen.getByPlaceholderText('Search review text...'),
      {
        target: { value: 'wonderful' },
      }
    )

    fireEvent.change(screen.getByRole('combobox'), {
      target: { value: 'Positive' },
    })

    fireEvent.click(
      screen.getByRole('button', { name: 'Search' })
    )

    await waitFor(() => {
      const historyCalls = fetchMock.mock.calls.filter(
        (call) =>
          String(call[0]).includes('/history?') &&
          String(call[0]).includes('page_size=10')
      )

      expect(historyCalls.length).toBeGreaterThan(0)

      const lastUrl = String(
        historyCalls[historyCalls.length - 1][0]
      )

      expect(lastUrl).toContain('q=wonderful')
      expect(lastUrl).toContain('sentiment=Positive')
    })
  })

  // 6. CSV export
  it('opens the CSV export URL', async () => {
    const openSpy = vi
      .spyOn(window, 'open')
      .mockImplementation(() => null)

    render(<App />)

    await screen.findByText('Your ML dashboard')

    fireEvent.click(
      screen.getByRole('button', { name: /Prediction History/i })
    )

    await screen.findByText('Prediction history')

    fireEvent.click(
      screen.getByRole('button', { name: /Export CSV/i })
    )

    expect(openSpy).toHaveBeenCalledWith(
      'http://127.0.0.1:8000/history/export?',
      '_blank'
    )
  })

  // 7. Model monitoring
  it('displays model monitoring metrics', async () => {
    render(<App />)

    await screen.findByText('Your ML dashboard')

    fireEvent.click(
      screen.getByRole('button', { name: /Model Monitoring/i })
    )

    expect(
      await screen.findByText('Model registry information')
    ).toBeTruthy()

    expect(screen.getByText('88.35%')).toBeTruthy()
    expect(screen.getByText('88.15%')).toBeTruthy()
    expect(screen.getByText('88.71%')).toBeTruthy()
    expect(screen.getByText('88.43%')).toBeTruthy()
    expect(screen.getByText('24.16 ms')).toBeTruthy()
  })

  // 8. Settings
  it('displays application and service information in settings', async () => {
    render(<App />)

    await screen.findByText('Your ML dashboard')

    fireEvent.click(
      screen.getByRole('button', { name: /Settings/i })
    )

    expect(
      await screen.findByText('Application information')
    ).toBeTruthy()

    expect(screen.getByText('React + TypeScript + Vite')).toBeTruthy()
    expect(screen.getByText('FastAPI + Python')).toBeTruthy()
    expect(screen.getByText('PostgreSQL 16')).toBeTruthy()
    expect(screen.getByText('Operational')).toBeTruthy()
  })

  // 9. Dashboard API error
  it('displays an error when the dashboard API is unavailable', async () => {
    fetchMock.mockImplementation(async (input: RequestInfo | URL) => {
      if (String(input).includes('/stats')) {
        return createResponse(
          { detail: 'Database unavailable' },
          false,
          503
        )
      }

      return createResponse({})
    })

    render(<App />)

    expect(
      await screen.findByText(
        /Dashboard data could not be loaded: Database unavailable/
      )
    ).toBeTruthy()
  })

  // 10. Open and close prediction details
  it('opens and closes prediction details', async () => {
    render(<App />)

    await screen.findByText('Your ML dashboard')

    fireEvent.click(
      screen.getByRole('button', { name: /Prediction History/i })
    )

    await screen.findByText('Prediction history')

    // Wait for the actual history record button
    const viewButton = await screen.findByRole('button', {
      name: 'View',
    })

    fireEvent.click(viewButton)

    expect(
      await screen.findByRole('heading', {
        name: /Prediction details · #101/i,
      })
    ).toBeTruthy()

    fireEvent.click(
      screen.getByRole('button', { name: /Close/i })
    )

    await waitFor(() => {
      expect(
        screen.queryByRole('heading', {
          name: /Prediction details · #101/i,
        })
      ).toBeNull()
    })
  })

  // 11. History pagination
  it('navigates through prediction history pages', async () => {
    fetchMock.mockImplementation(async (input: RequestInfo | URL) => {
      const url = String(input)

      if (url.includes('/history?')) {
        const page = Number(
          new URL(url).searchParams.get('page') || 1
        )

        return createResponse({
          ...mockHistory,
          page,
          total: 21,
          page_size: 10,
          total_pages: 3,
        })
      }

      if (url.includes('/stats')) {
        return createResponse(mockStats)
      }

      if (url.includes('/monitoring')) {
        return createResponse(mockMonitoring)
      }

      if (url.includes('/health')) {
        return createResponse(mockHealth)
      }

      if (url.includes('/predict')) {
        return createResponse(mockPrediction)
      }

      return createResponse({})
    })

    render(<App />)

    await screen.findByText('Your ML dashboard')

    fireEvent.click(
      screen.getByRole('button', { name: /Prediction History/i })
    )

    expect(await screen.findByText(/Page 1 of 3/)).toBeTruthy()

    const previousButton = screen.getByRole('button', {
      name: /Previous/i,
    })

    expect(previousButton).toHaveProperty('disabled', true)

    fireEvent.click(
      screen.getByRole('button', { name: /Next/i })
    )

    expect(await screen.findByText(/Page 2 of 3/)).toBeTruthy()

    fireEvent.click(
      screen.getByRole('button', { name: /Next/i })
    )

    expect(await screen.findByText(/Page 3 of 3/)).toBeTruthy()

    expect(
      screen.getByRole('button', { name: /Next/i })
    ).toHaveProperty('disabled', true)

    fireEvent.click(
      screen.getByRole('button', { name: /Previous/i })
    )

    expect(await screen.findByText(/Page 2 of 3/)).toBeTruthy()
  })

  // 12. Service health refresh
  it('rechecks service health when Check again is clicked', async () => {
    render(<App />)

    await screen.findByText('Your ML dashboard')

    fireEvent.click(
      screen.getByRole('button', { name: /Settings/i })
    )

    await screen.findByText('Service health')

    await waitFor(() => {
      const healthCalls = fetchMock.mock.calls.filter(
        (call) => String(call[0]).includes('/health')
      )

      expect(healthCalls.length).toBeGreaterThan(0)
    })

    const initialHealthCalls = fetchMock.mock.calls.filter(
      (call) => String(call[0]).includes('/health')
    ).length

    fireEvent.click(
      screen.getByRole('button', { name: /Check again/i })
    )

    await waitFor(() => {
      const updatedHealthCalls = fetchMock.mock.calls.filter(
        (call) => String(call[0]).includes('/health')
      ).length

      expect(updatedHealthCalls).toBeGreaterThan(initialHealthCalls)
    })
  })
})
