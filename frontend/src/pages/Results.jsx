import { useEffect, useState } from 'react'
import { Link, useParams } from 'react-router-dom'
import { Loader2, AlertCircle, FileText, Download, RotateCcw, Activity } from 'lucide-react'
import StatusBadge from '../components/StatusBadge.jsx'
import DisclaimerBanner from '../components/DisclaimerBanner.jsx'
import { getAssessment, getReportDownloadUrl } from '../services/api.js'

export default function Results() {
  const { assessmentId } = useParams()
  const [data, setData] = useState(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState(null)

  useEffect(() => {
    let cancelled = false
    async function load() {
      try {
        const result = await getAssessment(assessmentId)
        if (!cancelled) setData(result)
      } catch (err) {
        if (!cancelled) setError('Unable to load this assessment. It may not exist or the backend is unavailable.')
      } finally {
        if (!cancelled) setLoading(false)
      }
    }
    load()
    return () => { cancelled = true }
  }, [assessmentId])

  if (loading) {
    return (
      <div className="section flex items-center gap-2 text-gray-500">
        <Loader2 className="animate-spin" size={18} /> Loading assessment…
      </div>
    )
  }

  if (error || !data) {
    return (
      <div className="section max-w-xl">
        <div className="flex items-start gap-2 text-sm text-red-700 bg-red-50 border border-red-100 rounded-xl p-4">
          <AlertCircle size={16} className="shrink-0 mt-0.5" />
          {error || 'Assessment not found.'}
        </div>
        <Link to="/assessment" className="btn-secondary mt-6 inline-flex">New Assessment</Link>
      </div>
    )
  }

  const {
    id, status, created_at, model_name, model_version,
    prediction, raw_probability, calibrated_probability,
    inference_mode, disclaimer,
  } = data

  const isPositive = prediction && prediction.toLowerCase().includes('detected') &&
    !prediction.toLowerCase().includes('no ')

  return (
    <div className="section max-w-3xl">
      <div className="flex items-center justify-between flex-wrap gap-3">
        <div>
          <h1 className="text-3xl font-bold text-navy-900">Results Dashboard</h1>
          <p className="text-gray-400 text-sm mt-1">Assessment ID: {id}</p>
        </div>
        <StatusBadge status={status} />
      </div>

      {inference_mode === 'mock' && (
        <div className="mt-4 badge bg-amber-100 text-amber-800">
          <Activity size={12} /> Mock / Demonstration Output
        </div>
      )}

      <div className="mt-6 card">
        <div className="grid sm:grid-cols-2 gap-6 text-sm">
          <div>
            <p className="text-gray-400">Assessment Date</p>
            <p className="font-medium text-navy-900 mt-1">{new Date(created_at).toLocaleString()}</p>
          </div>
          <div>
            <p className="text-gray-400">Model</p>
            <p className="font-medium text-navy-900 mt-1">{model_name} ({model_version})</p>
          </div>
        </div>

        <div className="mt-8 text-center py-8 rounded-xl bg-gray-50 border border-gray-100">
          <p className="text-xs uppercase tracking-wide text-gray-400 mb-2">Research Screening Estimate</p>
          <p className={`text-2xl font-bold ${isPositive ? 'text-amber-700' : 'text-teal-700'}`}>
            {prediction || 'Not available'}
          </p>
          {calibrated_probability != null && (
            <p className="text-sm text-gray-500 mt-2">
              Calibrated probability: <strong>{(calibrated_probability * 100).toFixed(1)}%</strong>
            </p>
          )}
          {calibrated_probability == null && raw_probability != null && (
            <p className="text-sm text-gray-400 mt-2">
              Raw model output: {(raw_probability * 100).toFixed(1)}% (uncalibrated)
            </p>
          )}
        </div>

        <div className="mt-6">
          <DisclaimerBanner compact />
          {disclaimer && (
            <p className="text-xs text-gray-400 mt-3 italic">{disclaimer}</p>
          )}
        </div>
      </div>

      <div className="mt-6 flex flex-wrap gap-3">
        <Link to={`/report/${id}`} className="btn-secondary">
          <FileText size={16} /> View Report
        </Link>
        <a href={getReportDownloadUrl(id)} className="btn-teal">
          <Download size={16} /> Download PDF
        </a>
        <Link to="/assessment" className="btn-secondary">
          <RotateCcw size={16} /> New Assessment
        </Link>
      </div>
    </div>
  )
}
