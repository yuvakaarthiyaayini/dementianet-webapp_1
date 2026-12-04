import { useEffect, useState } from 'react'
import { useParams, Link } from 'react-router-dom'
import { Loader2, AlertCircle, Download, AudioWaveform } from 'lucide-react'
import { getAssessment, getReportDownloadUrl } from '../services/api.js'

export default function Report() {
  const { assessmentId } = useParams()
  const [data, setData] = useState(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState(null)

  useEffect(() => {
    let cancelled = false
    getAssessment(assessmentId)
      .then((d) => !cancelled && setData(d))
      .catch(() => !cancelled && setError('Unable to load report data.'))
      .finally(() => !cancelled && setLoading(false))
    return () => { cancelled = true }
  }, [assessmentId])

  if (loading) {
    return <div className="section flex items-center gap-2 text-gray-500"><Loader2 className="animate-spin" size={18} /> Loading report…</div>
  }
  if (error || !data) {
    return (
      <div className="section max-w-xl">
        <div className="flex items-start gap-2 text-sm text-red-700 bg-red-50 border border-red-100 rounded-xl p-4">
          <AlertCircle size={16} className="shrink-0 mt-0.5" /> {error}
        </div>
      </div>
    )
  }

  const {
    id, created_at, filename, model_name, model_version,
    status, prediction, calibrated_probability, inference_mode,
  } = data

  return (
    <div className="section max-w-3xl">
      <div className="card">
        <div className="flex items-center justify-between border-b border-gray-100 pb-6">
          <div className="flex items-center gap-2 font-bold text-navy-900 text-lg">
            <AudioWaveform className="text-teal-500" size={20} /> DementiaNet
          </div>
          <span className="text-xs text-gray-400">Research Report</span>
        </div>

        <dl className="grid sm:grid-cols-2 gap-6 text-sm mt-6">
          <Field label="Assessment ID" value={id} />
          <Field label="Date & Time" value={new Date(created_at).toLocaleString()} />
          <Field label="Uploaded Filename" value={filename} />
          <Field label="Processing Status" value={status} />
          <Field label="Model" value={`${model_name} (${model_version})`} />
          <Field label="Inference Mode" value={inference_mode} />
        </dl>

        <div className="mt-8 p-6 rounded-xl bg-gray-50 border border-gray-100 text-center">
          <p className="text-xs uppercase tracking-wide text-gray-400">Experimental Result</p>
          <p className="text-xl font-bold text-navy-900 mt-2">{prediction}</p>
          {calibrated_probability != null && (
            <p className="text-sm text-gray-500 mt-1">
              Calibrated probability: {(calibrated_probability * 100).toFixed(1)}%
            </p>
          )}
        </div>

        <div className="mt-8 text-xs text-gray-500 leading-relaxed space-y-2">
          <p><strong>Research limitations:</strong> This output is produced by an experimental research
          pipeline and has not been clinically validated. It is not diagnostic and should never
          replace professional medical evaluation.</p>
          <p><strong>Disclaimer:</strong> DementiaNet is a research prototype. Results are for research
          and demonstration purposes only.</p>
        </div>

        <div className="mt-8 flex gap-3">
          <a href={getReportDownloadUrl(id)} className="btn-teal">
            <Download size={16} /> Download PDF
          </a>
          <Link to={`/results/${id}`} className="btn-secondary">Back to Results</Link>
        </div>
      </div>
    </div>
  )
}

function Field({ label, value }) {
  return (
    <div>
      <dt className="text-gray-400">{label}</dt>
      <dd className="font-medium text-navy-900 mt-1">{value ?? '—'}</dd>
    </div>
  )
}
