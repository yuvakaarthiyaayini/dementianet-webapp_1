import { AlertTriangle } from 'lucide-react'

export default function DisclaimerBanner({ compact = false }) {
  return (
    <div className={`flex items-start gap-3 bg-amber-50 border border-amber-200 text-amber-900 rounded-xl ${compact ? 'p-3 text-xs' : 'p-4 text-sm'}`}>
      <AlertTriangle className="shrink-0 mt-0.5" size={compact ? 14 : 18} />
      <p>
        <strong>Research prototype:</strong> DementiaNet is an experimental research
        tool only. It is <strong>not</strong> a clinically validated diagnostic device
        and must not be used to make medical decisions. Always consult a qualified
        healthcare professional for diagnosis or treatment.
      </p>
    </div>
  )
}
