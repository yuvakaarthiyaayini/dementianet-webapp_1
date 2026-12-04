const STYLES = {
  waiting: 'bg-gray-100 text-gray-600',
  uploading: 'bg-softblue-100 text-softblue-500',
  received: 'bg-softblue-100 text-navy-700',
  processing: 'bg-amber-100 text-amber-700',
  completed: 'bg-teal-50 text-teal-600',
  error: 'bg-red-50 text-red-600',
}

const LABELS = {
  waiting: 'Waiting for upload',
  uploading: 'Uploading',
  received: 'File received',
  processing: 'Processing',
  completed: 'Analysis completed',
  error: 'Error',
}

export default function StatusBadge({ status }) {
  const key = STYLES[status] ? status : 'waiting'
  return (
    <span className={`badge ${STYLES[key]}`}>
      <span className="w-1.5 h-1.5 rounded-full bg-current" />
      {LABELS[key]}
    </span>
  )
}
