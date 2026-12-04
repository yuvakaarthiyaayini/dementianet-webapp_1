const STATUS_STYLES = {
  implemented: 'bg-teal-50 text-teal-600',
  planned: 'bg-gray-100 text-gray-500',
  experimental: 'bg-amber-100 text-amber-700',
}

const STATUS_LABELS = {
  implemented: 'Implemented',
  planned: 'Planned',
  experimental: 'Experimental',
}

export default function TechCard({ icon: Icon, title, description, status = 'planned' }) {
  return (
    <div className="card">
      <div className="flex items-start justify-between gap-3">
        <span className="w-10 h-10 rounded-lg bg-navy-900 text-teal-400 flex items-center justify-center shrink-0">
          <Icon size={20} />
        </span>
        <span className={`badge ${STATUS_STYLES[status] || STATUS_STYLES.planned}`}>
          {STATUS_LABELS[status] || STATUS_LABELS.planned}
        </span>
      </div>
      <h3 className="font-semibold text-navy-900 mt-4">{title}</h3>
      <p className="text-sm text-gray-500 mt-2 leading-relaxed">{description}</p>
    </div>
  )
}
