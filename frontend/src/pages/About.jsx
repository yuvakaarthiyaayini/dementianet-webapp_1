import { Target, Lightbulb, FlaskConical, ListChecks } from 'lucide-react'
import DisclaimerBanner from '../components/DisclaimerBanner.jsx'

const sections = [
  {
    icon: FlaskConical,
    title: 'Project Overview',
    body: 'DementiaNet is a research initiative investigating whether speech and acoustic patterns can serve as an experimental signal for dementia-related cognitive screening research. This platform provides the infrastructure to collect voice recordings, route them through an analysis pipeline, and present structured, transparent results for research and demonstration purposes.',
  },
  {
    icon: Target,
    title: 'Objectives',
    body: 'The project aims to: (1) build a reliable, privacy-conscious pipeline for collecting speech recordings; (2) provide a clean, replaceable interface for integrating acoustic and machine-learning based analysis; and (3) present any resulting research output honestly, with clear disclaimers distinguishing experimental findings from clinical conclusions.',
  },
  {
    icon: Lightbulb,
    title: 'Motivation',
    body: 'Changes in speech — including pauses, word-finding difficulty, and acoustic qualities of voice — are an active area of cognitive health research. DementiaNet exists to explore this question through accessible, well-engineered tooling, while being explicit that this is early-stage research rather than an established diagnostic method.',
  },
  {
    icon: ListChecks,
    title: 'Expected Outcomes',
    body: 'In its current form, this platform delivers the website, API, and data pipeline needed to collect and process voice recordings. As the research progresses, a trained model can be integrated behind the existing API without changing how users interact with the site. Any future performance claims will be documented transparently alongside their evaluation methodology.',
  },
]

export default function About() {
  return (
    <div className="section max-w-3xl">
      <h1 className="text-3xl font-bold text-navy-900">About DementiaNet</h1>
      <p className="text-gray-500 mt-3 leading-relaxed">
        A research project exploring voice as a potential window into cognitive health —
        and the engineering behind building that research responsibly.
      </p>

      <div className="mt-10 space-y-6">
        {sections.map((s) => (
          <div key={s.title} className="card">
            <div className="flex items-center gap-3 mb-2">
              <span className="w-10 h-10 rounded-lg bg-softblue-50 text-navy-700 flex items-center justify-center shrink-0">
                <s.icon size={20} />
              </span>
              <h2 className="font-semibold text-navy-900">{s.title}</h2>
            </div>
            <p className="text-sm text-gray-600 leading-relaxed">{s.body}</p>
          </div>
        ))}
      </div>

      <div className="mt-10">
        <DisclaimerBanner />
      </div>
    </div>
  )
}
