import DisclaimerBanner from '../components/DisclaimerBanner.jsx'

const sections = [
  {
    title: '1. Speech-Based Biomarkers',
    body: 'A growing body of research investigates whether patterns in spontaneous speech — such as word-finding difficulty, pauses, and discourse structure — correlate with cognitive status. DementiaNet explores this direction as a research question, not an established diagnostic method.'
  },
  {
    title: '2. Acoustic Feature Analysis',
    body: 'Acoustic properties of voice (pitch, jitter, shimmer, speaking rate, pause duration) are commonly studied signal-processing features in speech research. Extraction of these features is a planned component of the analysis pipeline.'
  },
  {
    title: '3. Paralinguistic Features',
    body: 'Beyond word content, paralinguistic characteristics — rhythm, articulation precision, and prosody — may carry additional signal. This remains an open research area within the project.'
  },
  {
    title: '4. Machine Learning',
    body: 'Classical machine learning classifiers are being evaluated as a baseline approach for mapping extracted features to an experimental screening estimate.'
  },
  {
    title: '5. Deep Learning Representations',
    body: 'Learned embeddings from pretrained speech models represent a possible future direction for the project and are not yet part of the deployed pipeline.'
  },
  {
    title: '6. Model Calibration',
    body: 'Where a calibration method is applied to a model\'s raw output, this platform will clearly label the result as "calibrated" and name the method used. Uncalibrated raw probabilities are never presented as calibrated ones.'
  },
  {
    title: '7. Research Limitations',
    body: 'This project has not undergone clinical validation, peer-reviewed evaluation, or regulatory review. Any results produced by this platform are experimental, may be inaccurate, and must not inform medical decisions.'
  },
]

export default function Research() {
  return (
    <div className="section max-w-3xl">
      <h1 className="text-3xl font-bold text-navy-900">About &amp; Research</h1>
      <p className="text-gray-500 mt-3 leading-relaxed">
        This page explains the motivation and technical framework behind DementiaNet.
        It is intended to set accurate expectations about what the platform does and
        does not do today.
      </p>

      <div className="mt-10 space-y-8">
        {sections.map((s) => (
          <div key={s.title} className="card">
            <h2 className="font-semibold text-navy-900">{s.title}</h2>
            <p className="text-sm text-gray-600 mt-2 leading-relaxed">{s.body}</p>
          </div>
        ))}
      </div>

      <div className="mt-10">
        <DisclaimerBanner />
      </div>
    </div>
  )
}
