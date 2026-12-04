import { useState } from 'react'
import { Users, FlaskConical, LifeBuoy, Mail, Send, CheckCircle2, AlertCircle } from 'lucide-react'
import DisclaimerBanner from '../components/DisclaimerBanner.jsx'

const EMAIL_RE = /^[^\s@]+@[^\s@]+\.[^\s@]+$/

const contactSections = [
  { icon: Users, title: 'Project Team', body: 'DementiaNet research and engineering team. Team member names and roles will be listed here as the project is formally introduced.' },
  { icon: FlaskConical, title: 'Research Enquiries', body: 'For questions about the research methodology, acoustic biomarkers, or model approach, use the form below with subject "Research Enquiry".' },
  { icon: LifeBuoy, title: 'Technical Support', body: 'For issues using the platform (uploads, recording, or results not loading), use the form below with subject "Technical Support".' },
  { icon: Mail, title: 'Email Contact', body: 'A dedicated project email address has not been configured yet. Placeholder: contact@dementianet.example — update once a real address is available.' },
]

export default function Contact() {
  const [form, setForm] = useState({ name: '', email: '', subject: '', message: '' })
  const [errors, setErrors] = useState({})
  const [submitState, setSubmitState] = useState('idle') // idle | submitting | sent | error

  const onChange = (field) => (e) => {
    setForm((f) => ({ ...f, [field]: e.target.value }))
    setErrors((prev) => ({ ...prev, [field]: undefined }))
  }

  const validate = () => {
    const next = {}
    if (!form.name.trim()) next.name = 'Full name is required.'
    if (!form.email.trim()) next.email = 'Email address is required.'
    else if (!EMAIL_RE.test(form.email.trim())) next.email = 'Enter a valid email address.'
    if (!form.subject.trim()) next.subject = 'Subject is required.'
    if (!form.message.trim()) next.message = 'Message is required.'
    else if (form.message.trim().length < 10) next.message = 'Message should be at least 10 characters.'
    setErrors(next)
    return Object.keys(next).length === 0
  }

  const onSubmit = async (e) => {
    e.preventDefault()
    if (!validate()) return

    setSubmitState('submitting')

    // NOTE: No backend email service is currently configured for this
    // form. This platform's FastAPI backend only exposes /health,
    // /model-info, /predict, /assessment, and /report endpoints — there
    // is no /contact endpoint yet. Until one is added (e.g. forwarding
    // to an email service or storing enquiries in the database), this
    // form cannot actually deliver messages anywhere.
    //
    // To wire this up for real: add a POST /contact route to the
    // backend that sends an email (e.g. via SMTP or a transactional
    // email API) or persists the enquiry, then replace this block with
    // a call through src/services/api.js.
    setTimeout(() => {
      setSubmitState('error')
    }, 600)
  }

  return (
    <div className="section max-w-3xl">
      <h1 className="text-3xl font-bold text-navy-900">Contact</h1>
      <p className="text-gray-500 mt-3 leading-relaxed">
        DementiaNet is a research project exploring speech and acoustic biomarkers for
        experimental dementia screening research. Use the details and form below to reach
        the project team.
      </p>

      <div className="grid sm:grid-cols-2 gap-5 mt-8">
        {contactSections.map((s) => (
          <div key={s.title} className="card">
            <div className="flex items-center gap-3 mb-2">
              <span className="w-9 h-9 rounded-lg bg-softblue-50 text-navy-700 flex items-center justify-center shrink-0">
                <s.icon size={18} />
              </span>
              <h2 className="font-semibold text-navy-900 text-sm">{s.title}</h2>
            </div>
            <p className="text-sm text-gray-500 leading-relaxed">{s.body}</p>
          </div>
        ))}
      </div>

      <div className="card mt-8">
        <h2 className="font-semibold text-navy-900 mb-5">Send a Message</h2>

        <form onSubmit={onSubmit} noValidate className="space-y-5">
          <div className="grid sm:grid-cols-2 gap-5">
            <Field label="Full Name" error={errors.name}>
              <input
                type="text"
                value={form.name}
                onChange={onChange('name')}
                className={inputClass(errors.name)}
                placeholder="Jane Doe"
              />
            </Field>
            <Field label="Email Address" error={errors.email}>
              <input
                type="email"
                value={form.email}
                onChange={onChange('email')}
                className={inputClass(errors.email)}
                placeholder="jane@example.com"
              />
            </Field>
          </div>

          <Field label="Subject" error={errors.subject}>
            <input
              type="text"
              value={form.subject}
              onChange={onChange('subject')}
              className={inputClass(errors.subject)}
              placeholder="Research Enquiry"
            />
          </Field>

          <Field label="Message" error={errors.message}>
            <textarea
              rows={5}
              value={form.message}
              onChange={onChange('message')}
              className={inputClass(errors.message)}
              placeholder="How can we help?"
            />
          </Field>

          <button type="submit" disabled={submitState === 'submitting'} className="btn-primary">
            <Send size={16} /> {submitState === 'submitting' ? 'Sending…' : 'Submit'}
          </button>

          {submitState === 'sent' && (
            <div className="flex items-start gap-2 text-sm text-teal-700 bg-teal-50 border border-teal-100 rounded-xl p-4">
              <CheckCircle2 size={16} className="shrink-0 mt-0.5" />
              Message sent successfully.
            </div>
          )}
          {submitState === 'error' && (
            <div className="flex items-start gap-2 text-sm text-amber-800 bg-amber-50 border border-amber-200 rounded-xl p-4">
              <AlertCircle size={16} className="shrink-0 mt-0.5" />
              This form is not yet connected to a backend email service, so your message was
              not actually delivered. Email delivery requires adding a <code>POST /contact</code>{' '}
              endpoint to the backend. Please reach out via the contact details above in the
              meantime.
            </div>
          )}
        </form>
      </div>

      <div className="mt-8">
        <DisclaimerBanner compact />
      </div>
    </div>
  )
}

function inputClass(error) {
  return `w-full rounded-xl border px-4 py-2.5 text-sm text-navy-900 placeholder:text-gray-400 focus:outline-none focus:ring-2 focus:ring-teal-500/40 ${
    error ? 'border-red-300' : 'border-gray-200'
  }`
}

function Field({ label, error, children }) {
  return (
    <label className="block">
      <span className="text-sm font-medium text-navy-900">{label}</span>
      <div className="mt-1.5">{children}</div>
      {error && <span className="text-xs text-red-600 mt-1 block">{error}</span>}
    </label>
  )
}
