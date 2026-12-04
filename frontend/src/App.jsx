import { Routes, Route } from 'react-router-dom'
import Navbar from './components/Navbar.jsx'
import Footer from './components/Footer.jsx'
import Home from './pages/Home.jsx'
import Assessment from './pages/Assessment.jsx'
import Results from './pages/Results.jsx'
import Report from './pages/Report.jsx'
import Research from './pages/Research.jsx'
import About from './pages/About.jsx'
import Technology from './pages/Technology.jsx'
import Contact from './pages/Contact.jsx'

export default function App() {
  return (
    <div className="flex flex-col min-h-screen">
      <Navbar />
      <main className="flex-1">
        <Routes>
          <Route path="/" element={<Home />} />
          <Route path="/about" element={<About />} />
          <Route path="/technology" element={<Technology />} />
          <Route path="/research" element={<Research />} />
          <Route path="/contact" element={<Contact />} />
          <Route path="/assessment" element={<Assessment />} />
          <Route path="/results/:assessmentId" element={<Results />} />
          <Route path="/report/:assessmentId" element={<Report />} />
          <Route path="*" element={<NotFound />} />
        </Routes>
      </main>
      <Footer />
    </div>
  )
}

function NotFound() {
  return (
    <div className="section text-center">
      <h1 className="text-3xl font-bold text-navy-900">404 — Page not found</h1>
      <p className="text-gray-500 mt-2">The page you are looking for does not exist.</p>
    </div>
  )
}
