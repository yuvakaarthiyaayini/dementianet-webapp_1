import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

// base is set via env so the same build works on GitHub Pages
// (https://<user>.github.io/<repo>/) and on local/other hosting.
export default defineConfig({
  plugins: [react()],
  base: process.env.VITE_BASE_PATH || '/',
  server: {
    port: 5173
  }
})
