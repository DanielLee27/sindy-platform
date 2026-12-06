import react from '@vitejs/plugin-react'
import { defineConfig } from 'vite'

// The dev server forwards /api to the FastAPI backend, so the browser talks
// to a single origin (no CORS) and the frontend code just calls "/api/...".
// API_PORT picks the backend port when 8000 is taken by something else.
const apiPort = process.env.API_PORT ?? '8000'

export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    proxy: {
      '/api': `http://127.0.0.1:${apiPort}`,
      // the API's own pages, so the "API docs" link works from the dev server too
      '/docs': `http://127.0.0.1:${apiPort}`,
      '/openapi.json': `http://127.0.0.1:${apiPort}`,
    },
  },
})
