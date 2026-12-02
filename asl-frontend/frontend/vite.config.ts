import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import tailwindcss from "@tailwindcss/vite";

export default defineConfig({
  plugins: [react(), tailwindcss()],
  server: {
    // Forward API calls to the Python backend (backend/server.py)
    proxy: {
      "/api": "http://localhost:8000",
    },
  },
});
