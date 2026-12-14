import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';

/**
 * Збірка кладеться в `src/webapp/static`, звідки її віддає FastAPI. Готова
 * збірка входить до репозиторію, тому запуск системи не вимагає Node.
 *
 * У режимі розробки запити до /api проксіюються на бекенд: інакше
 * довелося б або вмикати CORS у бекенді лише для розробки, або збирати
 * фронтенд після кожної зміни.
 */
export default defineConfig({
  plugins: [react()],
  root: __dirname,
  build: {
    outDir: '../static',
    emptyOutDir: true,
    sourcemap: true,
  },
  server: {
    port: 5180,
    proxy: {
      '/api': { target: 'http://127.0.0.1:8010', changeOrigin: true },
    },
  },
});
