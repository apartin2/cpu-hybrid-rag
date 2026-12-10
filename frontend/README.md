# Frontend (Next.js 16 + TypeScript)

Next.js is both the UI and the middle tier (BFF). The browser never talks to FastAPI or sees its API key.

- `proxy.ts` (Next 16's replacement for `middleware.ts`): auth layer. Every page and `/api/*` route except
  `/login` and `/api/login` requires a signed, httpOnly session cookie (HS256 JWT via `jose`).
- `app/api/login`: checks `APP_USERNAME` / `APP_PASSWORD` with a constant-time compare and sets the cookie.
- `app/api/ingest`: checks the 50 MB limit, streams the multipart body to FastAPI, validates the response.
- `app/api/query`: validates the request with zod, forwards with the server-side `BACKEND_API_KEY`, validates the response.
- `lib/contracts.ts`: zod schemas mirroring `backend/app/schemas.py`. A backend change that breaks the
  contract fails at the BFF with a 502 instead of silently breaking the UI.

## Run
```bash
cp .env.example .env.local     # set SESSION_SECRET (32+ chars), APP_PASSWORD, BACKEND_API_KEY (= backend API_KEY)
npm install && npm run dev     # http://localhost:3000, backend must be running on :8000
```
Or from the repo root: `docker compose up --build`.

## TODO
- Generate `lib/contracts.ts` from the backend's OpenAPI schema instead of mirroring by hand.
- Swap the single-user credential for Auth.js (GitHub/OAuth) if you want per-user identity.
- Rate limiting on `/api/login`; Playwright smoke test.
