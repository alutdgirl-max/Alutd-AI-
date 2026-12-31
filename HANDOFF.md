# Client Handoff — Setup Guide

This AI server (FastAPI) powers the ALUTD buyer & seller chatbots, image
analysis, recommendations, virtual try-on, and video generation. To run it on
the client's own accounts, set up the services below and fill in `.env`.

> Copy `.env` to the server manually (it is gitignored and NOT in the repo).
> Never commit `.env` or any `*.json` service-account key.

---

## 1. Required services

### 1.1 OpenAI  (REQUIRED — core AI)
Powers buyer chat, seller chat, image analysis, description enhancement,
brand identification, and the OpenAI try-on option.
Speech-to-text uses **local Whisper** (no OpenAI key) but needs **ffmpeg**
on PATH (`winget install Gyan.FFmpeg` on Windows; Docker image already includes it).
- Create an account → **platform.openai.com** → add billing.
- Create an API key.
- `OPENAI_API_KEY=sk-...`

### 1.2 PostgreSQL database  (REQUIRED)
Stores conversations, the visual-search index, and prompt presets.
- Provision Postgres (AWS RDS, Supabase, Neon, or self-hosted).
- Tables are **auto-created on first startup** — no manual migration.
- `DB_HOST`, `DB_PORT` (5432), `DB_NAME`, `DB_USER`, `DB_PASSWORD`

### 1.3 AWS S3  (REQUIRED — media storage)
Stores generated images, try-on results, and videos.
- Create an S3 bucket.
- Create an IAM user with `s3:PutObject` / `s3:GetObject` on the bucket; make
  objects publicly readable (or front with CloudFront).
- `AWS_REGION`, `AWS_S3_BUCKET`, `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`
- `AWS_S3_FOLDER` (e.g. `media`), `AWS_S3_SELLER_PROFILE_PREFIX` (e.g. `seller-profiles`)

### 1.4 ALUTD backend + JWT auth  (REQUIRED)
This server calls the ALUTD backend (listings, brands, categories, users,
addresses) and verifies every request's Bearer token against the backend's
JWKS. The client's backend must be running.
- `SELLER_API_BASE_URL` = backend base URL (e.g. `https://api.alutd.com`)
- `ALUTD_API_BASE_URL`   = same backend base URL
- `JWT_JWKS_URL`         = backend JWKS endpoint (e.g. `https://api.alutd.com/api/.well-known/jwks.json`)

---

## 2. AI backends — pick per feature

Both try-on and video are **provider-selectable**. Choose based on what the
client wants to sign up for.

### Try-on  (`TRYON_PROVIDER`)
- `openai`  → uses OpenAI `gpt-image-1` (needs only `OPENAI_API_KEY`). **Simplest.**
- `vertex`  → Google Vertex `virtual-try-on-001` (needs Google setup below).

### Video  (`VIDEO_PROVIDER`)
- `gemini`    → Google AI Studio Veo (needs `GEMINI_API_KEY` + prepaid credits).
- `replicate` → Replicate image→video (needs `REPLICATE_API_TOKEN`, `REPLICATE_VIDEO_MODEL`).
- `veo`       → Google Vertex Veo (allowlist-gated; usually not available on new projects).

### 2.1 Google Cloud  (only if using `vertex` try-on or `gemini`/`veo` video)
1. Create a GCP project; **enable the Vertex AI API** (`aiplatform.googleapis.com`).
2. **Upgrade billing to a full paid account** (free-trial credit does NOT cover Veo).
3. Create a **service account** with role **Vertex AI User** (`roles/aiplatform.user`)
   — add **Storage Object Admin** too if using Veo. Create a **JSON key**, download it,
   copy it to the server.
   - If the org blocks key creation, either disable the org policy
     `iam.disableServiceAccountKeyCreation` (both the legacy and `iam.managed.*`
     constraints), or use `gcloud auth application-default login` (the code falls
     back to ADC when no key file is present).
4. For **video via Gemini**: create an API key at **aistudio.google.com/apikey**
   for the same project, then **AI Studio → Billing → Buy credits** ($10 min).
   The Gemini prepaid wallet is SEPARATE from Google Cloud credits.
   - `GEMINI_API_KEY=AIza...` (or the AI Studio key), `GEMINI_VEO_MODEL=veo-3.1-fast-generate-preview`
5. `GOOGLE_APPLICATION_CREDENTIALS=your-key.json`, `GCP_PROJECT_ID=...`, `GCP_LOCATION=us-central1`

### 2.2 Replicate  (only if using `replicate` video)
- Sign up at **replicate.com** → **account/api-tokens** → create a token.
- `REPLICATE_API_TOKEN=r8_...`, `REPLICATE_VIDEO_MODEL=minimax/video-01`

---

## 3. Recommended demo config (no Google needed)

```
TRYON_PROVIDER=openai
VIDEO_PROVIDER=replicate
```
Then the client only needs: OpenAI + Replicate + S3 + Postgres + backend.

## Full Google config (what this project currently uses)
```
TRYON_PROVIDER=vertex
VIDEO_PROVIDER=gemini
GOOGLE_APPLICATION_CREDENTIALS=service-account-key.json
GCP_PROJECT_ID=...
GCP_LOCATION=us-central1
GEMINI_API_KEY=...
GEMINI_VEO_MODEL=veo-3.1-fast-generate-preview
```

---

## 4. Run

- Python **3.10**. Install deps: `pip install -r requirements.txt`
  (first run downloads torch, ResNet50, and the rembg model — large).
- Start: `uvicorn main:app --host 0.0.0.0 --port 8000`
- Or Docker: `docker compose up --build` (entry: `uvicorn main:app`).
- Docs at `/docs`. Health check at `/` (the only public routes; everything
  else needs a Bearer token).

## 5. Handoff checklist
- [ ] `OPENAI_API_KEY`
- [ ] Postgres reachable + `DB_*` set
- [ ] S3 bucket + IAM keys + `AWS_*` set
- [ ] Backend URLs + `JWT_JWKS_URL` set (points at the client's backend)
- [ ] Try-on provider chosen (+ its credentials)
- [ ] Video provider chosen (+ its credentials / credits)
- [ ] `.env` and any `*.json` key copied to the server (NOT via git)
