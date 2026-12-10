# ADR 0002: Local Docker Stack -> Production AWS Mapping

**Status:** reference architecture

This repo runs locally via `docker compose up` with zero cloud dependencies, while keeping every
seam shaped for a standard internal AWS deployment:

| Local component | Production AWS equivalent | Seam in this repo |
|---|---|---|
| Next.js BFF (`frontend/`) | ECS Fargate service behind EC2 ALB | `frontend/proxy.ts` + `app/api/*` |
| HS256 session cookie (`jose`) | ALB + Microsoft Entra ID OIDC | Replace `verifySession()` in `frontend/lib/session.ts` with ALB `x-amzn-oidc-data` JWT verification |
| FastAPI service (`backend/`) | ECS Fargate service (private subnet) | `backend/app/main.py` |
| `x-api-key` shared secret | Internal service-to-service token / IAM | `backend/app/auth.py` |
| `GeminiProvider` (`app/llm/gemini.py`) | Amazon Bedrock (`converse` API) | Implement `LLMProvider` (`backend/app/llm/base.py`) |
| Synchronous `/ingest` + `/data` volume | S3 upload -> SQS queue -> ECS worker -> S3/vector store | Keep `Ingestor.ingest()` & `HybridStore` contract |
| `LocalHybridStore` | pgvector / Qdrant / OpenSearch | `VECTOR_STORE` switch in `backend/app/index/__init__.py` |
