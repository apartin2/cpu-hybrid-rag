"""Curated self-contained evaluation corpus & Q->doc pairs for retrieval ablation."""

CORPUS: list[dict[str, str]] = [
    {
        "doc_id": "arch-rrf",
        "filename": "architecture-rrf.md",
        "text": (
            "Reciprocal Rank Fusion (RRF) merges ranked lists from dense vector similarity and BM25 "
            "lexical search using 1 / (k + rank) with k=60. Because it relies only on ordinal ranks, "
            "it requires zero score calibration between cosine similarity and BM25 TF-IDF scores."
        ),
    },
    {
        "doc_id": "ocr-tiering",
        "filename": "ocr-tiering.md",
        "text": (
            "Images and scanned PDF pages are first processed locally by Tesseract OCR. Only when "
            "mean word confidence falls below 60 or fewer than 20 characters are extracted does the "
            "pipeline invoke the vision LLM fallback to generate a caption, text, and topical tags."
        ),
    },
    {
        "doc_id": "ocr-cache",
        "filename": "ocr-caching.md",
        "text": (
            "Every extracted image is hashed with SHA-256 before OCR or vision-LLM inference. "
            "Repeated logos, headers, and duplicate figures across multi-page PDFs hit the in-memory "
            "hash cache, preventing redundant API spend and bounding concurrency with a semaphore."
        ),
    },
    {
        "doc_id": "auth-bff",
        "filename": "auth-bff.md",
        "text": (
            "The Next.js middle tier acts as a Backend-for-Frontend (BFF). Browsers authenticate with "
            "an httpOnly HS256 session cookie; the server-side route attaches x-api-key when proxying "
            "to FastAPI. Direct browser calls without the key fail with HTTP 401."
        ),
    },
    {
        "doc_id": "aws-oidc",
        "filename": "aws-ecs-oidc.md",
        "text": (
            "In production on AWS, the EC2 Application Load Balancer terminates TLS via Route 53 and "
            "validates Microsoft Entra ID OIDC tokens before forwarding traffic to ECS Fargate tasks. "
            "Error code ERR_OIDC_403 indicates an expired or missing group claim in the ID token."
        ),
    },
    {
        "doc_id": "upload-safety",
        "filename": "upload-safety.md",
        "text": (
            "Uploads are capped at 50 MB and streamed in 1 MB chunks so oversized payloads abort early "
            "with HTTP 413. File types are verified by magic-byte headers rather than trusting file "
            "extensions, and remote HTML image URLs are never fetched to prevent SSRF."
        ),
    },
    {
        "doc_id": "embeddings-cpu",
        "filename": "embeddings-cpu.md",
        "text": (
            "Dense retrieval runs on CPU using quantized ONNX Runtime via fastembed with "
            "BAAI/bge-small-en-v1.5 (384 dimensions). Model weights are baked into the Docker image "
            "while the vector matrix and chunk JSONL persist on a mounted volume."
        ),
    },
    {
        "doc_id": "mmm-adstock",
        "filename": "mmm-adstock.md",
        "text": (
            "Marketing Mix Modeling (MMM) estimates channel ROI using geometric adstock decay for "
            "carryover effects and Hill saturation curves for diminishing returns. Separating media "
            "elasticity from seasonal baseline demand prevents over-crediting paid search."
        ),
    },
    {
        "doc_id": "survival-churn",
        "filename": "survival-churn.md",
        "text": (
            "Customer churn modeling with survival analysis uses Kaplan-Meier curves for cohort "
            "retention and Cox Proportional Hazards for covariate hazard ratios. Right-censoring "
            "properly accounts for active subscribers who have not yet renewed."
        ),
    },
    {
        "doc_id": "attendance-forecast",
        "filename": "attendance-forecast.md",
        "text": (
            "Event attendance forecasting combines historical ticket pace, day-of-week seasonality, "
            "opponent/field strength, and local weather forecasts. Temporal cross-validation prevents "
            "future leakage when evaluating lead-time error."
        ),
    },
    {
        "doc_id": "sqs-s3-ingest",
        "filename": "async-sqs-s3.md",
        "text": (
            "For high-volume asynchronous ingestion, raw documents land in Amazon S3, triggering an "
            "SQS event consumed by worker containers. Processed feature tables and metadata sync to "
            "Redshift for downstream analytics and model training."
        ),
    },
    {
        "doc_id": "nist-rmf",
        "filename": "nist-ai-100-1.md",
        "text": (
            "Reference document NIST-AI-100-1 defines the AI Risk Management Framework across four "
            "core functions: Govern, Map, Measure, and Manage. Traceable document provenance and "
            "deterministic retrieval guardrails support the Measure function."
        ),
    },
]

# Mix of lexical (exact terms/codes) and semantic (paraphrase) queries.
QUERIES: list[dict[str, str]] = [
    {"query": "why avoid score normalization when merging search rankings?", "expected_doc": "arch-rrf"},
    {"query": "what constant k does RRF use?", "expected_doc": "arch-rrf"},
    {"query": "when does the pipeline fall back from Tesseract to a vision model?", "expected_doc": "ocr-tiering"},
    {"query": "OCR confidence threshold 60 and 20 chars", "expected_doc": "ocr-tiering"},
    {"query": "how do we avoid paying twice for repeated logos in a PDF?", "expected_doc": "ocr-cache"},
    {"query": "SHA-256 image hash cache semaphore", "expected_doc": "ocr-cache"},
    {"query": "how are backend API keys hidden from the browser?", "expected_doc": "auth-bff"},
    {"query": "httpOnly HS256 cookie x-api-key", "expected_doc": "auth-bff"},
    {"query": "what does ERR_OIDC_403 mean on the load balancer?", "expected_doc": "aws-oidc"},
    {"query": "Entra ID OIDC validation on EC2 ALB", "expected_doc": "aws-oidc"},
    {"query": "how does the server block disguised executables and SSRF?", "expected_doc": "upload-safety"},
    {"query": "50 MB streaming upload HTTP 413 magic-byte", "expected_doc": "upload-safety"},
    {"query": "which ONNX embedding model runs on CPU?", "expected_doc": "embeddings-cpu"},
    {"query": "BAAI/bge-small-en-v1.5 384 dimensions", "expected_doc": "embeddings-cpu"},
    {"query": "how does MMM handle diminishing returns and carryover?", "expected_doc": "mmm-adstock"},
    {"query": "Hill saturation curves geometric adstock", "expected_doc": "mmm-adstock"},
    {"query": "how to model active subscribers who have not churned yet?", "expected_doc": "survival-churn"},
    {"query": "Kaplan-Meier Cox Proportional Hazards right-censoring", "expected_doc": "survival-churn"},
    {"query": "what inputs drive event ticket demand predictions?", "expected_doc": "attendance-forecast"},
    {"query": "what are the four functions in NIST-AI-100-1?", "expected_doc": "nist-rmf"},
    {"query": "how do S3 uploads trigger Redshift training pipelines?", "expected_doc": "sqs-s3-ingest"},
]
