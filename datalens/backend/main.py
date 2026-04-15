import io
import uuid
import tempfile
from pathlib import Path
from typing import Optional

import pandas as pd
from fastapi import FastAPI, File, UploadFile, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from analyzer import EDAAnalyzer

app = FastAPI(title="DataLens API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

MAX_FILE_SIZE = 50 * 1024 * 1024  # 50MB

# In-memory store for uploaded dataframes (keyed by session_id)
_dataframe_store: dict[str, pd.DataFrame] = {}


class PreviewResponse(BaseModel):
    session_id: str
    filename: str
    rows: int
    columns: int
    file_size_kb: float
    column_types: dict[str, str]
    preview: list[dict]


def _read_file(content: bytes, filename: str) -> pd.DataFrame:
    """Parse CSV or XLSX bytes into a DataFrame."""
    suffix = Path(filename).suffix.lower()
    if suffix == ".csv":
        try:
            return pd.read_csv(io.BytesIO(content))
        except Exception as e:
            raise HTTPException(status_code=422, detail=f"Failed to parse CSV: {e}")
    elif suffix in (".xlsx", ".xls"):
        try:
            return pd.read_excel(io.BytesIO(content))
        except Exception as e:
            raise HTTPException(status_code=422, detail=f"Failed to parse Excel: {e}")
    else:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file format '{suffix}'. Only .csv and .xlsx are accepted.",
        )


@app.post("/upload", response_model=PreviewResponse)
async def upload_file(file: UploadFile = File(...)):
    """
    Accept a CSV or XLSX file, return first 20 rows + metadata.
    A session_id is returned so the client can reference this data for /analyze.
    """
    # Validate content type heuristically via filename
    allowed_suffixes = {".csv", ".xlsx", ".xls"}
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in allowed_suffixes:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid file type. Allowed: {', '.join(allowed_suffixes)}",
        )

    content = await file.read()

    if len(content) == 0:
        raise HTTPException(status_code=422, detail="Uploaded file is empty.")

    if len(content) > MAX_FILE_SIZE:
        raise HTTPException(
            status_code=413,
            detail=f"File too large ({len(content) / 1024 / 1024:.1f} MB). Max allowed: 50 MB.",
        )

    df = _read_file(content, file.filename)

    if df.empty or len(df) == 0:
        raise HTTPException(status_code=422, detail="File contains no data rows.")

    # Classify column types
    analyzer = EDAAnalyzer(df)
    col_types = analyzer.classify_columns()

    session_id = str(uuid.uuid4())
    _dataframe_store[session_id] = df

    preview_records = df.head(20).fillna("").astype(str).to_dict(orient="records")

    return PreviewResponse(
        session_id=session_id,
        filename=file.filename,
        rows=len(df),
        columns=len(df.columns),
        file_size_kb=round(len(content) / 1024, 1),
        column_types=col_types,
        preview=preview_records,
    )


@app.post("/analyze")
async def analyze_dataset(session_id: str, dataset_name: Optional[str] = "Dataset"):
    """
    Run the full EDA pipeline on a previously uploaded file.
    Returns summary, charts (Plotly JSON), statistics, and AI insights.
    """
    df = _dataframe_store.get(session_id)
    if df is None:
        raise HTTPException(
            status_code=404,
            detail="Session not found. Please upload the file again.",
        )

    analyzer = EDAAnalyzer(df, dataset_name=dataset_name)
    result = await analyzer.run_full_analysis()

    # Clean up memory after analysis
    del _dataframe_store[session_id]

    return JSONResponse(content=result)


@app.get("/health")
def health():
    return {"status": "ok"}
