from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse

from app.api import router

WEB_DIR = Path(__file__).resolve().parents[2] / "web"

app = FastAPI(title="EpiNet")
app.include_router(router)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    return FileResponse(WEB_DIR / "index.html")
