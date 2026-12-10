"""HTTP-сервис репетитора.

POST /tutor — контракт ТЗ. /trainer/* и страница / — тренажёр сверх ТЗ (app/trainer.py).
Запуск: uvicorn app.server:app --host 0.0.0.0 --port 8000
"""

from pathlib import Path

from fastapi import FastAPI, Response
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict

from app.trainer import make_router
from app.tutor import Tutor

app = FastAPI(title="AI Tutor")
tutor = Tutor()
app.include_router(make_router(tutor))


class TutorRequest(BaseModel):
    model_config = ConfigDict(extra="ignore", coerce_numbers_to_str=True)

    id: str | int | None = None
    subject: str | None = ""
    language: str | None = ""
    task: str
    correct_answer: str | None = ""
    student_answer: str | None = ""


@app.get("/health")
def health():
    return {"status": "ok", "stats": tutor.stats}


@app.get("/", include_in_schema=False)
def page():
    return FileResponse(Path(__file__).parent / "static" / "index.html")


@app.post("/tutor")
def answer(req: TutorRequest, response: Response):
    ans = tutor.answer(req.model_dump())[0]
    if getattr(ans, "template", False):  # правило жюри: ответ не от модели не идёт в замер скорости
        response.headers["X-Tutor-Fallback"] = "1"
    return ans.to_dict()
