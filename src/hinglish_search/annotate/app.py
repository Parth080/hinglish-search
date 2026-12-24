"""The local web app: one static page and a small JSON API.

Routes for writing and for judging stay apart. Documents can reach the page only
through ``JudgingDocs``, which refuses until the queries are frozen. So a person
still writing cannot see a document by any route, however they get there, and the
page itself holds no corpus text.

Every route reads the files fresh, so an import or a freeze run in another terminal
shows up on the next request.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field

from hinglish_search.annotate import judging, writing
from hinglish_search.annotate.importer import import_csv
from hinglish_search.annotate.judging import JudgingDocs, Mode
from hinglish_search.annotate.store import POOL_NAME, NotFound, Refused, StageError, Store
from hinglish_search.annotate.topics import topics_for
from hinglish_search.paths import DOCS_PATH, TESTSET_DIR

PAGE = Path(__file__).parent / "static" / "index.html"
WRITE_PAGE = Path(__file__).parent / "static" / "write.html"


class PersonBody(BaseModel):
    pseudonym: str
    grant: bool = False


class CheckBody(BaseModel):
    text: str
    query_id: str | None = None  # the query being edited, which may repeat itself


class EditBody(BaseModel):
    writer: str
    text: str
    tags: list[str] = Field(default_factory=list)


class QueryBody(EditBody):
    topic_id: str | None = None  # None: the writer's own need, not a prompt


class ImportBody(BaseModel):
    content: str
    grants_held: bool = False


class JudgmentBody(BaseModel):
    judge: str
    query_id: str
    doc_id: str
    relevance: Literal[0, 1, 2]
    mode: Mode = "first"


class NoAnswerBody(BaseModel):
    judge: str
    query_id: str


def _says(status: int) -> Callable[[Request, Exception], JSONResponse]:
    """Turn a refusal into a response. Its message is written for the person typing."""

    def handler(_: Request, error: Exception) -> JSONResponse:
        return JSONResponse({"detail": str(error)}, status_code=status)

    return handler


def _add_write_routes(app: FastAPI, store: Store) -> None:
    @app.get("/api/write/setup")
    def write_setup(writer: str) -> dict:
        writer = writing.clean_pseudonym(writer)
        return {
            "topics": [
                {"topic_id": topic.topic_id, "prompt": topic.prompt, "hints": list(topic.hints)}
                for topic in topics_for(writer)
            ],
            "start": len(writing.writer_queries(store, writer)),
            "tags": writing.TAG_LABELS,
        }

    @app.get("/api/write/progress")
    def write_progress() -> dict:
        return writing.progress(store)

    @app.get("/api/write/mine")
    def write_mine(writer: str) -> list[dict]:
        return [
            {
                "query_id": query.query_id,
                "text": query.text,
                "tags": query.tags,
                "situation": query.situation,
            }
            for query in writing.writer_queries(store, writer)
        ]

    @app.post("/api/write/check")
    def write_check(body: CheckBody) -> dict:
        return writing.preview(store, body.text, body.query_id)

    @app.post("/api/write/queries", status_code=201)
    def write_add(body: QueryBody) -> dict:
        query = writing.add_query(store, body.writer, body.text, body.tags, body.topic_id)
        return query.model_dump()

    @app.put("/api/write/queries/{query_id}")
    def write_edit(query_id: str, body: EditBody) -> dict:
        return writing.edit_query(store, body.writer, query_id, body.text, body.tags).model_dump()

    @app.delete("/api/write/queries/{query_id}", status_code=204)
    def write_delete(query_id: str, writer: str) -> None:
        writing.delete_query(store, writer, query_id)

    @app.post("/api/write/import")
    def write_import(body: ImportBody) -> dict:
        report = import_csv(store, body.content, body.grants_held)
        return asdict(report) | {"summary": report.summary()}


def _add_judge_routes(app: FastAPI, store: Store, docs: JudgingDocs) -> None:
    @app.get("/api/judge/next")
    def judge_next(judge: str, mode: Mode = "first") -> dict:
        return judging.next_view(store, docs.get(), judge, mode)

    @app.get("/api/judge/queries/{query_id}")
    def judge_query(query_id: str, judge: str, mode: Mode = "first") -> dict:
        return judging.query_view(store, docs.get(), judge, query_id, mode)

    @app.get("/api/judge/search")
    def judge_search(text: str) -> list[dict]:
        return judging.search_view(docs.get(), text)

    @app.post("/api/judge/judgments")
    def judge_save(body: JudgmentBody) -> dict:
        return judging.save_judgment(
            store, docs.get(), body.judge, body.query_id, body.doc_id, body.relevance, body.mode
        )

    @app.post("/api/judge/no-answer", status_code=204)
    def judge_no_answer(body: NoAnswerBody) -> None:
        judging.mark_no_answer(store, body.judge, body.query_id)

    @app.post("/api/judge/restore", status_code=204)
    def judge_restore(body: NoAnswerBody) -> None:
        judging.restore_query(store, body.query_id)


def create_app(testset_dir: Path = TESTSET_DIR, docs_path: Path = DOCS_PATH) -> FastAPI:
    """Build the app for one test set folder and one corpus file."""
    store = Store(testset_dir)
    docs = JudgingDocs(store, docs_path)

    # The interactive docs load assets from a CDN, and this tool must work offline.
    app = FastAPI(title="Hinglish Search test set", docs_url=None, redoc_url=None, openapi_url=None)
    app.add_exception_handler(Refused, _says(422))
    app.add_exception_handler(StageError, _says(409))
    app.add_exception_handler(NotFound, _says(404))

    @app.get("/", include_in_schema=False)
    def page() -> FileResponse:
        return FileResponse(PAGE, media_type="text/html; charset=utf-8")

    @app.get("/write", include_in_schema=False)
    def write_page() -> FileResponse:
        return FileResponse(WRITE_PAGE, media_type="text/html; charset=utf-8")

    @app.get("/api/state")
    def state() -> dict:
        return {"stage": store.stage(), "pool_ready": store.path(POOL_NAME).exists()}

    @app.post("/api/people")
    def people(body: PersonBody) -> dict:
        return {"pseudonym": writing.sign_in(store, body.pseudonym, body.grant)}

    _add_write_routes(app, store)
    _add_judge_routes(app, store, docs)
    return app
