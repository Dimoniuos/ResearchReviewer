import argparse
import json
import logging
import os
import re
import secrets
import sqlite3
from http.client import HTTPException
from http.cookies import CookieError, SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.error import URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

from researchreviewer.memory import DEFAULT_PATH, Memory, model_preferences
from researchreviewer.safety import has_instruction_override

WEB_ROOT = Path(__file__).resolve().with_name("web")
LOGGER = logging.getLogger("researchreviewer")
COOKIE_NAME = "researchreviewer_id"
MAX_CLAIM_LENGTH = 2_000
MAX_REQUEST_SIZE = 32_000
MAX_RESPONSE_SIZE = 1_000_000
UPSTREAM_TIMEOUT = 90
DEMO_CLAIM = "В пробном эксперименте средний результат группы A выше, чем группы B."
LIVE_EXAMPLE = "На сколько процентных пунктов Single DPR опережает BM25 для NQ в top-20 по таблице 2 статьи Dense Passage Retrieval?"

ASSETS = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/app.css": ("app.css", "text/css; charset=utf-8"),
    "/app.js": ("app.js", "text/javascript; charset=utf-8"),
    "/demo-source.txt": ("demo-source.txt", "text/plain; charset=utf-8"),
}


class AnalysisError(Exception):
    def __init__(self, status, message, *, sources=None):
        super().__init__(message)
        self.status = status
        self.sources = sources


class AnalysisService:
    def __init__(self, api_url):
        self.api_url = api_url

    @property
    def demo(self):
        return not self.api_url

    def check_claim(self, claim, preferences=None):
        if self.demo:
            if claim.rstrip(".?!").casefold() != DEMO_CLAIM.rstrip(".").casefold():
                raise AnalysisError(422, "В деморежиме доступен только пример из интерфейса.")
            return {
                "answer": (
                    "Да. В демонстрационной таблице средний результат группы A — 12, "
                    "а группы B — 10. Разница составляет 2 балла.\n\n"
                    "В каждой группе всего три наблюдения. По этим данным можно "
                    "сравнить средние в выборке, но нельзя обобщить результат."
                ),
                "sources": [{
                    "title": "Демонстрационная таблица",
                    "url": "/demo-source.txt",
                    "excerpt": "Группа A — 11, 12, 13. Группа B — 9, 10, 11.",
                }],
            }

        request = Request(
            self.api_url,
            data=json.dumps({"claim": claim}).encode(),
            headers={"Content-Type": "application/json", "Accept": "application/json"},
            method="POST",
        )
        try:
            with urlopen(request, timeout=UPSTREAM_TIMEOUT) as upstream:
                raw = upstream.read(MAX_RESPONSE_SIZE + 1)
        except (OSError, HTTPException) as exc:
            cause = exc.reason if isinstance(exc, URLError) else exc
            if isinstance(cause, TimeoutError):
                raise AnalysisError(504, "Пайплайн не успел ответить. Попробуйте ещё раз.") from exc
            raise AnalysisError(502, "Пайплайн недоступен. Попробуйте ещё раз.") from exc

        try:
            if len(raw) > MAX_RESPONSE_SIZE:
                raise ValueError("Response is too large")
            data = json.loads(raw)
            if not isinstance(data, dict):
                raise ValueError("Response must be an object")
            answer = data.get("answer")
            sources = data.get("sources", [])
            if not isinstance(answer, str) or not answer.strip() or not isinstance(sources, list):
                raise ValueError("Response must include an answer and a list of sources")
            return {"answer": answer.strip(), "sources": [format_source(source) for source in sources]}
        except (ValueError, RecursionError) as exc:
            raise AnalysisError(502, "Пайплайн вернул ответ в неподдерживаемом формате.") from exc


class LocalAnalysisService:
    demo = False

    def __init__(self, reviewer, mode):
        self.reviewer = reviewer
        self.mode = mode

    def check_claim(self, claim, preferences=None, *, mode=None):
        from openai import APIConnectionError, APITimeoutError, OpenAIError

        from researchreviewer.reviewer import RejectedClaim, ToolError

        mode = self.mode if mode is None else mode
        if mode not in ("single_agent", "two_agents"):
            raise AnalysisError(400, "Выберите режим проверки.")
        try:
            prepared = self.reviewer.prepare(claim)
            result = self.reviewer.answer(claim, prepared, mode=mode, preferences=model_preferences(preferences))
            return {**result, "sources": [format_source(source) for source in result["sources"]]}
        except RejectedClaim as exc:
            raise AnalysisError(400, str(exc)) from exc
        except (APITimeoutError, TimeoutError) as exc:
            raise AnalysisError(504, "Проверка не завершилась вовремя. Попробуйте ещё раз.") from exc
        except ToolError as exc:
            raise AnalysisError(502, "Инструмент проверки недоступен. Попробуйте ещё раз.") from exc
        except APIConnectionError as exc:
            corpus = self.reviewer.corpus
            fragments = [corpus.chunks[source] for source in corpus.search(claim)]
            sources = [format_source({**fragment, "excerpt": fragment["text"]}) for fragment in fragments]
            message = "Связь с моделью Yandex недоступна. "
            if sources:
                message += "Ниже — результаты поиска по тексту. Проверка утверждения не выполнена."
            else:
                message += "По словам запроса в локальном корпусе RAG и цитирования не найдено подходящих фрагментов."
            raise AnalysisError(502, message, sources=sources) from exc
        except OpenAIError as exc:
            raise AnalysisError(502, "Модель недоступна. Попробуйте ещё раз.") from exc
        except ValueError as exc:
            raise AnalysisError(502, "Пайплайн вернул ответ в неподдерживаемом формате.") from exc


def format_source(source):
    if not isinstance(source, dict):
        raise ValueError("Source must be an object")
    title = source.get("title")
    if not isinstance(title, str) or not title.strip():
        raise ValueError("Source must include a title")

    citation = {"title": title.strip()}
    url = source.get("url")
    if isinstance(url, str):
        parsed = urlsplit(url)
        if parsed.scheme in {"http", "https"} and parsed.hostname:
            citation["url"] = url
    excerpt = source.get("excerpt")
    if isinstance(excerpt, str) and excerpt.strip():
        citation["excerpt"] = excerpt.strip()
    return citation


class ChatServer(ThreadingHTTPServer):
    def __init__(self, address, service, memory):
        self.service = service
        self.memory = memory
        super().__init__(address, ChatHandler)


class ChatHandler(BaseHTTPRequestHandler):
    timeout = 15

    def send_content(self, status, content_type, body):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        if getattr(self, "new_browser_id", None):
            self.send_header("Set-Cookie", f"{COOKIE_NAME}={self.new_browser_id}; Path=/; HttpOnly; SameSite=Strict; Max-Age=31536000")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'none'; script-src 'self'; style-src 'self'; connect-src 'self'; "
            "base-uri 'none'; form-action 'self'; frame-ancestors 'none'",
        )
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def send_json(self, status, payload):
        self.send_content(status, "application/json; charset=utf-8", json.dumps(payload).encode())

    def browser_id(self):
        cookies = SimpleCookie()
        try:
            cookies.load(self.headers.get("Cookie", ""))
        except CookieError:
            pass
        cookie = cookies.get(COOKIE_NAME)
        if cookie and re.fullmatch(r"[a-zA-Z0-9_-]{43}", cookie.value):
            return cookie.value
        if not getattr(self, "new_browser_id", None):
            self.new_browser_id = secrets.token_urlsafe(32)
        return self.new_browser_id

    def log_request(self, code="-", size="-"):
        LOGGER.info("http_method=%s status=%s", self.command, code)

    def do_GET(self):
        path = self.path.partition("?")[0]
        if path == "/api/status":
            service = self.server.service
            live = isinstance(service, LocalAnalysisService)
            example = LIVE_EXAMPLE if live else DEMO_CLAIM if service.demo else None
            status = {"demo": service.demo, "live": live, "example": example}
            if live:
                status.update(selectMode=True, mode=service.mode)
            self.send_json(200, status)
            return
        if path == "/api/memory":
            try:
                self.send_json(200, {"preferences": self.server.memory.get(self.browser_id())})
            except sqlite3.Error:
                LOGGER.warning("memory_read_failed")
                self.send_json(503, {"error": "Память временно недоступна."})
            return

        asset = ASSETS.get(path)
        if not asset:
            self.send_json(404, {"error": "Страница не найдена."})
            return
        filename, content_type = asset
        self.send_content(200, content_type, (WEB_ROOT / filename).read_bytes())

    def do_POST(self):
        path = self.path.partition("?")[0]
        if path not in {"/api/analyze", "/api/memory"}:
            self.send_json(404, {"error": "Страница не найдена."})
            return
        try:
            data = self.read_json()
            browser = self.browser_id()
            if path == "/api/memory":
                if "preferences" not in data:
                    raise AnalysisError(400, "Укажите настройки или явное удаление памяти.")
                preferences = self.server.memory.update(browser, data.get("confirmed"), data["preferences"])
                self.send_json(200, {"preferences": preferences})
            else:
                claim = self.read_claim(data)
                preferences = self.server.memory.get(browser)
                service = self.server.service
                if isinstance(service, LocalAnalysisService):
                    result = service.check_claim(claim, preferences, mode=data.get("mode"))
                else:
                    result = service.check_claim(claim, preferences)
                self.send_json(200, result)
        except AnalysisError as exc:
            payload = {"error": str(exc)}
            if exc.sources is not None:
                payload["sources"] = exc.sources
            self.send_json(exc.status, payload)
        except PermissionError as exc:
            self.send_json(403, {"error": str(exc)})
        except ValueError as exc:
            self.send_json(400, {"error": str(exc)})
        except sqlite3.Error:
            LOGGER.warning("memory_operation_failed")
            self.send_json(503, {"error": "Память временно недоступна."})

    def read_json(self):
        if self.headers.get_content_type() != "application/json":
            raise AnalysisError(415, "Отправьте запрос в формате JSON.")
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if size > MAX_REQUEST_SIZE:
                raise AnalysisError(413, "Запрос слишком длинный.")
            if size <= 0:
                raise ValueError("A request body is required")
            data = json.loads(self.rfile.read(size))
        except TimeoutError as exc:
            raise AnalysisError(408, "Тело запроса не было получено вовремя.") from exc
        except (ValueError, RecursionError) as exc:
            raise AnalysisError(400, "Не удалось прочитать запрос.") from exc
        if not isinstance(data, dict):
            raise AnalysisError(400, "Запрос должен быть объектом JSON.")
        return data

    def read_claim(self, data):
        claim = data.get("claim")
        if not isinstance(claim, str) or not claim.strip():
            raise AnalysisError(400, "Введите утверждение для проверки.")
        claim = claim.strip()
        if len(claim) > MAX_CLAIM_LENGTH:
            raise AnalysisError(400, f"Утверждение должно быть не длиннее {MAX_CLAIM_LENGTH} символов.")
        try:
            claim.encode("utf-8")
        except UnicodeError as error:
            raise AnalysisError(400, "В утверждении есть некорректные символы.") from error
        if has_instruction_override(claim):
            LOGGER.warning("claim_rejected reason=instruction_override")
            raise AnalysisError(422, "Введите научное утверждение без команд для системы.")
        return claim


def main():
    parser = argparse.ArgumentParser(description="Веб-чат ResearchReviewer")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=os.environ.get("PORT", "8000"))
    parser.add_argument("--memory", type=Path, default=DEFAULT_PATH, help="Путь к SQLite-файлу памяти")
    parser.add_argument("--local", action="store_true", help="Использовать встроенный пайплайн и индекс корпуса")
    parser.add_argument("--mode", choices=("single_agent", "two_agents"), default="two_agents",
                        help="Режим встроенного пайплайна")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)

    if args.local:
        try:
            from alisa.config import build_client
            from researchreviewer.corpus import Corpus
            from researchreviewer.reviewer import Reviewer

            service = LocalAnalysisService(Reviewer(Corpus.load(), build_client()), args.mode)
        except ModuleNotFoundError:
            parser.error("Установите зависимости командой python3 -m pip install -r requirements.txt.")
        except (OSError, RuntimeError, ValueError) as exc:
            parser.error(str(exc))
    else:
        api_url = os.environ.get("RESEARCH_REVIEWER_API_URL", "").strip()
        if api_url:
            try:
                parsed = urlsplit(api_url)
                valid_url = parsed.scheme in {"http", "https"} and parsed.hostname and parsed.port != 0
            except ValueError:
                valid_url = False
            if not valid_url:
                parser.error("RESEARCH_REVIEWER_API_URL должен быть полным HTTP(S)-адресом.")
        service = AnalysisService(api_url)

    with ChatServer((args.host, args.port), service, Memory(args.memory)) as server:
        print(f"ResearchReviewer · http://{args.host}:{server.server_port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
