"""Runs llama-server on the GPU and talks to it. Downloads the model on first use."""
import asyncio
import base64
import contextlib
import json
import logging
import os
import pathlib
import re
import time
from collections import deque

import aiohttp

from .grammar import to_grammar

log = logging.getLogger("llm")
HF = "https://huggingface.co/unsloth/{repo}/resolve/main/{file}"
MODELS = {
    "qwen3.5-4b": {"label": "Qwen3.5 4B (recommended for 6 GB)", "repo": "Qwen3.5-4B-GGUF",
                   "files": {"qwen3.5-4b-Q4_K_M.gguf": "Qwen3.5-4B-Q4_K_M.gguf",
                             "qwen3.5-4b-mmproj-F16.gguf": "mmproj-F16.gguf"}},
    "qwen3.5-2b": {"label": "Qwen3.5 2B (smaller and faster, worse driver)", "repo": "Qwen3.5-2B-GGUF",
                   "files": {"qwen3.5-2b-Q4_K_M.gguf": "Qwen3.5-2B-Q4_K_M.gguf",
                             "qwen3.5-2b-mmproj-F16.gguf": "mmproj-F16.gguf"}},
}


def partial(text):
    """What a JSON object says so far, while it is still being written."""
    closing, inside, escaped = [], False, False
    for c in text:
        if inside:
            inside, escaped = escaped or c != '"', not escaped and c == "\\"
        elif c == '"':
            inside = True
        elif c in "{[":
            closing.append("}" if c == "{" else "]")
        elif c in "}]" and closing:
            closing.pop()
    if inside:
        text = (text[:-1] if escaped else text) + '"'
    end = "".join(reversed(closing))
    # Drop what can't be read yet: half a number or word, then the comma or the name before it.
    for cut in ("", r"[\w.+-]+$", r"[,:]?\s*$", r'"(?:[^"\\]|\\.)*"\s*$', r",\s*$"):
        text = re.sub(cut, "", text) if cut else text
        if not cut and closing and re.search(r"\d$", text):
            continue
        with contextlib.suppress(ValueError):
            d = json.loads(text + end)
            return d if isinstance(d, dict) else {}
    return {}


class LLM:
    def __init__(self, data_dir, model):
        self.dir = pathlib.Path(os.getenv("MODEL_DIR", pathlib.Path(data_dir) / "models"))
        self.external = os.getenv("LLM_URL", "").rstrip("/")
        self.url = self.external or "http://127.0.0.1:8081"
        self.binary = os.getenv("LLAMA_SERVER", "llama-server")
        self.model = model
        self.state, self.detail, self.progress = "starting", "", None
        self.proc = self.http = self.rec = None
        self.last = {}
        self.calls = deque(maxlen=4)        # the latest questions and what it has written so far, for the dashboard
        self._restart = asyncio.Event()

    @property
    def ready(self):
        return self.state == "ready"

    def _set(self, state, detail="", progress=None):
        if state != self.state:
            log.info("%s %s", state, detail)
        self.state, self.detail, self.progress = state, detail, progress

    def use(self, model):
        if model not in MODELS:
            raise ValueError("Unknown model")
        if model != self.model:
            self.model = model
            self._restart.set()

    async def _healthy(self):
        with contextlib.suppress(aiohttp.ClientError, asyncio.TimeoutError, OSError):
            async with self.http.get(self.url + "/health", timeout=aiohttp.ClientTimeout(total=3)) as r:
                return r.status == 200
        return False

    async def _download(self, spec):
        self.dir.mkdir(parents=True, exist_ok=True)
        for name, remote in spec["files"].items():
            path, part = self.dir / name, self.dir / (name + ".part")
            if path.exists():
                continue
            have = part.stat().st_size if part.exists() else 0
            url = HF.format(repo=spec["repo"], file=remote)
            self._set("downloading", name)
            async with self.http.get(url, headers={"Range": f"bytes={have}-"} if have else {},
                                     timeout=aiohttp.ClientTimeout(total=None, sock_connect=20, sock_read=120)) as r:
                if r.status == 200:
                    have = 0
                elif r.status != 206:
                    raise RuntimeError(f"Download failed: HTTP {r.status}")
                total = have + int(r.headers.get("Content-Length", 0))
                with open(part, "ab" if have else "wb") as f:
                    async for chunk in r.content.iter_chunked(1 << 20):
                        await asyncio.to_thread(f.write, chunk)
                        have += len(chunk)
                        self._set("downloading", name, round(100 * have / total, 1) if total else None)
            with open(part, "rb") as f:
                magic = f.read(4)
            if total and have != total or magic != b"GGUF":
                part.unlink()
                raise RuntimeError("Downloaded model file is damaged")
            part.rename(path)

    async def _launch(self, spec):
        weights, vision = (str(self.dir / n) for n in spec["files"])
        # Sized for a 6 GB card that is also running a desktop. cache-ram 0 keeps
        # prompt snapshots out of system memory.
        args = ["-m", weights, "--mmproj", vision, "--host", "127.0.0.1", "--port", "8081",
                "-ngl", "99", "-c", "4096", "-np", "1", "-b", "1024", "-ub", "256", "-fa", "on",
                "--cache-ram", "0", "--ctx-checkpoints", "4", "--image-max-tokens", "1024", "--jinja"]
        self.proc = await asyncio.create_subprocess_exec(self.binary, *args)
        self._set("loading", "Loading model onto the GPU")
        began = time.monotonic()
        while not await self._healthy():
            if self.proc.returncode is not None:
                raise RuntimeError(f"llama-server exited with code {self.proc.returncode}; is there ~4 GB of free VRAM?")
            if time.monotonic() - began > 300:
                raise RuntimeError("Model took too long to load")
            await asyncio.sleep(1)

    async def close(self):
        if self.proc and self.proc.returncode is None:
            self.proc.terminate()
            try:
                await asyncio.wait_for(self.proc.wait(), 8)
            except asyncio.TimeoutError:
                self.proc.kill()
                await self.proc.wait()
        self.proc = None

    async def run(self):
        """Keep a model server alive for as long as the driver runs."""
        delay = 3
        while True:
            self._restart.clear()
            try:
                if not self.external:
                    await self._download(MODELS[self.model])
                    await self._launch(MODELS[self.model])
                elif not await self._healthy():
                    self._set("loading", "Waiting for " + self.url)
                    await asyncio.sleep(2)
                    continue
                self._set("warming", "First run on the GPU")
                await self.ask([{"role": "user", "content": "Say ok."}], None, 4, timeout=180)
                self._set("ready")
                delay = 3
                misses = 0
                while misses < 3 and not self._restart.is_set():
                    with contextlib.suppress(asyncio.TimeoutError):
                        await asyncio.wait_for(self._restart.wait(), 5)
                    if self.proc and self.proc.returncode is not None:
                        break
                    misses = 0 if await self._healthy() else misses + 1
                self._set("restarting")
            except asyncio.CancelledError:
                await self.close()
                raise
            except Exception as e:
                self._set("error", (str(e) or type(e).__name__)[:300])
                await asyncio.sleep(delay)
                delay = min(60, delay * 2)
            if not self.external:
                await self.close()

    async def ask(self, messages, schema, max_tokens, temperature=.3, timeout=30, call=None):
        body = {"messages": messages, "max_tokens": max_tokens, "temperature": temperature, "cache_prompt": True,
                "stream": True, "stream_options": {"include_usage": True},
                "chat_template_kwargs": {"enable_thinking": False}}
        if schema:
            body["grammar"] = to_grammar(schema)
        began, text, finish, t, usage = time.monotonic(), "", None, {}, {}
        async with self.http.post(self.url + "/v1/chat/completions", json=body,
                                  timeout=aiohttp.ClientTimeout(total=timeout)) as r:
            if r.status != 200:
                raise RuntimeError(f"Model error {r.status}: {(await r.text())[:200]}")
            async for line in r.content:
                if not line.startswith(b"data: {"):
                    if line.startswith(b"error:"):
                        raise RuntimeError("Model error: " + line.decode()[6:206].strip())
                    continue
                data = json.loads(line[6:])
                if data.get("error"):
                    raise RuntimeError(f"Model error: {str(data['error'])[:200]}")
                t, usage = data.get("timings") or t, data.get("usage") or usage
                for choice in data.get("choices") or ():
                    text += (choice.get("delta") or {}).get("content") or ""
                    finish = choice.get("finish_reason") or finish
                if call is not None:
                    call["text"] = text
        if not finish:
            raise RuntimeError("Model stopped in the middle of an answer")
        took = time.monotonic() - began
        self.last = {"seconds": round(took, 2), "prompt_tokens": usage.get("prompt_tokens"),
                     "output_tokens": t.get("predicted_n"), "tokens_per_second": round(t.get("predicted_per_second") or 0)}
        if finish == "length" and schema:
            raise ValueError("Answer was cut off")
        return text

    async def see(self, system, text, pictures, schema, max_tokens=230, temperature=.3):
        """pictures: [(caption, jpeg)]. Each caption sits right before its picture."""
        content = []
        for caption, jpeg in pictures:
            if caption:
                content.append({"type": "text", "text": caption})
            data = "data:image/jpeg;base64," + base64.b64encode(jpeg).decode()
            content.append({"type": "image_url", "image_url": {"url": data}})
        content.append({"type": "text", "text": text})
        answer = error = None
        began = time.monotonic()
        call = {"system": system, "pictures": len(pictures), "began": began, "ended": None, "text": ""}
        self.calls.append(call)
        try:
            answer = await self.ask([{"role": "system", "content": system}, {"role": "user", "content": content}],
                                    schema, max_tokens, temperature, call=call)
            return answer
        except BaseException as e:
            error = repr(e)
            raise
        finally:
            call["ended"] = time.monotonic()
            if self.rec:
                self.rec.call(system, text, pictures, answer, error, seconds=round(time.monotonic() - began, 2), temperature=temperature,
                              may_answer=schema, tokens=self.last if answer is not None else None)
