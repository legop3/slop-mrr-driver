import asyncio
import logging
import os
import pathlib
import signal

import aiohttp
from aiohttp import web

from .agent import Agent
from .store import Store
from .web import make_app


async def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    for noisy in ("aiohttp.access", "aioice", "aiortc"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    data = pathlib.Path(os.getenv("DATA_DIR", "data"))
    data.mkdir(parents=True, exist_ok=True)
    stop = asyncio.Event()
    for s in (signal.SIGINT, signal.SIGTERM):
        asyncio.get_running_loop().add_signal_handler(s, stop.set)
    async with aiohttp.ClientSession() as http:
        agent = Agent(Store(data / "memory.sqlite"), http, data)
        runner = web.AppRunner(make_app(agent))
        await runner.setup()
        await web.TCPSite(runner, os.getenv("HOST", "127.0.0.1"), int(os.getenv("PORT", "8088"))).start()
        agent.start()
        await stop.wait()
        await agent.stop()
        await runner.cleanup()


asyncio.run(main())
