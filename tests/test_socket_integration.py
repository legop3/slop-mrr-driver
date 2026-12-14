import asyncio
import io
import os
import tempfile
import unittest
from unittest.mock import patch
from aiohttp import web, ClientSession
import socketio
from PIL import Image
from driver import Driver, bounded_context, now

class SocketIntegration(unittest.IsolatedAsyncioTestCase):
    async def test_client_session_and_snapshot(self):
        await self.exercise_session(False,False)
    async def test_auto_adopt_and_undock(self):
        await self.exercise_session(True,True)
    async def test_auto_request_docked_rover(self):
        await self.exercise_session(True,False)
    async def exercise_session(self,docked,autoassigned):
        selection_task=None
        requests=[]
        state={"drivingMode":not docked,"docked":docked,"docking":False,"dockAssist":False,"dockingStatus":{"phase":"charging" if docked else "idle","movementLocked":docked}}
        tmp=tempfile.TemporaryDirectory()
        runner=None
        d=None
        server=socketio.AsyncServer(async_mode="aiohttp")
        app=web.Application()
        server.attach(app)
        assigned={}
        commands=[]
        revision={}
        image=Image.new("RGB",(48,48),(25,60,90))
        b=io.BytesIO();image.save(b,format="JPEG")
        frame=b.getvalue()
        def session(sid):
            rid=assigned.get(sid)
            return {"role":"user","operatingMode":"rover","mode":"open","assignment":{"roverId":rid},
                "roster":[{"id":"test","name":"Test rover","permissions":{"canControl":rid=="test"},"roverState":dict(state),"docking":dict(state["dockingStatus"])}],
                "globalObjective":"Test objective"}
        async def send_session(sid):
            revision[sid]=revision.get(sid,0)+1
            await server.emit("session:sync",(session(sid),revision[sid]),to=sid)
        @server.event
        async def connect(sid,environ,auth):
            self.assertRegex(auth["cookieUserId"],r"^cu_[a-f0-9]{32}$")
            if autoassigned: assigned[sid]="test"
            return True
        @server.on("nickname:set")
        async def nickname(sid,payload): return {"ok":True}
        @server.on("session:resync")
        async def resync(sid): await send_session(sid)
        @server.on("session:requestControl")
        async def request(sid,payload):
            requests.append(payload["roverId"])
            assigned[sid]=payload["roverId"]
            await send_session(sid)
            return {"success":True,"roverId":assigned[sid]}
        @server.on("session:releaseControl")
        async def release(sid,payload):
            assigned.pop(sid,None)
            await send_session(sid)
            return {"success":True}
        @server.on("roverSnapshot:subscribe")
        async def subscribe(sid,payload):
            import time
            await server.emit("roverSnapshot:frame",({"id":"test","ts":int(time.time()*1000)},frame),to=sid)
            await server.emit("sensorFrame",{"roverId":"test","sensors":{
                **{k:False for k in ("cliffLeft","cliffFrontLeft","cliffFrontRight","cliffRight")},
                "bumpsAndWheelDrops":{k:False for k in ("bumpLeft","bumpRight","wheelDropLeft","wheelDropRight")}}},to=sid)
            await server.emit("chat:message",{"nickname":"Tester","text":"Hello"},to=sid)
            return {"ok":True,"subscribed":["test"]}
        @server.on("roverSnapshot:unsubscribe")
        async def unsubscribe(sid,payload): pass
        @server.on("command")
        async def command(sid,payload):
            commands.append(payload)
            if payload["type"]=="undock":
                state.update(drivingMode=True,docked=False,dockingStatus={"phase":"undocking","movementLocked":True})
                await server.emit("roverState",{"roverId":"test","state":dict(state)},to=sid)
                await server.emit("dockingState",{"roverId":"test","docking":state["dockingStatus"]},to=sid)
            return {"id":"accepted"}
        async def until(predicate):
            for _ in range(100):
                if predicate(): return
                await asyncio.sleep(.02)
            self.fail("Expected client event did not arrive")
        try:
            runner=web.AppRunner(app)
            await runner.setup()
            site=web.TCPSite(runner,"127.0.0.1",0)
            await site.start()
            port=site._server.sockets[0].getsockname()[1]
            with patch.dict(os.environ,{"DATA_DIR":tmp.name,"MRR_URL":f"http://127.0.0.1:{port}","VIDEO_MODE":"snapshots","MRR_COOKIE_USER_ID":""}):
                d=Driver(data_dir=tmp.name,initial_settings={"mrr_url":f"http://127.0.0.1:{port}","video_mode":"snapshots"})
                async with ClientSession() as http:
                    d.http=http
                    await d.connect()
                    await until(lambda:d.session is not None)
                    if docked:
                        selection_task=asyncio.create_task(d.auto_select_loop())
                        await until(lambda:d.target=="test")
                        self.assertEqual(requests,[] if autoassigned else ["test"])
                    else: await d.join("test")
                    await until(lambda:d.frame is not None and bool(d.sensors) and bool(d.chat) and d.permitted())
                    if docked:
                        d.armed=True
                        self.assertFalse(await d.prepare_drive(d.epoch))
                        self.assertEqual(commands[-1]["type"],"undock")
                        await until(lambda:d.dock_view().get("phase")=="undocking")
                        self.assertFalse(await d.prepare_drive(d.epoch))
                        self.assertEqual([x["type"] for x in commands],["undock"])
                        state["dockingStatus"]={"phase":"idle","movementLocked":False}
                        sid=next(iter(assigned))
                        await server.emit("roverState",{"roverId":"test","state":dict(state)},to=sid)
                        await until(lambda:d.ready_to_drive())
                        self.assertTrue(await d.prepare_drive(d.epoch))
                        self.assertIsNone(d.dock_operation)
                        commands.clear()
                    self.assertIsNone(d.safety())
                    d.goal="Look around"
                    self.assertEqual(d.context()["operator_goal"],"Look around")
                    d.armed=True
                    await d.drive(40,40,d.epoch)
                    await until(lambda:len(commands)>0 and not d.pending_motion)
                    await d.stop("test stop")
                    await until(lambda:len(commands)>1)
                    self.assertEqual(commands[-1]["data"]["driveDirect"],{"left":0,"right":0})
                    if selection_task:
                        selection_task.cancel()
                        await asyncio.gather(selection_task,return_exceptions=True)
                    await d.release()
                    await d.sio.disconnect()
        finally:
            if selection_task:
                selection_task.cancel()
                await asyncio.gather(selection_task,return_exceptions=True)
            if d:
                if d.camera_task:
                    d.camera_task.cancel()
                    await asyncio.gather(d.camera_task,return_exceptions=True)
                if d.sio.connected: await d.sio.disconnect()
                d.db.close()
            await server.shutdown()
            if runner: await runner.cleanup()
            tmp.cleanup()
    def test_context_budget(self):
        out=bounded_context({"sensors":{"cliffLeft":False}},{"chat":["x"*300]*100},800)
        self.assertEqual(out["sensors"],{"cliffLeft":False})
        import json
        self.assertLessEqual(len(json.dumps(out)),800)
