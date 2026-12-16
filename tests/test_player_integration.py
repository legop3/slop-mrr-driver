import asyncio
import io
import json
import tempfile
import unittest
from aiohttp import web, ClientSession
from PIL import Image
from driver import Driver, now
from unittest.mock import AsyncMock

def jpeg(color):
    b=io.BytesIO()
    Image.new("RGB",(64,48),color).save(b,format="JPEG")
    return b.getvalue()

class PlayerIntegration(unittest.IsolatedAsyncioTestCase):
    async def test_model_stream_and_mrr_tools(self):
        requests=[]
        outputs=[
          {"left_path":"open","ahead_path":"blocked","right_path":"unknown","action":"left","pace":"slow","step":"short","intention":"Look at the shelf","observation":"Open floor on left","reason":"Wall ahead; turn left"},
          {"action":"speak","pace":"normal","step":"short","intention":"Greet the room","observation":"A new view","text":"Hello from the rover!","memory":"I like exploring shelves"},
        ]
        async def chat(req):
            data=await req.json(); requests.append(data)
            d=outputs.pop(0)
            res=web.StreamResponse(headers={"Content-Type":"application/x-ndjson"})
            await res.prepare(req)
            raw=json.dumps(d)
            for chunk in (raw[:40],raw[40:]):
                await res.write((json.dumps({"message":{"content":chunk},"done":False})+"\n").encode())
            await res.write((json.dumps({"done":True,"eval_count":60,"eval_duration":1000000000})+"\n").encode())
            await res.write_eof()
            return res
        app=web.Application(); app.router.add_post("/api/chat",chat)
        runner=web.AppRunner(app); await runner.setup()
        site=web.TCPSite(runner,"127.0.0.1",0); await site.start()
        port=site._server.sockets[0].getsockname()[1]
        try:
            with tempfile.TemporaryDirectory() as tmp:
                d=Driver(data_dir=tmp)
                d.ollama=f"http://127.0.0.1:{port}"
                d.sio.connected=True
                d.target="r"; d.armed=True
                d.session={"role":"user","operatingMode":"rover","assignment":{"roverId":"r"},
                    "roster":[{"id":"r","permissions":{"canControl":True},"roverState":{"drivingMode":True}}]}
                d.sensors={"bumpsAndWheelDrops":{"bumpLeft":False,"bumpRight":False}}
                d.sensor_at=now(); d.odom=True
                d.visual.add(now()-2,jpeg("red"),[0,0,0])
                d.set_frame(jpeg("blue"))
                async with ClientSession() as http:
                    d.http=http
                    d.sio.emit=AsyncMock()
                    action=await d.infer(d.frame,["drive","wait"])
                    self.assertEqual(len(requests[0]["messages"][-1]["images"]),1)
                    self.assertEqual(d.ai_status()["view_count"],2)
                    import base64
                    self.assertEqual(base64.b64decode(requests[0]["messages"][-1]["images"][0]),d.ai_frame)
                    self.assertEqual(action["args"]["left"],-125)
                    result=await d.execute(action,d.epoch)
                    sent=[c.args[1]["data"]["driveDirect"] for c in d.sio.emit.call_args_list]
                    self.assertIn({"left":-125,"right":125},sent)
                    self.assertEqual(sent[-1],{"left":0,"right":0})
                    d.pose=[0,0,20]
                    outcome=d.feedback(action,[0,0,0],0,result)
                    self.assertEqual(outcome["heading_change_deg"],20)
                    d.history.append({**action,"result":result,"outcome":outcome})
                    d.set_frame(jpeg("green"))
                    action=await d.infer(d.frame,["speak","wait"])
                    self.assertEqual(requests[1]["messages"][-2]["role"],"system")
                    context=json.loads(requests[1]["messages"][-1]["content"])
                    self.assertEqual(context["last_actual_outcome"]["heading_change_deg"],20)
                    d.ack=AsyncMock(return_value={"success":True})
                    self.assertIn("Spoken",await d.social_action(action,d.epoch))
                    d.ack.assert_awaited_once_with("chat:send",{"text":"Hello from the rover!","bot":True,"tts":{"speak":True,"interruptOwn":False}})
                    d.player.remember(action)
                    self.assertIn("I like exploring shelves",d.player.notes())
                    self.assertEqual(d.ai_status()["accepted"],2)
                d.db.close()
        finally:
            await runner.cleanup()
