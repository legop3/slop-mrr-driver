import json
import tempfile
import unittest
from unittest.mock import AsyncMock
from driver import Driver, now
from player import DEFAULT_MISSION
class SocialReviewTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.d=Driver(data_dir=self.tmp.name)
        self.d.sio.connected=True
        self.d.target="r"; self.d.armed=True
        self.d.goal=DEFAULT_MISSION
        self.d.session={"role":"user","operatingMode":"rover","socketId":"mine","assignment":{"roverId":"r"},
          "roster":[{"id":"r","permissions":{"canControl":True},"roverState":{"drivingMode":True}}]}
    async def asyncTearDown(self):
        self.d.db.close(); self.tmp.cleanup()
    async def test_review_can_rename_and_talk_without_replacing_drive(self):
        d=self.d
        msg={"nickname":"Tester","text":"Hello there","socketId":"other"}
        d.chat.append(msg); d.chat_sequence=1; d.chat_inbox.append((1,msg))
        d.player.intention="Explore the shelf"
        d.decision={"action":"drive","observation":"Shelf ahead"}
        async def request(*args,**kwargs):
            ctx=json.loads(args[2]["messages"][-1]["content"])
            self.assertEqual(ctx["new_chat"][0]["text"],"Hello there")
            d.chat_sequence=2
            d.chat_inbox.append((2,{"nickname":"Tester","text":"Another message"}))
            return {"message":{"content":json.dumps({"nickname":"Shelf Scout","profile":"Curious and friendly","communication":"chat","message":"Hi Tester!","activity":"","reason":"They greeted me","memory":"Tester said hello"})}}
        d.models.request=AsyncMock(side_effect=request)
        async def ack(event,payload):
            if event=="nickname:set": return {"success":True,"nickname":payload["nickname"]}
            return {"success":True}
        d.ack=AsyncMock(side_effect=ack)
        await d.social_review(d.epoch)
        self.assertEqual(d.config["nickname"],"Shelf Scout")
        self.assertEqual(d.player.profile,"Curious and friendly")
        self.assertEqual(d.player.intention,"Explore the shelf")
        self.assertEqual(d.decision["action"],"drive")
        self.assertEqual(d.reviewed_chat,1)
        self.assertEqual(d.chat_sequence-d.reviewed_chat,1)
        self.assertEqual(d.ack.await_count,2)
        self.assertEqual(d.social_status["reviews"],1)
    async def test_review_cannot_starve_driving(self):
        d=self.d
        d.last_review=now()-130
        d.visual_turns_since_review=0
        self.assertFalse(d.should_review_social(True))
        self.assertTrue(d.should_review_social(False))
        d.visual_turns_since_review=1
        self.assertTrue(d.should_review_social(True))
    async def test_stale_review_does_not_send(self):
        d=self.d
        async def request(*args,**kwargs):
            d.epoch+=1
            return {"message":{"content":json.dumps({"nickname":"Other","communication":"chat","message":"Hello"})}}
        d.models.request=AsyncMock(side_effect=request)
        d.ack=AsyncMock()
        await d.social_review(d.epoch)
        d.ack.assert_not_awaited()
        self.assertEqual(d.social_status["stage"],"cancelled")
    async def test_silence_and_explicit_mission(self):
        d=self.d
        d.goal="Inspect the shelf"; d.player.intention="Inspect shelf"
        d.models.request=AsyncMock(return_value={"message":{"content":json.dumps({"nickname":"","profile":"","communication":"none","message":"","activity":"Dance","reason":"No relevant chat","memory":""})}})
        d.ack=AsyncMock()
        await d.social_review(d.epoch)
        d.ack.assert_not_awaited()
        self.assertEqual(d.player.intention,"Inspect shelf")
        self.assertEqual(d.social_status["stage"],"complete")
