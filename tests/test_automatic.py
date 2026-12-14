import tempfile
import unittest
from unittest.mock import AsyncMock
from driver import Driver, now

class AutomaticTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.d=Driver(data_dir=self.tmp.name,initial_settings={"mrr_url":"https://example.com"})
        self.d.drive=AsyncMock()
    async def asyncTearDown(self):
        self.d.db.close()
        self.tmp.cleanup()
    def ready(self):
        d=self.d
        d.sio.connected=True
        d.target="r"
        d.joined_at=now()
        d.session={"role":"user","operatingMode":"rover","assignment":{"roverId":"r"},"roster":[{"id":"r","permissions":{"canControl":True}}]}
        d.models.available=True
        d.models.tags=[{"name":d.model}]
        d.models.request=AsyncMock(return_value={"capabilities":["vision"]})
        d.camera_task=AsyncMock()
        d.camera_task.done=lambda:False
    async def test_boot_and_reconnect(self):
        d=self.d
        d.connect=AsyncMock()
        await d.automatic_step()
        d.connect.assert_awaited_once()
        self.ready()
        await d.automatic_step()
        self.assertTrue(d.armed)
        self.assertEqual(d.goal,d.config["mission_goal"])
        await d.stop("Turn lost")
        d.resume_at=0
        d.session["roster"][0]["permissions"]["canControl"]=False
        await d.automatic_step()
        self.assertFalse(d.armed)
        d.session["roster"][0]["permissions"]["canControl"]=True
        await d.automatic_step()
        self.assertTrue(d.armed)
    async def test_pause_survives_restart(self):
        self.ready()
        d=self.d
        await d.automatic_step()
        await d.stop(pause=True)
        d.resume_at=0
        await d.automatic_step()
        self.assertFalse(d.armed)
        other=Driver(data_dir=self.tmp.name)
        self.assertEqual(other.config["run_mode"],"paused")
        other.db.close()
    async def test_disconnected_intent(self):
        d=self.d
        d.persist_runtime(auto_connect=False)
        d.connect=AsyncMock()
        await d.automatic_step()
        d.connect.assert_not_awaited()
    async def test_waits_for_model(self):
        self.ready()
        self.d.models.tags=[]
        await self.d.automatic_step()
        self.assertFalse(self.d.armed)
    async def test_observe_only(self):
        self.ready()
        d=self.d
        d.persist_runtime(run_mode="observe",mission_goal="Inspect")
        await d.automatic_step()
        self.assertFalse(d.armed)
        self.assertTrue(d.observe)
        self.assertEqual(d.goal,"Inspect")
    async def test_reconnect_backoff(self):
        d=self.d
        d.connect=AsyncMock(side_effect=RuntimeError("offline"))
        await d.automatic_step()
        self.assertGreater(d.connection_retry_at,now())
        await d.automatic_step()
        d.connect.assert_awaited_once()
