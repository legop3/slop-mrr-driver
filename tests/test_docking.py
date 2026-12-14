import asyncio
import tempfile
import unittest
from unittest.mock import AsyncMock
from driver import Driver, now

class DockingTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.d=Driver(data_dir=self.tmp.name)
        self.d.target="r"
        self.d.sio.connected=True
        self.d.session={"role":"user","operatingMode":"rover","assignment":{"roverId":"r"},"roster":[{"id":"r","permissions":{"canControl":True},"maxWheelSpeed":300}]}
        self.d.armed=True
        self.d.ack=AsyncMock(return_value={"id":"dock1"})
        self.d.drive=AsyncMock()
    async def asyncTearDown(self):
        self.d.db.close()
        self.tmp.cleanup()
    async def test_docked_undock_and_wait(self):
        d=self.d
        d.roverstate={"drivingMode":False,"docked":True}
        d.docking={"phase":"charging","movementLocked":True}
        self.assertFalse(await d.prepare_drive(d.epoch))
        d.ack.assert_awaited_once_with("command",{"roverId":"r","type":"undock","data":{"speed":300}})
        d.dock_results["dock1"]={"status":"ok"}
        d.docking={"phase":"undocking","movementLocked":True}
        d.roverstate={"drivingMode":True,"docked":False}
        self.assertFalse(await d.prepare_drive(d.epoch))
        d.ack.assert_awaited_once()
        d.docking={"phase":"idle","movementLocked":False}
        self.assertTrue(await d.prepare_drive(d.epoch))
        self.assertIsNone(d.dock_operation)
    async def test_late_observed_completion_beats_timeout(self):
        d=self.d
        d.roverstate={"drivingMode":False,"docked":True}
        await d.prepare_drive(d.epoch)
        d.dock_operation["started"]=now()-90
        d.roverstate={"drivingMode":True,"docked":False}
        d.docking={"phase":"idle","movementLocked":False}
        self.assertTrue(await d.prepare_drive(d.epoch))
        self.assertTrue(d.armed)
        self.assertEqual(d.dock_error,"")
    async def test_unintended_dock_return_is_model_context(self):
        d=self.d
        d.roverstate={"drivingMode":False,"docked":True}
        d.docking={"phase":"charging"}
        d.record_dock_observation()
        d.roverstate={"drivingMode":True,"docked":False}
        d.docking={"phase":"idle"}
        d.record_dock_observation()
        d.last_drive_outcome={"control":"forward","distance_mm":16}
        d.roverstate={"drivingMode":False,"docked":True}
        d.docking={"phase":"charging"}
        d.record_dock_observation()
        d.record_dock_observation()
        self.assertEqual(d.dock_returns,1)
        d.roverstate={"drivingMode":True,"docked":False}
        d.docking={"phase":"idle"}
        d.record_dock_observation()
        ctx=d.context()["dock_experience"]
        self.assertEqual(ctx["unintended_returns"],1)
        self.assertEqual(ctx["recent"][-2]["last_drive"]["control"],"forward")
        self.assertEqual(ctx["recent"][-1]["event"],"left_dock")
    async def test_passive_resume(self):
        self.d.roverstate={"drivingMode":False,"docked":False}
        self.assertFalse(await self.d.prepare_drive(self.d.epoch))
        self.assertEqual(self.d.ack.call_args.args[1]["type"],"undock")
    async def test_no_turn_no_undock(self):
        self.d.session["roster"][0]["permissions"]["canControl"]=False
        self.d.roverstate={"drivingMode":False,"docked":True}
        self.assertFalse(await self.d.prepare_drive(self.d.epoch))
        self.d.ack.assert_not_awaited()
    async def test_dock_failure_disarms(self):
        d=self.d
        d.roverstate={"drivingMode":False,"docked":True}
        await d.prepare_drive(d.epoch)
        d.dock_results["dock1"]={"status":"error","error":"Undock failed"}
        self.assertFalse(await d.prepare_drive(d.epoch))
        self.assertFalse(d.armed)
        self.assertIn("Undock failed",d.block)
    async def test_critical_charge_wait(self):
        self.d.roverstate={"drivingMode":False,"docked":True,"battery":{"critical":True}}
        self.assertFalse(await self.d.prepare_drive(self.d.epoch))
        self.d.ack.assert_not_awaited()
    async def test_adopt_assignment_without_request(self):
        d=self.d
        d.target=None
        d.camera=AsyncMock()
        d.sio.emit=AsyncMock()
        await d.join("r",adopt=True)
        d.ack.assert_not_awaited()
        self.assertEqual(d.target,"r")
        await asyncio.gather(d.camera_task,return_exceptions=True)
