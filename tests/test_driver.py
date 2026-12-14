import asyncio
import os
import tempfile
import unittest
from unittest.mock import AsyncMock, patch
from driver import Driver, now

class DriverTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.p=patch.dict(os.environ,{"DATA_DIR":self.tmp.name,"REQUIRE_CLIFF":"true","REQUIRE_BUMP":"true","LIGHT_BUMP_LIMIT":"900"})
        self.p.start()
        self.d=Driver(data_dir=self.tmp.name)
        self.d.sio.connected=True
        self.d.sio.emit=AsyncMock()
        self.d.target="r"
        self.d.session={"role":"user","operatingMode":"rover","assignment":{"roverId":"r"},"roster":[{"id":"r","permissions":{"canControl":True},"roverState":{"drivingMode":True}}]}
        self.d.sensors={k:False for k in ("cliffLeft","cliffFrontLeft","cliffFrontRight","cliffRight")}
        self.d.sensors["bumpsAndWheelDrops"]={k:False for k in ("bumpLeft","bumpRight","wheelDropLeft","wheelDropRight")}
        self.d.sensor_at=now();self.d.frame=b"x";self.d.frame_at=now()
        self.d.armed=True
    async def asyncTearDown(self):
        self.d.db.close()
        self.p.stop()
        self.tmp.cleanup()
    async def test_motion_envelope_and_stop(self):
        await self.d.drive(50,50,self.d.epoch)
        call=self.d.sio.emit.call_args
        self.assertEqual(call.args[0],"command")
        self.assertEqual(call.args[1]["data"]["driveDirect"],{"left":50,"right":50})
        old=self.d.epoch
        await self.d.stop("test")
        self.assertFalse(self.d.armed)
        self.assertEqual(self.d.sio.emit.call_args.args[1]["data"]["driveDirect"],{"left":0,"right":0})
        with self.assertRaises(RuntimeError): await self.d.drive(50,50,old)
    async def test_turn_loss(self):
        self.d.session["roster"][0]["permissions"]["canControl"]=False
        await self.d.check_permission()
        self.assertFalse(self.d.armed)
    async def test_stale_sensor(self):
        self.d.sensor_at=now()-4
        with self.assertRaises(RuntimeError): await self.d.drive(50,50,self.d.epoch)
        self.assertEqual(self.d.safety(),"Telemetry stale")
    async def test_reported_unknown_state(self):
        self.d.roverstate={}
        self.assertEqual(self.d.safety(),"Driving mode unavailable")
    async def test_rejected_command_disarms(self):
        await self.d.drive(50,50,self.d.epoch)
        cb=self.d.sio.emit.call_args.kwargs["callback"]
        await cb({"error":"Turn expired"})
        self.assertFalse(self.d.armed)
    async def test_stale_ack_disarms(self):
        self.d.pending_motion[1]=now()-2
        task=asyncio.create_task(self.d.watchdog())
        await asyncio.sleep(.12)
        task.cancel()
        await asyncio.gather(task,return_exceptions=True)
        self.assertFalse(self.d.armed)
    async def test_identity_format(self):
        self.assertRegex(self.d.cookie,r"^cu_[a-f0-9]{32}$")
