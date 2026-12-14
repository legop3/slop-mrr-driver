import tempfile
import unittest
from unittest.mock import AsyncMock
from driver import Driver
from policy import validate
class NicknameTests(unittest.IsolatedAsyncioTestCase):
    async def test_rename_persists_without_reconnect(self):
        with tempfile.TemporaryDirectory() as tmp:
            d=Driver(data_dir=tmp)
            d.sio.connected=True
            d.ack=AsyncMock(return_value={"success":True,"nickname":"Orbit"})
            cookie=d.cookie
            self.assertTrue(await d.rename("Orbit",d.epoch))
            self.assertEqual(d.config["nickname"],"Orbit")
            d.ack.assert_awaited_once_with("nickname:set",{"nickname":"Orbit"})
            self.assertEqual(d.cookie,cookie)
            self.assertFalse(await d.rename("Nova",d.epoch))
            d.last_rename=0
            d.ack.return_value={"success":True,"nickname":"Nova"}
            self.assertTrue(await d.rename("Nova",d.epoch))
            d.db.close()
            other=Driver(data_dir=tmp)
            self.assertEqual(other.config["nickname"],"Nova")
            self.assertEqual(other.cookie,cookie)
            other.db.close()
    async def test_stale_or_invalid_proposal(self):
        with tempfile.TemporaryDirectory() as tmp:
            d=Driver(data_dir=tmp)
            d.sio.connected=True
            d.ack=AsyncMock()
            self.assertFalse(await d.rename("Bad\nName",d.epoch))
            self.assertFalse(await d.rename("Nova",d.epoch-1))
            self.assertFalse(await d.rename("",d.epoch))
            d.ack.assert_not_awaited()
            d.db.close()
    def test_planner_nickname_optional(self):
        data={"action":"stop","confidence":1,"clear":True,"observation":"floor","reason":"waiting","landmark":""}
        self.assertEqual(validate(data),data)
        self.assertEqual(validate({**data,"nickname":"Nova"})["nickname"],"Nova")
