import tempfile
import unittest
from driver import Driver
from settings import DEFAULTS,validate_settings,model_name
class SettingsTests(unittest.IsolatedAsyncioTestCase):
    async def test_persist(self):
        with tempfile.TemporaryDirectory() as tmp:
            d=Driver(data_dir=tmp)
            await d.save_config({"mrr_url":"https://example.com/","nickname":"Robot","max_speed":50,"ui_password":"secret","admin_token":"token"})
            self.assertEqual(d.url,"https://example.com")
            self.assertEqual(d.speed,50)
            self.assertNotIn("ui_password",d.public_config())
            self.assertNotIn("admin_token",d.public_config())
            d.db.close()
            d=Driver(data_dir=tmp)
            self.assertEqual(d.config["nickname"],"Robot")
            self.assertEqual(d.config["ui_password"],"secret")
            self.assertEqual(d.config["max_speed"],50)
            self.assertFalse(d.armed)
            d.db.close()
    def test_validation(self):
        for changes in ({"mrr_url":"file:///tmp"},{"mrr_url":"https://example.com/abc"},{"max_speed":501},{"require_cliff":"false"},{"model":"../bad"},{"cookie_user_id":"wrong"}):
            with self.subTest(changes=changes),self.assertRaises(ValueError):
                validate_settings(changes,DEFAULTS)
        self.assertEqual(model_name("qwen3-vl"),"qwen3-vl:latest")
