import tempfile
import unittest
from driver import Driver, fit_input, json_size
from player import InferenceBudget
class InferenceBudgetTests(unittest.TestCase):
    def test_context_pressure_does_not_change_context(self):
        b=InferenceBudget()
        initial=b.text_limit(4096)
        b.observe(4096,4010,86,"length")
        self.assertTrue(b.compact)
        self.assertEqual(b.last_remaining,86)
        self.assertLess(b.text_limit(4096),initial)
        b.observe(4096,2100,130,"stop")
        self.assertTrue(b.compact)
        self.assertEqual(b.failure(),3)
        self.assertEqual(b.failure(),6)
        for _ in range(10): delay=b.failure()
        self.assertEqual(delay,30)
        b.success()
        self.assertEqual(b.failures,0)
    def test_output_cap_is_not_context_pressure(self):
        b=InferenceBudget()
        b.observe(4096,2000,320,"length")
        self.assertFalse(b.compact)
    def test_budget_counts_utf8_and_metadata(self):
        core={"safety":"cliff","available_tools":["wait"],"camera_views":[{"panel":"current"}]}
        ctx=fit_input(core,{"chat":["🙂"*100]*10,"memory":["safe"]},200)
        self.assertLessEqual(json_size(ctx),200)
        self.assertEqual(ctx["safety"],"cliff")
        self.assertEqual(ctx["camera_views"],core["camera_views"])
    def test_physical_context_survives_compaction(self):
        with tempfile.TemporaryDirectory() as tmp:
            d=Driver(data_dir=tmp)
            d.sensors={"cliffLeft":True,"bumpsAndWheelDrops":{"bumpLeft":True},"lightBumper":{"left":True,"right":False}}
            d.navigation.record({"action":"drive","control":"forward","args":{"left":125,"right":125,"seconds":.35}},{"result":"Movement interrupted by physical bumper contact","distance_mm":20})
            d.inference_budget.observe(4096,4010,86,"length")
            ctx=d.context({"available_tools":["left","right","wait"],"camera_views":[{"panel":"current"}]})
            self.assertTrue(ctx["sensors"]["cliffLeft"])
            self.assertTrue(ctx["sensors"]["bumpsAndWheelDrops"]["bumpLeft"])
            self.assertTrue(ctx["sensors"]["lightBumper"]["left"])
            self.assertEqual(ctx["navigation_experience"]["last_failed_drive"]["control"],"forward")
            self.assertEqual(d.ctx,4096)
            d.db.close()
