import tempfile
import unittest
from driver import Driver
class RoverSelectionTests(unittest.TestCase):
    def test_candidates(self):
        with tempfile.TemporaryDirectory() as tmp:
            d=Driver(data_dir=tmp)
            d.session={"roster":[{"id":"ready"},{"id":"locked","locked":True},{"id":"docked","roverState":{"docked":True}},{"id":"private","private":{"enabled":True,"open":False}}]}
            self.assertEqual([r["id"] for r in d.rover_candidates()],["ready","docked"])
            d.db.close()
    def test_advertised_speed(self):
        with tempfile.TemporaryDirectory() as tmp:
            d=Driver(data_dir=tmp)
            d.target="r"
            d.session={"roster":[{"id":"r","maxWheelSpeed":300}]}
            self.assertEqual(d.wheel_limit(),300)
            d.speed=400
            self.assertEqual(d.wheel_limit(),300)
            d.speed=200
            self.assertEqual(d.wheel_limit(),200)
            d.db.close()
