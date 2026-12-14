import unittest
from policy import hazard,motion,validate,integrate,CLIFFS

class PolicyTests(unittest.TestCase):
    def setUp(self):
        self.s={k:False for k in CLIFFS}
        self.s["bumpsAndWheelDrops"]={k:False for k in ("bumpLeft","bumpRight","wheelDropLeft","wheelDropRight")}
        self.state={"drivingMode":True}
        self.d={"action":"forward","confidence":.9,"clear":True,"observation":"Open floor","reason":"Clear","landmark":""}
    def test_clear(self):
        self.assertIsNone(hazard(self.s,self.state))
        self.assertEqual(motion(self.d,500),(150,150,.8))
    def test_cliff(self):
        self.s["cliffLeft"]=True
        self.assertEqual(hazard(self.s,self.state),"Cliff")
    def test_unknown(self):
        self.s.pop("cliffLeft")
        self.assertEqual(hazard(self.s,self.state),"Cliff coverage missing")
    def test_bump(self):
        self.s["bumpsAndWheelDrops"]["bumpRight"]=True
        self.assertEqual(hazard(self.s,self.state),"Bumper contact")
    def test_docked(self):
        self.state["docked"]=True
        self.assertEqual(hazard(self.s,self.state),"Docking or docked")
    def test_uncertainty(self):
        self.d["confidence"]=.4
        self.assertEqual(motion(self.d,90),(0,0,0))
    def test_invalid(self):
        self.d["action"]="raw"
        with self.assertRaises(ValueError): validate(self.d)
    def test_no_odometry(self):
        self.assertIsNone(integrate([0,0,0],{}))
        self.assertEqual(integrate([0,0,0],{"distanceMm":100,"angleDeg":0}),[100,0,0])
    def test_battery(self):
        self.state["battery"]={"needsCharge":True}
        self.assertEqual(hazard(self.s,self.state),"Battery requires charging")
if __name__=="__main__": unittest.main()
