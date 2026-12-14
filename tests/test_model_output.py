import unittest
from policy import normalize_decision,motion
class ModelOutputTests(unittest.TestCase):
    def test_discrete(self):
        d,notes=normalize_decision({"action":"forward","clear":True,"pace":"fast","step":"long"})
        self.assertEqual(motion(d,500),(500,500,1.6))
        self.assertEqual(notes,[])
    def test_invalid_duration_recovered(self):
        d,notes=normalize_decision({"action":"forward","clear":True,"speed_fraction":".5","duration_seconds":5})
        self.assertEqual(motion(d,500),(250,250,2))
        self.assertTrue(notes)
    def test_bad_clearance_rejected(self):
        with self.assertRaises(ValueError): normalize_decision({"action":"forward","clear":"true"})
    def test_stop_ignores_duration(self):
        d,_=normalize_decision({"action":"stop","clear":False,"duration_seconds":0})
        self.assertEqual(motion(d,500),(0,0,0))
