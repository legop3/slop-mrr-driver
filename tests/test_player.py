import unittest
import tempfile
import sqlite3
from player import parse_action, schema_for, PlayerMemory, VisualHistory, DEFAULT_MISSION
class PlayerTests(unittest.TestCase):
    def test_drive_preserves_direction(self):
        d=parse_action({"action":"drive","args":{"left":-300,"right":200,"seconds":1.2}},["drive"],500)
        self.assertEqual(d["args"],{"left":-300,"right":200,"seconds":1.2})
    def test_keyboard_controls(self):
        for control,pair in (("forward",(275,275)),("left",(-275,275)),("right",(275,-275)),("reverse",(-275,-275))):
            d=parse_action({"action":control,"pace":"normal","step":"normal"},["drive"],500)
            self.assertEqual((d["args"]["left"],d["args"]["right"]),pair)
            self.assertEqual(d["args"]["seconds"],.8)
        with self.assertRaises(ValueError): parse_action({"action":"drive","args":{"left":0,"right":0,"seconds":2}},["drive"],500)
        self.assertNotIn("drive",schema_for(["drive","wait"])["properties"]["action"]["enum"])
    def test_visual_assessment_is_retained(self):
        d=parse_action({"action":"left","pace":"normal","step":"short","left_path":"open","ahead_path":"blocked","right_path":"unknown","reason":"Wall ahead"},["drive"],500)
        self.assertEqual(d["paths"],{"left":"open","ahead":"blocked","right":"unknown"})
        self.assertEqual(d["reason"],"Wall ahead")
        self.assertEqual(d["control"],"left")
    def test_invalid_commands(self):
        for raw in ({"action":"drive","args":{"left":1}},{"action":"raw","args":{}},{"action":"drive","args":{"left":True,"right":1,"seconds":1}}):
            with self.assertRaises(ValueError): parse_action(raw,["drive"],500)
    def test_permissions_and_bounds(self):
        with self.assertRaises(ValueError): parse_action({"action":"drive","args":{}},["chat"],500)
        d=parse_action({"action":"drive","args":{"left":800,"right":-900,"seconds":9}},["drive"],300)
        self.assertEqual(d["args"],{"left":300,"right":-300,"seconds":3})
    def test_chat(self):
        self.assertEqual(parse_action({"action":"speak","args":{"text":"Hello!"}},["speak"],500)["args"]["text"],"Hello!")
    def test_memory_survives_restart(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=tmp+"/memory.sqlite"
            db=sqlite3.connect(path); p=PlayerMemory(db)
            p.remember({"intention":"Find the shelf","memory":"I like the shelf"})
            p.remember({"intention":"Find the shelf","memory":"I like the shelf"})
            db.close()
            db=sqlite3.connect(path); p=PlayerMemory(db)
            self.assertEqual(p.intention,"Find the shelf")
            self.assertEqual(p.notes(),["I like the shelf"])
            db.close()
    def test_visual_history(self):
        h=VisualHistory()
        h.add(1,b"first",[0,0,0]); h.add(3,b"second",[1,0,0])
        self.assertEqual([x[1] for x in h.choose(3,b"second",[1,0,0])],[b"first",b"second"])
        h.add(4,b"third",[10,0,0])
        self.assertEqual([x[1] for x in h.choose(4,b"third",[10,0,0])],[b"second",b"third"])
        h.clear()
        self.assertEqual(len(h.choose(5,b"new",None)),1)
