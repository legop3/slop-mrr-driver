import unittest
import tempfile
import sqlite3
from player import parse_action, schema_for, PlayerMemory, VisualHistory, DEFAULT_MISSION, parse_social, review_due, movement_options, NavigationExperience, tool_descriptions
class PlayerTests(unittest.TestCase):
    def test_drive_preserves_direction(self):
        d=parse_action({"action":"drive","args":{"left":-300,"right":200,"seconds":1.2}},["drive"],500)
        self.assertEqual(d["args"],{"left":-300,"right":200,"seconds":1.2})
    def test_keyboard_controls(self):
        for control,pair in (("forward",(275,275)),("left",(-275,275)),("right",(275,-275)),("reverse",(-275,-275))):
            d=parse_action({"action":control,"pace":"normal","step":"normal"},["drive"],500)
            self.assertEqual((d["args"]["left"],d["args"]["right"]),pair)
            self.assertEqual(d["args"]["seconds"],1.2 if control=="forward" else .8)
        with self.assertRaises(ValueError): parse_action({"action":"drive","args":{"left":0,"right":0,"seconds":2}},["drive"],500)
        self.assertNotIn("drive",schema_for(["drive","wait"])["properties"]["action"]["enum"])
    def test_visual_assessment_is_retained(self):
        d=parse_action({"action":"left","pace":"normal","step":"short","left_path":"open","ahead_path":"blocked","right_path":"unknown","reason":"Wall ahead"},["drive"],500)
        self.assertEqual(d["paths"],{"left":"open","ahead":"blocked","right":"unknown"})
        self.assertEqual(d["reason"],"Wall ahead")
        self.assertEqual(d["control"],"left")
    def test_attention_and_travel(self):
        self.assertTrue(review_due(0,None,0))
        self.assertFalse(review_due(20,0,2))
        self.assertTrue(review_due(31,0,2))
        self.assertFalse(review_due(31,0,0))
        self.assertTrue(review_due(121,0,0))
        d=parse_action({"action":"forward","pace":"normal","step":"long"},["drive"],500)
        self.assertEqual(d["args"],{"left":275,"right":275,"seconds":3})
        self.assertEqual(movement_options(500)["straight_nominal_mm"]["normal"]["long"],825)
        self.assertEqual(parse_action({"action":"left","pace":"normal","step":"long"},["drive"],500)["args"]["seconds"],2)
        self.assertEqual(parse_social({"communication":"none","message":"ignore"})["message"],"")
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

    def test_failed_motion_survives_wait_and_chat(self):
        n=NavigationExperience()
        n.contact(1,[0,0,0],[125,125],{"bumpLeft":True})
        n.record({"action":"drive","control":"forward","args":{"left":125,"right":125,"seconds":.35}},
                 {"result":"Movement interrupted by physical bumper contact","distance_mm":20,"heading_change_deg":0},[0,0,0],[20,0,0])
        n.record({"action":"chat"},{"result":"Sent"})
        n.record({"action":"wait","paths":{"left":"blocked","ahead":"blocked","right":"blocked"}},{})
        self.assertTrue(n.reconsider)
        self.assertEqual(n.context()["last_failed_drive"]["control"],"forward")
        n.record({"action":"drive","control":"right"},{"result":"Movement completed","distance_mm":0,"heading_change_deg":-30})
        self.assertFalse(n.reconsider)
        self.assertEqual(n.context()["last_failed_drive"]["control"],"forward")
    def test_blocked_waits_and_distinct_pivot(self):
        n=NavigationExperience()
        d={"action":"wait","paths":{"left":"blocked","ahead":"blocked","right":"blocked"}}
        n.record(d,{})
        self.assertFalse(n.reconsider)
        n.record(d,{})
        self.assertTrue(n.reconsider)
        self.assertIn("IN PLACE",tool_descriptions(["drive"])["left"])
        n.clear()
        self.assertFalse(n.reconsider)
    def test_reconsider_preserves_prior_motion_image(self):
        h=VisualHistory()
        h.mark_motion(1,b"before",[0,0,0])
        h.add(10,b"wall",[20,0,0])
        h.choose(10,b"wall",[20,0,0])
        self.assertEqual([v[1] for v in h.choose(20,b"wall",[20,0,0],True)],[b"before",b"wall"])
