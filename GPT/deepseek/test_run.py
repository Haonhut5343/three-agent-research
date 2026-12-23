import json
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch
import run

class Tests(unittest.TestCase):
    def test_resume(self):
        plan = json.loads((run.ROOT/"plan.json").read_text())
        keys = ["dummy-one","dummy-two","dummy-three"]
        barrier = threading.Barrier(3, timeout=5)
        calls = []
        active = peak = 0
        lock = threading.Lock()
        def fake(key,prompt):
            nonlocal active, peak
            item = json.loads(prompt)
            with lock:
                active += 1
                peak = max(active,peak)
                calls.append(key)
            if len(item["previous"]) == 0:
                barrier.wait()
            time.sleep(.01)
            with lock:
                active -= 1
            assert key == keys[int(item["task"][1])-1]
            if key == keys[0] and calls.count(key)==2:
                return "invalid"
            return json.dumps(dict.fromkeys(run.FIELDS,item["task"]))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.assertEqual(run.run(plan,keys,root,fake),1)
            self.assertEqual(len(list(root.glob("*/*.json"))),7)
            self.assertEqual(run.run(plan,keys,root,fake),0)
            self.assertEqual(run.run(plan,keys,root,fake),0)
            self.assertEqual((peak,len(calls)),(3,10))
            for path in root.glob("*/*.json"):
                self.assertEqual(json.loads(path.read_text())["proposal"]["question"],path.parent.name)

    def test_duplicate_keys(self):
        with self.assertRaises(ValueError):
            run.run({}, ["a","a","b"], None)

    def test_deadline(self):
        with patch("run.remaining",return_value=0), patch("run.urllib.request.build_opener") as op:
            with self.assertRaises(ValueError):
                run.request("dummy","test")
            op.assert_not_called()

    def test_rate_limit(self):
        with patch("run.urllib.request.build_opener") as op, patch("run.time.sleep"):
            call = op.return_value.open
            call.side_effect = run.urllib.error.HTTPError(run.URL,429,"busy",{},None)
            with self.assertRaises(ValueError):
                run.request("dummy","test")
            self.assertEqual(call.call_count,4)
            for args in call.call_args_list:
                req = args.args[0]
                self.assertEqual(json.loads(req.data)["model"],"deepseek-v4.1-flash-1214-free")
