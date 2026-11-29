import unittest
from tools import dory_owned_job_identity as c


class Fake:
    def __init__(self):
        self.calls=[];self.belongs=True;self.born=20;self.actual_pid=7;self.living=True;self.race=False
    def pids(self,j):self.calls.append("pids");return[7]
    def open(self,p):self.calls.append("open");return"held"
    def close(self,h):self.calls.append("close")
    def pid(self,h):return self.actual_pid
    def member(self,h,j):self.calls.append("member");return self.belongs
    def generation(self,h):self.calls.append("generation");return self.born
    def alive(self,h):return self.living
    def image(self,h):
        self.calls.append("image")
        if self.race:self.belongs=False
        return"fixture.exe"
    def disk_hash(self,p):self.calls.append("hash");return"a"*64


class OwnedIdentityTests(unittest.TestCase):
    def test_held_identity_requires_membership_and_generation_before_path(self):
        f=Fake();r=c.collect("private",10,f)
        self.assertTrue(r["complete"]);self.assertEqual(r["members"][0]["creation_filetime"],20)
        self.assertLess(f.calls.index("member"),f.calls.index("image"))
        self.assertLess(f.calls.index("generation"),f.calls.index("image"))
        self.assertEqual(f.calls[-1],"close")

    def test_foreign_reused_old_or_exited_pid_never_reads_image(self):
        for attr,value in(("belongs",False),("born",1),("actual_pid",9),("living",False)):
            f=Fake();setattr(f,attr,value)
            r=c.collect("private",10,f)
            with self.subTest(attr=attr):
                self.assertFalse(r["complete"]);self.assertNotIn("image",f.calls)
                self.assertNotIn("hash",f.calls);self.assertEqual(f.calls.count("open"),1)
                self.assertEqual(f.calls.count("close"),1)

    def test_post_open_race_is_unknown_not_attributed_or_reopened(self):
        f=Fake();f.race=True;r=c.collect("private",10,f)
        self.assertFalse(r["complete"])
        self.assertFalse(r["members"][0]["identity_attribution_allowed"])
        self.assertNotIn("executable_path",r["members"][0]);self.assertEqual(f.calls.count("open"),1)

    def test_incomplete_job_query_is_unknown(self):
        f=Fake()
        def fail(j):raise ValueError("bounded query incomplete")
        f.pids=fail
        r=c.collect("private",10,f);self.assertFalse(r["complete"]);self.assertEqual(r["members"],[])
