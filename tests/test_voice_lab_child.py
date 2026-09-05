"""Exercise worker ownership using real, lightweight Python children."""

import subprocess
import sys
import tempfile
from pathlib import Path
import unittest

from voice_lab import child


class ChildLifecycleTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.processes = []

    def popen(self, *args, **kwargs):
        process = subprocess.Popen(*args, **kwargs)
        self.processes.append(process)
        self.addCleanup(self.reap, process)
        return process

    @staticmethod
    def reap(process):
        if process.poll() is None:
            process.kill()
            process.wait(timeout=5)
        for stream in (process.stdin, process.stdout, process.stderr):
            if stream is not None:
                stream.close()

    def launch(self, script, **kwargs):
        return child.start_child(
            (sys.executable, "-u", "-c", script),
            cwd=self.root, environment=None, popen=self.popen,
            diagnostic_path=self.root / "worker.log", expected_identity={"test": 1},
            timeout_seconds=1.5, **kwargs,
        )

    def test_large_diagnostics_do_not_block_readiness_or_graceful_close(self):
        process = self.launch(
            "import sys,json; sys.stderr.write('x'*262144); sys.stderr.flush(); "
            "print(json.dumps({'event':'ready','input_identity':{'test':1}})); "
            "sys.stdin.readline(); print(json.dumps({'event':'closed'}))"
        )
        child.close_child(process, timeout_seconds=1.5)
        self.assertEqual(process.returncode, 0)
        self.assertEqual((self.root / "worker.log").stat().st_size, 262144)

    def test_readiness_timeout_reaps_the_owned_child(self):
        with self.assertRaises(TimeoutError):
            self.launch("import time; time.sleep(60)")
        self.assertIsNotNone(self.processes[0].poll())

    def test_identity_mismatch_reaps_the_owned_child(self):
        with self.assertRaisesRegex(RuntimeError, "identity"):
            self.launch("import time; print('{\"event\":\"ready\",\"input_identity\":{}}'); time.sleep(60)")
        self.assertIsNotNone(self.processes[0].poll())

    def test_interrupt_during_startup_reaps_the_owned_child(self):
        def interrupt(_process):
            raise KeyboardInterrupt
        with self.assertRaises(KeyboardInterrupt):
            self.launch("import time; time.sleep(60)", on_started=interrupt)
        self.assertIsNotNone(self.processes[0].poll())

    def test_shutdown_error_is_not_accepted_as_complete_cleanup(self):
        process = self.launch(
            "import sys,time; print('{\"event\":\"ready\",\"input_identity\":{\"test\":1}}'); "
            "sys.stdin.readline(); print('{\"event\":\"error\",\"error\":\"close failed\"}'); time.sleep(60)"
        )
        with self.assertRaisesRegex(RuntimeError, "cleanup"):
            child.close_child(process, timeout_seconds=1.5)
        self.assertIsNotNone(process.poll())

    def test_closed_ack_with_nonzero_exit_is_rejected(self):
        process = self.launch(
            "import sys; print('{\"event\":\"ready\",\"input_identity\":{\"test\":1}}'); "
            "sys.stdin.readline(); print('{\"event\":\"closed\"}'); sys.exit(3)"
        )
        with self.assertRaisesRegex(RuntimeError, "cleanup"):
            child.close_child(process, timeout_seconds=1.5)
        self.assertEqual(process.poll(), 3)
