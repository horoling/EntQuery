"""Independent stopping for the moving-particle EntQuery loop.

The sampled .995 rule ONLY triggers a check. A return requires a fresh,
fixed-history posterior audit. Ideal continuous RNG / real arithmetic and the
uniform simplex, known IID theta model are the scope of the risk statement.
"""
import json
from pathlib import Path
import selectors
import subprocess
import time



def save(path, value):
    Path(path).write_text(json.dumps(value, indent=2)+'\n')


class AuditSession:
    """One immutable history/candidate; advance without restarting its RNG."""
    def __init__(self, binary, cpath, history, stages, seed, log):
        self.process = subprocess.Popen(
            [str(binary), str(cpath), str(history), str(stages), '0', str(seed),
             '1000000000', '--interactive'],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log,
            text=True, bufsize=1)
        self.selector = selectors.DefaultSelector()
        self.selector.register(self.process.stdout, selectors.EVENT_READ)
        try:
            self.ready = self.read(30)
            if not self.ready.get('ready'):
                raise RuntimeError('Auditor failed to initialize')
        except BaseException:
            self.close()
            raise

    def read(self, timeout):
        if not self.selector.select(timeout):
            raise TimeoutError('Independent auditor timed out')
        line = self.process.stdout.readline()
        if not line:
            raise RuntimeError(f'Independent auditor exited {self.process.poll()}')
        return json.loads(line)

    def advance(self, seconds):
        self.process.stdin.write(f'advance {seconds:.17g}\n')
        self.process.stdin.flush()
        return self.read(seconds+10)

    def close(self):
        if self.process.poll() is None:
            try:
                self.process.stdin.write('quit\n')
                self.process.stdin.flush()
                self.process.wait(timeout=5)
            except (BrokenPipeError, subprocess.TimeoutExpired):
                self.process.kill()
                self.process.wait(timeout=5)
        self.selector.close()
        self.process.stdout.close()
        self.process.stdin.close()
