"""Observe AUCell worker exit codes; never accept silently failed score workers."""
import importlib
from multiprocessing import Process


class CheckedProcess(Process):
    def join(self, timeout=None):
        result = super().join(timeout)
        if not self.is_alive() and self.exitcode not in (0, None):
            raise RuntimeError(f'Native AUCell child process exited with code {self.exitcode}')
        return result


def guard_aucell_workers():
    # The published AUCell code joins children without checking exit codes.
    # This observer changes error propagation only, not ranking or enrichment.
    module = importlib.import_module('pyscenic.aucell')
    module.Process = CheckedProcess
