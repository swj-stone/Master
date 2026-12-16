"""Windows adapter for the two flock operations in LoopGT's optional build cache."""
import os
import msvcrt

LOCK_EX = 2
LOCK_NB = 4
LOCK_UN = 8


def flock(file, mode):
    """Lock one byte at offset zero. Unsupported operations fail closed."""
    action = {LOCK_EX | LOCK_NB: msvcrt.LK_NBLCK, LOCK_UN: msvcrt.LK_UNLCK}.get(mode)
    if action is None:
        raise NotImplementedError(mode)
    fd = file.fileno()
    os.lseek(fd, 0, os.SEEK_SET)
    msvcrt.locking(fd, action, 1)
