"""One process owns both SPI boards; legacy and LZC2 cannot run concurrently."""
import os
import threading
_lock=None
_mutex=threading.Lock()

def claim():
    global _lock
    if os.name!='posix':return
    import fcntl
    with _mutex:
        if _lock is None:
            handle=open('/tmp/lingzu_spi_owner.lock','a+b')
            try:fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except Exception:handle.close();raise RuntimeError('SPI owned by another service/bench process')
            _lock=handle # retained until process exit, shared by all controllers
