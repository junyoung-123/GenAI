"""One local GPU job at a time. The four objects run side by side; two GPU steps at once ran out of GPU memory (place_init
next to two fit_refine), and a candidate lost that way changes the result by chance. Importing this module waits for
/tmp/sf_isaac.lock, the lock Isaac Sim already runs under (flock), and holds it until the process ends."""
import fcntl, sys, time
_f = open('/tmp/sf_isaac.lock', 'a'); _t = time.time(); fcntl.flock(_f, fcntl.LOCK_EX)
if time.time() - _t > 1: print(f'[gpu] waited {time.time() - _t:.0f} s for the GPU', file=sys.stderr, flush=True)
