"""GPU memory a process holds during one default fit on the scaling data, seen from outside: highest memory in use on the card
(nvidia-smi, every 50 ms) minus the level before the process started. It includes the CUDA context and memory the engine keeps
reserved. A fresh process per fit; run it with nothing else on the card.   python bench/gpu_memory.py 1000000"""
import os, subprocess, sys, threading, time
import numpy as np
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
QUERY = ['nvidia-smi', '--query-gpu=memory.used', '--format=csv,noheader,nounits']


def child(n):
    from anchormap import AnchorMap
    rng = np.random.default_rng(0); C = rng.normal(0, 6, (20, 50)).astype(np.float32)
    X = (C[rng.integers(0, 20, n)] + rng.normal(0, 1, (n, 50))).astype(np.float32)
    m = AnchorMap(device='cuda', random_state=0); m.fit_transform(X); print(m.info_['engine'], flush=True); time.sleep(.3)


def used():
    return int(subprocess.run(QUERY, capture_output=True, text=True, check=True).stdout.split()[0])


if __name__ == '__main__':
    if sys.argv[1] == 'child':
        child(int(sys.argv[2])); sys.exit()
    for n in sys.argv[1:]:
        before = max(used() for _ in range(5)); seen = []
        watch = subprocess.Popen(QUERY + ['-lms', '50'], stdout=subprocess.PIPE, text=True)
        thread = threading.Thread(target=lambda: seen.extend(int(x) for x in watch.stdout if x.strip()), daemon=True); thread.start()
        out = subprocess.run([sys.executable, os.path.abspath(__file__), 'child', n], capture_output=True, text=True, check=True).stdout
        watch.kill(); thread.join()
        print(f'{n} rows: {(max(seen) - before) * 2**20 / 1e9:.1f} GB ({out.split()[-1]} engine)', flush=True); time.sleep(2)
