"""GPU memory one process holds during a default fit on the scaling data: its highest use in nvidia-smi, every 20 ms. It includes the
CUDA context and memory the engine keeps reserved. A fresh process per size. In a container this needs the host's process ids
(docker --pid=host).   python bench/gpu_memory.py 1000000   (DIM=3: 3-D)"""
import os, subprocess, sys, threading, time
import numpy as np
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
QUERY = ['nvidia-smi', '--query-compute-apps=pid,used_memory', '--format=csv,noheader,nounits', '-lms', '20']


def child(n):
    from anchormap import AnchorMap
    rng = np.random.default_rng(0); C = rng.normal(0, 6, (20, 50)).astype(np.float32)
    X = (C[rng.integers(0, 20, n)] + rng.normal(0, 1, (n, 50))).astype(np.float32)
    m = AnchorMap(device='cuda', random_state=0, n_components=int(os.environ.get('DIM', 2))); m.fit_transform(X); print(m.info_['engine'], flush=True); time.sleep(.3)


if __name__ == '__main__':
    if sys.argv[1] == 'child':
        child(int(sys.argv[2])); sys.exit()
    for n in sys.argv[1:]:
        seen = []; watch = subprocess.Popen(QUERY, stdout=subprocess.PIPE, text=True)
        thread = threading.Thread(target=lambda: seen.extend(x.split(',') for x in watch.stdout if ',' in x), daemon=True); thread.start()
        fit = subprocess.Popen([sys.executable, os.path.abspath(__file__), 'child', n], stdout=subprocess.PIPE, text=True)
        out = fit.communicate()[0]; watch.kill(); thread.join()
        mine = [int(m) for pid, m in seen if int(pid) == fit.pid]
        if fit.returncode or not mine:
            sys.exit('the fit failed, or nvidia-smi does not show its process')
        print(f'{n} rows: {max(mine) * 2**20 / 1e9:.1f} GB ({out.split()[-1]} engine)', flush=True)
