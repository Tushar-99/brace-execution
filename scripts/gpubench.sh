#!/bin/bash
nvidia-smi --query-gpu=index,name,temperature.gpu,clocks.sm,fan.speed --format=csv,noheader
/wd/users/s24124/BRACE/.venv/bin/python -I -c "
import torch, time
x = torch.randn(4096, 4096, device='cuda'); torch.cuda.synchronize()
for r in range(4):
    t = time.time(); n = 0
    while time.time() - t < 15:
        y = x @ x; n += 1
    torch.cuda.synchronize(); dt = time.time() - t
    print(f'round {r}: {2*4096**3*n/dt/1e12:.2f} TFLOP/s', flush=True)
"
nvidia-smi --query-gpu=index,temperature.gpu,clocks.sm,fan.speed --format=csv,noheader
