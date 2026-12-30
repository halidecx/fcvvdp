"""Run with Python 3 and z3-solver. Each query searches for a violating assignment."""
from pathlib import Path
import re
from z3 import And, If, Ints, Not, Or, Reals, Solver, sat, unsat

src = Path(__file__).resolve().parents[1] / "src"
header = (src / "internal.h").read_text()
zig = (src / "main.zig").read_text()


def constant(name):
    return int(re.search(r"#define CVVDP_" + name + r" (\d+)", header)[1])


def prove(name, assumptions, *claims):
    solver = Solver()
    solver.add(*assumptions)
    if solver.check() != sat:
        raise AssertionError(("inconsistent or unknown premises", name))
    solver.add(Not(And(*claims)))
    result = solver.check()
    if result != unsat:
        raise AssertionError((name, result, solver.model()))
    print("proved", name)


def low(a, b):
    return If(a < b, a, b)


def high(a, b):
    return If(a > b, a, b)


r = constant("GAUSSIAN_SIZE")
tile = constant("TILE_W")
blur, diff = constant("BLUR_SLOTS"), constant("DIFF_SLOTS")
threads = constant("MAX_THREADS")
imax = 2**31 - 1
w, h, x, end, i, n, k, y, a, b = Ints("w h x end i n k y a b")
dims = [w > 0, w <= imax//32, h > 0, h <= imax//32]
sw, sh = (w+1)/2, (h+1)/2
prove("signed row, border, strip and batch products", dims,
      12*w <= imax, 2*(sw+2)+2*sh+8 <= imax, 2*threads*sh <= 2**63-1,
      8*(sh+1)+4*threads <= imax, 2*h+16 <= imax, 2*w+18 <= imax)
prove("pyramid scratch shrinks", dims, sw <= w, sh <= h, (sw+1)/2 <= sw, (sh+1)/2 <= sh)
# strip boundary f(i) = floor(i*sh/n). Adjacent strips share the same endpoint.
prove("strip endpoints and doubled ownership", [h > 0, n > 0, i >= 0, i < n,
      a*n <= i*sh, i*sh < (a+1)*n, b*n <= (i+1)*sh, (i+1)*sh < (b+1)*n],
      a >= 0, a <= b, b <= sh, Or(i != 0, a == 0), Or(i+1 != n, low(2*b,h) == h))
# At the end of a paired production step at most one extra row is live.
for batch in (1, 4):
    last = low(h-1, y+batch-1+r)+1
    prove(f"live blur/diff rows, batch {batch}", [y >= 0, y+batch <= h],
          last-high(0,y-r) < blur, last-y < diff)
for size in (blur, diff, 4, 5):
    prove(f"modulo {size} injective on live window", [a >= 0, b > a, b-a < size],
          a % size != b % size)
# The temporal head moves backwards by one. Old ages shift up by one.
head, age, new = Ints("head age new")
prove("temporal ring advance", [n >= 2, head >= 0, head < n, age >= 0, age < n-1,
      new == If(head == 0,n-1,head-1)],
      new >= 0, new < n, If(new+age+1 >= n,new+age+1-n,new+age+1) ==
      If(head+age >= n,head+age-n,head+age))
lo, hi = high(0,x-r), low(w,end+r)
hw = hi-lo
count = (hi+1)/2-lo/2
stride = ((hw+23)/8)*8
window = [x >= 0, end > x, end <= w, end-x <= tile]
prove("clipped halo, expansion and scratch stride", window,
      hw <= low(w,tile)+2*r, count+2 <= stride, 2*count <= stride,
      lo/2+count+2 <= sw+2, end-lo <= hw, stride >= hw+16,
      stride <= ((low(w,tile)+2*r+23)/8)*8)
prove("horizontal tap is inside halo", window+[x <= i, i < end, k >= -r, k <= r,
      i+k >= 0, i+k < w], i+k >= lo, i+k < hi)
for lanes, needed in ((4,14),(8,18)):
    prove(f"reduce loads and stores ({lanes} lanes)", [i >= 1, 2*i+needed <= w],
          2*i-2 >= 0, 2*i+(13 if lanes == 4 else 17) < w, i+lanes <= sw)
for limit in (constant("CSF_FINE_SIZE"),4096):
    idx = low(i,limit-1)
    prove(f"interpolation endpoints {limit}", [i >= 0, i <= limit], idx >= 0, idx+1 <= limit)
prove("YUV chroma loads and interleaved stores", [i >= 2, i+8 <= sw-2, 2*(i+8) <= w],
      i-2 >= 0, i+2+7 < sw, 2*i+15 < w)
# The sleep handshake in each direction has two ordered pairs of SC events.
# If the waiter misses publication then the publisher must observe registration.
register, check, publish, inspect = Ints("register check publish inspect")
prove("SC sleep handshake", [register < check, publish < inspect],
      Or(publish <= check, register <= inspect))
# In the five-row reduction, the first two slots are replaced and the base advances by two.
prove("rolling five-row reuse", [a >= 0, a < 5, i >= 0, i < 5],
      ((a+2)%5+i)%5 == (a+If(i < 3,i+2,i-3))%5)
prove("worker scratch for all channel counts", dims+[n >= 3,n <= 4],
      6*n+7+n+n*(blur+diff)+16 <= 4*(7+blur+diff)+7+16,
      2*w+20*sw <= 6*w+30*sw, 5*sw <= 6*w+30*sw)
prove("row reflection on non-baseband levels", [w >= 8, x >= -4, x <= w+3],
      If(x < 0,-x-1,If(x >= w,2*w-x-2,x)) >= 0,
      If(x < 0,-x-1,If(x >= w,2*w-x-2,x)) < w)
# Exact real arithmetic only. No assumption of IEEE reassociation.
p, m = Reals("p m")
prove("mask normalization", [p >= 0, m > 0], p/(m+p) >= 0, p/(m+p) < 1)
# Check the actual Zig shuffle masks by executing them on distinct symbolic lane labels.
for func, names in (("storeRgb8", "rgb"), ("storeInterleaved8", ["even","odd"])):
    body = zig.split("fn "+func+"(",1)[1].split("\n    }",1)[0]
    env = {s: [(s,j) for j in range(8)] for s in names}
    out = [None]*(8*len(names))
    for target, left, right, mask in re.findall(
            r"(?:const )?(\w+|dst\[\d+\.\.\d+\]\.\*) = @shuffle\(f32, (\w+), (\w+), \[8\]i32\{([^}]+)",body):
        lanes = [env[left][v] if v >= 0 else env[right][~v] for v in map(int,mask.split(","))]
        if target.startswith("dst["):
            start, stop = map(int,target[4:-3].split(".."))
            out[start:stop] = lanes
        else:
            env[target] = lanes
    if out != [(s,j) for j in range(8) for s in names]:
        raise AssertionError((func, out))
    print("verified all lanes",func)
