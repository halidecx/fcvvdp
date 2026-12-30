"""End-to-end checks on generated fixtures, including errors and JSON escaping."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile


def run(*args, error=None):
    p = subprocess.run([sys.argv[1], "-j", *args], capture_output=True, timeout=30)
    output = p.stdout + p.stderr
    if error:
        assert p.returncode and error.encode() in output, output
    else:
        assert not p.returncode, output
        return json.loads(output)


with tempfile.TemporaryDirectory() as folder:
    root = Path(folder)
    pam = root / 'gray "alpha"\\.pam'
    pam.write_bytes(b"P7\nWIDTH 5\nHEIGHT 3\nDEPTH 2\nMAXVAL 255\nTUPLTYPE GRAYSCALE_ALPHA\nENDHDR\n"
                    + bytes(range(30)))
    pgm = root / "gray.pgm"
    pgm.write_bytes(b"P5\n5 3\n255\n" + bytes(range(0,30,2)))
    result = run(pam, pgm)
    assert result["reference"] == str(pam) and result["jod"] == 10
    assert (result["width"],result["height"]) == (5,3)
    run("-m", "typo", pam, pgm, error="InvalidDisplayModel")
    green, magenta = root / "green.ppm", root / "magenta.ppm"
    for path, pixel in ((green, (0,255,0)), (magenta, (255,0,255))):
        path.write_bytes(b"P6\n127 127\n255\n" + bytes(pixel)*127*127)
    assert run(green, magenta)["jod"] < 0
    a, b = root / "a.y4m", root / "b.y4m"
    for path, rate in ((a,"30:1"), (b,"60:2")):
        path.write_bytes(f"YUV4MPEG2 W130 H130 F{rate} Ip C420jpeg\n".encode() +
                         (b"FRAME\n" + bytes(i%256 for i in range(130*130*3//2)))*3)
    result = run("-t", "4", a, b)
    assert result["frames"] == 3 and result["jod"] == 10
    b.write_bytes(b.read_bytes().replace(b"60:2", b"60:1"))
    run(a, b, error="FrameRateMismatch")
    b.write_bytes(a.read_bytes().split(b"FRAME\n",1)[0])
    run(a, b, error="FrameCountMismatch")
print("CLI invariants passed")
