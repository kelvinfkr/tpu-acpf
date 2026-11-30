"""Record real terminal output at its measured pace as an MP4."""

import argparse
import os
from pathlib import Path
import shlex
import subprocess
import sys
from time import monotonic

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
SIZE = (1056, 558)
FPS = 20


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--font", default="DejaVuSansMono.ttf")
    args = parser.parse_args()
    out = ROOT / "docs/gallery"
    out.mkdir(parents=True, exist_ok=True)
    command = ["python", "-u", "benchmarks/demo_batch.py", "--case", "case300", "--batch", "1024"]
    env = {**os.environ, "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"}
    started = monotonic()
    events = []
    with subprocess.Popen([sys.executable, *command[1:], "--require-backend", "cpu"],
                          cwd=ROOT, env=env, stdout=subprocess.PIPE, text=True) as process:
        for line in process.stdout:
            events.append((monotonic() - started, line.rstrip()))
        if process.wait():
            raise RuntimeError("The CPU demo failed.")
    command += ["--require-backend", "cpu"]
    setup = "OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1"
    prompt = "$ " + shlex.join(command)
    cpu = next((line.partition(":")[2].strip()
                for line in Path("/proc/cpuinfo").read_text().splitlines()
                if line.startswith("model name")), "CPU")
    transcript = [f"# {cpu}", f"$ export {setup}", prompt, *(line for _, line in events),
                  f"# Wall time to final output: {events[-1][0]:.2f} s"]
    (out / "terminal_run.txt").write_text("\n".join(transcript) + "\n")
    font = ImageFont.truetype(args.font, 18)
    header = ImageFont.truetype(args.font, 20)
    small = ImageFont.truetype(args.font, 14)
    width, height = SIZE
    intro = .7
    finish = intro + events[-1][0]

    def render(elapsed):
        im = Image.new("RGB", SIZE, "#e6edf5")
        d = ImageDraw.Draw(im)
        d.rounded_rectangle((25, 20, width-25, height-20), radius=15, fill="#101c2c")
        d.line((46, 71, width-46, 71), fill="#364659", width=1)
        for x, col in ((51, "#f89480"), (69, "#ffd086"), (87, "#76ddb2")):
            d.ellipse((x-4, 43, x+5, 52), fill=col)
        d.text((115, 34), "TPU-ACPF   /   CPU runtime demo", font=header, fill="#edf4fc")
        d.text((51, 91), f"$ export {setup}", font=font, fill="#91a8bf")
        d.text((51, 124), "$ python -u benchmarks/demo_batch.py --case case300", font=font, fill="#9be8df")
        d.text((74, 151), "--batch 1024 --require-backend cpu", font=font, fill="#9be8df")
        for i, (t, line) in enumerate(events):
            if t + intro <= elapsed:
                result = line.startswith(("Warm median", "Converged"))
                d.text((52, 193 + 27*i), line, font=font, fill="#a6f3b9" if result else "#e4ecf4")
        d.line((46, height-63, width-46, height-63), fill="#364659", width=1)
        d.text((52, height-46), cpu, font=small, fill="#adc1d6")
        d.text((width-262, height-46), f"Wall time {min(max(0., elapsed-intro), events[-1][0]):5.2f} s",
               font=small, fill="#adc1d6")
        return im

    command = ["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
               "-video_size", f"{width}x{height}", "-framerate", str(FPS), "-i", "-",
               "-an", "-c:v", "libx264", "-crf", "20", "-pix_fmt", "yuv420p",
               "-movflags", "+faststart", str(out / "terminal_demo.mp4")]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
        for i in range(round((finish + 2.8) * FPS)):
            encoder.stdin.write(render(i/FPS).tobytes())
        encoder.stdin.close()
        if encoder.wait():
            raise RuntimeError("Could not encode the terminal recording.")
    render(finish + 1).save(out / "terminal_demo.png", optimize=True)
    print("\n".join(transcript))


if __name__ == "__main__":
    main()
