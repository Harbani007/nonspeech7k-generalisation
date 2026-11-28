"""Zip the small result files (never *.pt, last.pt, .lock, waveform caches) for download.

  python server/zip_results.py /workspace/work/speech_results.zip /workspace/work/runs_k0_pc200 /workspace/work/speech_analysis
Paths are stored relative to /workspace/work. Prints the size and the largest members.
"""
import os
import sys
import zipfile

SKIP_EXT = (".pt", ".f16", ".tmp", ".lock", ".done")


def main():
    out, roots = sys.argv[1], sys.argv[2:]
    base = "/workspace/work"
    n, sizes = 0, []
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for root in roots:
            for dp, _, fs in os.walk(root):
                for f in fs:
                    if f.endswith(SKIP_EXT):
                        continue
                    p = os.path.join(dp, f)
                    z.write(p, os.path.relpath(p, base))
                    sizes.append((os.path.getsize(p), p))
                    n += 1
    print(f"{out}: {n} files, {os.path.getsize(out) / 1e6:.1f} MB zipped")
    for s, p in sorted(sizes, reverse=True)[:5]:
        print(f"  {s / 1e6:7.1f} MB  {p}")


if __name__ == "__main__":
    main()
