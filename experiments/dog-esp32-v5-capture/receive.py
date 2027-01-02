"""Decode selected PCM16 blocks from the ESP32 capture port or a saved stream."""

import argparse
import csv
import json
import math
import struct
import sys
import wave
import zlib
from pathlib import Path

MAGIC = b"TDG5PCM1"
HEADER = struct.Struct("<8sIIIIf")
START, END, GAP, SCORED, CANDIDATE, PRESENT, CONFIRMED, NOTIFY = (
    1 << i for i in range(8)
)
HOP = 8000
RATE = 16000


class Receiver:
    """A clip is complete only after a valid END packet with the expected index."""

    def __init__(self, sink):
        self.sink = sink
        self.buf = bytearray()
        self.waiting = None
        self.errors = 0
        self.partial = False

    def stop(self, reason):
        if self.waiting is not None:
            self.sink.end(reason)
            self.waiting = None
        self.partial = False

    def reject(self):
        self.errors += 1
        self.stop("damaged")

    def feed(self, chunk):
        b = self.buf
        b.extend(chunk)
        while len(b) >= len(MAGIC):
            at = b.find(MAGIC)
            if at != 0:
                if self.waiting is not None:
                    self.reject()
                del b[: at if at > 0 else len(b) - len(MAGIC) + 1]
                continue
            if len(b) < HEADER.size:
                return
            _, epoch, i, n, flags, score = HEADER.unpack_from(b)
            marker = flags in (END, GAP)
            if (
                flags > 255
                or not math.isfinite(score)
                or n > HOP
                or ((n == 0) != marker)
                or (not marker and flags & (END | GAP))
            ):
                self.reject()
                del b[0]
                continue
            size = HEADER.size + n * 2 + 4
            if len(b) < size:
                return
            if zlib.crc32(b[: size - 4]) != struct.unpack_from("<I", b, size - 4)[0]:
                self.reject()
                del b[0]
                continue
            payload = bytes(b[HEADER.size : size - 4])
            del b[:size]
            if flags == GAP:
                self.stop("gap")
                continue
            if flags & START:
                if self.waiting is not None:
                    self.reject()
                self.sink.start(epoch, i)
                self.waiting = (epoch, i)
            if self.waiting != (epoch, i) or (self.partial and flags != END):
                self.reject()
                continue
            if flags == END:
                self.stop("complete")
                continue
            self.sink.block(i, flags, score, payload)
            self.partial = n < HOP
            self.waiting = (epoch, i + 1)

    def finish(self):
        if self.buf:
            self.errors += 1
        self.stop("truncated")


class Files:
    """Write incrementally. A partial stream is never advertised as a good WAV."""

    def __init__(self, out):
        self.out = Path(out)
        self.out.mkdir(parents=True, exist_ok=False)
        self.count = 0
        self.total = 0

    def start(self, epoch, i):
        self.count += 1
        self.prefix = f"clip-{self.count:05d}"
        self.tmp = self.out / (self.prefix + ".partial.wav")
        self.wav = wave.open(str(self.tmp), "wb")
        self.wav.setparams((1, 2, RATE, 0, "NONE", ""))
        self.log = (self.out / (self.prefix + ".csv")).open("x", newline="")
        self.csv = csv.writer(self.log)
        self.csv.writerow(
            ("start_s", "end_s", "score", "candidate", "present", "confirmed", "notify")
        )
        self.meta = dict(epoch=epoch, start_s=i * 0.5, first_confirmation_s=None)
        self.samples = 0

    def block(self, i, flags, score, pcm):
        self.wav.writeframesraw(pcm)
        self.samples += len(pcm) // 2
        if flags & CONFIRMED and self.meta["first_confirmation_s"] is None:
            self.meta["first_confirmation_s"] = (i + 1) / 2
        self.csv.writerow(
            [
                i * 0.5,
                i * 0.5 + len(pcm) / (2 * RATE),
                score if flags & SCORED else "",
                *[
                    int(bool(flags & bit))
                    for bit in (CANDIDATE, PRESENT, CONFIRMED, NOTIFY)
                ],
            ]
        )

    def end(self, reason):
        self.wav.close()
        self.log.close()
        path = self.tmp
        if reason == "complete":
            path = self.out / (self.prefix + ".wav")
            self.tmp.rename(path)
            self.total += 1
        self.meta.update(
            file=path.name,
            end_s=self.meta["start_s"] + self.samples / RATE,
            status=reason,
        )
        with (self.out / "clips.jsonl").open("a") as f:
            print(json.dumps(self.meta), file=f)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path, help="New directory, must not exist")
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--port", help="Serial RX connected to GPIO17. Requires pyserial."
    )
    mode.add_argument("--wire", type=Path, help="Previously captured binary stream")
    a = p.parse_args()
    if a.port:
        import serial

        src = serial.Serial(a.port, 921600, timeout=0.1)
    else:
        src = a.wire.open("rb")
    with src:
        files = Files(a.output)
        decoder = Receiver(files)
        try:
            while True:
                piece = src.read(4096)
                if not piece and a.wire:
                    break
                decoder.feed(piece)
        except KeyboardInterrupt:
            pass
        finally:
            decoder.finish()
        print(
            f"{files.total} complete, {files.count - files.total} incomplete, {decoder.errors} stream errors"
        )
        if decoder.errors or files.count != files.total:
            sys.exit(2)


if __name__ == "__main__":
    main()
