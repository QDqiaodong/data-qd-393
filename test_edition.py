"""Tests for the auditable Ogg edition archive (ogg.open_edition)."""

import os
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from io import BytesIO

import ogg
from ogg import BOS, CONTINUED, EOS, OggError, open_edition, packets
from sample import page

MiB = 1 << 20
KiB = 1 << 10
PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))


def lacing_segments(length):
    segments = []
    while length >= 255:
        segments.append(255)
        length -= 255
    segments.append(length)
    return segments


def directory_size(directory):
    """Sum the lengths of all regular files under the archive directory."""
    total = 0
    for root, _dirs, files in os.walk(directory):
        for name in files:
            try:
                total += os.path.getsize(os.path.join(root, name))
            except OSError:
                pass
    return total


def build_acceptance_volume(workdir):
    """Build the acceptance volume.

    Stream A (serial 0xA) holds one packet split over two editable pages
    ``a0`` and ``a1``.  Stream B (serial 0xB) is a second logical stream of
    more than 8 MiB interleaved between them, so replacing either A page
    alone breaks the continuation relationship while the paired replacement
    stays legal.
    """
    serial_a, serial_b = 0xA000, 0xB000

    # A0: BOS page completing one small packet and opening the split packet.
    short = b'A-SHORT'
    prefix_len = 254 * 255          # all full segments: the long packet stays open
    tail_len = 100
    a_long = bytes((i * 31 + 7) & 0xFF for i in range(prefix_len + tail_len))
    # 255 lacing entries: one terminator for the short packet plus 254 full
    # segments for the still-open long packet.
    a0_lacing = [len(short)] + [255] * 254
    assert len(a0_lacing) == 255
    a0_payload = short + a_long[:prefix_len]
    a0 = page(serial_a, 0, BOS, 100, a0_lacing, a0_payload)

    # Stream B: many one-packet pages, well over 8 MiB in aggregate.
    b_pages = []
    b_packet = b'B' * 30000
    b_count = 300
    for i in range(b_count):
        flags = BOS if i == 0 else 0
        if i == b_count - 1:
            flags |= EOS
        b_pages.append(page(serial_b, i, flags, 1000 + i,
                            lacing_segments(len(b_packet)), b_packet))

    # A1: continuation page finishing the split packet and ending stream A.
    a1 = page(serial_a, 1, CONTINUED | EOS, 900,
              [tail_len], a_long[prefix_len:])

    blob = bytes(a0 + b''.join(b_pages) + a1)
    path = os.path.join(workdir, 'source.ogg')
    with open(path, 'wb') as handle:
        handle.write(blob)
    # The source must be strictly readable through the public entry point.
    recovered = list(packets(BytesIO(blob)))
    assert recovered[0].data == short
    assert len(blob) > 8 * MiB
    return {
        'path': path, 'blob': blob,
        'a0': a0, 'a1': a1,
        'prefix_len': prefix_len, 'tail_len': tail_len,
        'short': short,
        'editable': {(serial_a, 0), (serial_a, 1)},
        'serial_a': serial_a,
    }


def recheck(page_bytes):
    """Recompute and store the Ogg CRC (the CRC field is zeroed while hashing)."""
    rebuilt = bytearray(page_bytes)
    crc = ogg.checksum(rebuilt[:22] + b'\0' * 4 + rebuilt[26:])
    struct.pack_into('<I', rebuilt, 22, crc)
    return bytes(rebuilt)


def replacement_pair(volume, variant):
    """Return (new_a0, new_a1): same identities/offsets/lengths, legal together."""
    a0 = volume['a0']
    a1 = volume['a1']
    prefix_len = volume['prefix_len']
    tail_len = volume['tail_len']
    short = volume['short']

    def replace_payload(original, payload):
        count = original[26]
        lacing = original[27:27 + count]
        assert sum(lacing) == len(payload)
        rebuilt = bytearray(original[:27 + count])
        rebuilt.extend(payload)
        assert len(rebuilt) == len(original)
        return recheck(rebuilt)

    a_long = bytes(((i * 31 + 7) ^ variant) & 0xFF
                   for i in range(prefix_len + tail_len))
    new_a0 = replace_payload(a0, short + a_long[:prefix_len])
    new_a1 = replace_payload(a1, a_long[prefix_len:])
    return new_a0, new_a1


def illegal_a0(original):
    """CRC-valid A0 page, same identity and length, that terminates its packets
    on this page, so the untouched CONTINUED A1 then fails continuation."""
    count = original[26]
    lacing = bytearray(original[27:27 + count])
    payload_length = sum(lacing)
    # Same entry count and same total payload length, but the final lacing
    # value is now a terminator: no packet stays open for A1 to continue.
    lacing[0] = lacing[0] + 1
    lacing[-1] = lacing[-1] - 1
    assert sum(lacing) == payload_length and lacing[-1] < 255
    rebuilt = bytearray(original[:27])
    rebuilt.extend(lacing)
    rebuilt.extend(original[27 + count:])
    assert len(rebuilt) == len(original)
    return recheck(rebuilt)


def illegal_a1(original):
    """CRC-valid A1 page, same identity and length, with CONTINUED cleared, so
    it cannot resume the packet the untouched A0 left open."""
    rebuilt = bytearray(original)
    rebuilt[5] = rebuilt[5] & ~CONTINUED
    return recheck(rebuilt)


# A worker that opens the archive as archivist, feeds pages one at a time and
# pauses after the first page until a control file appears, then either exits
# abruptly or finishes the grouped apply.
WORKER_SRC = r'''
import os, sys, time
sys.path.insert(0, os.environ["OGG_PROJECT_DIR"])
import ogg

directory, control, ready, mode, expected, page_files = sys.argv[1:7]
paths = page_files.split("|")
pages = [open(p, "rb").read() for p in paths]

def feed():
    for index, raw in enumerate(pages):
        if index == 1:
            with open(ready, "wb") as handle:
                handle.write(b"parked")
            for _ in range(600):
                if os.path.exists(control):
                    break
                time.sleep(0.05)
            if not os.path.exists(control):
                print("WAIT_TIMEOUT", flush=True)
                sys.exit(3)
        yield raw

edition = ogg.open_edition(directory)
try:
    gen = edition.apply(int(expected), feed())
    print("APPLY_RESULT=%d" % gen, flush=True)
    if mode == "exit_after_reply_lost":
        os._exit(0)
finally:
    edition.close()
'''


def run_worker(directory, control, ready, mode, expected, page_paths, timeout=120):
    env = dict(os.environ, OGG_PROJECT_DIR=PROJECT_DIR)
    return subprocess.run(
        [sys.executable, '-B', '-c', WORKER_SRC, directory, control, ready,
         mode, str(expected), '|'.join(page_paths)],
        env=env, capture_output=True, text=True, timeout=timeout)


def wait_for_file(path, timeout=30):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if os.path.exists(path):
            return
        time.sleep(0.02)
    raise AssertionError(f'timed out waiting for {path}')


class EditionBasicTests(unittest.TestCase):
    def setUp(self):
        self.work = tempfile.mkdtemp(prefix='edition-basic-')
        self.directory = os.path.join(self.work, 'archive')
        os.mkdir(self.directory)
        self.volume = build_acceptance_volume(self.work)

    def tearDown(self):
        shutil.rmtree(self.work, ignore_errors=True)

    def open_first(self):
        return open_edition(self.directory, source=self.volume['path'],
                            editable=self.volume['editable'])

    def test_first_open_and_reopen_without_source(self):
        edition = self.open_first()
        self.assertEqual(edition.generation(), 0)
        edition.close()
        reopened = open_edition(self.directory)
        self.assertEqual(reopened.generation(), 0)
        reopened.close()
        with self.assertRaises(OggError):
            open_edition(self.directory, source=self.volume['path'],
                         editable=self.volume['editable'])

    def test_reopen_after_source_deleted(self):
        edition = self.open_first()
        token_generation, token = edition.pin()
        edition.close()
        os.unlink(self.volume['path'])
        reopened = open_edition(self.directory)
        self.assertEqual(reopened.generation(), 0)
        self.assertEqual(reopened.read_at(token, 0, 100),
                         self.volume['blob'][:100])
        reopened.close()

    def test_invalid_first_open_arguments(self):
        with self.assertRaises(OggError):
            open_edition(self.directory)  # missing source/editable
        with self.assertRaises(OggError):
            open_edition(self.directory, source=self.volume['path'],
                         editable=set())
        with self.assertRaises(OggError):
            open_edition(self.directory, source=self.volume['path'],
                         editable={(1, 2)})  # identity not in volume
        with self.assertRaises(OggError):
            open_edition(self.directory, source=self.volume['path'],
                         editable=[(self.volume['serial_a'], 0),
                                   (self.volume['serial_a'], 0)])
        # Non-empty dedicated directory is rejected.
        with open(os.path.join(self.directory, 'stray'), 'wb') as handle:
            handle.write(b'x')
        with self.assertRaises(OggError):
            open_edition(self.directory, source=self.volume['path'],
                         editable=self.volume['editable'])

    def test_pin_limit_release_and_invalid_credentials(self):
        edition = self.open_first()
        g0, t0 = edition.pin()
        self.assertEqual(g0, 0)
        g1, t1 = edition.pin()
        self.assertEqual(g1, 0)
        with self.assertRaises(OggError):
            edition.pin()
        self.assertIsNone(edition.release(t0))
        with self.assertRaises(OggError):
            edition.read_at(t0, 0, 10)
        with self.assertRaises(OggError):
            edition.release(t0)
        # A released slot frees room for a new credential.
        g2, t2 = edition.pin()
        self.assertEqual(g2, 0)
        with self.assertRaises(OggError):
            edition.read_at('not-a-token', 0, 10)
        with self.assertRaises(OggError):
            edition.read_at(base64_garbage(), 0, 10)
        self.assertIsNone(edition.release(t1))
        self.assertIsNone(edition.release(t2))
        edition.close()

    def test_read_at_bounds_and_cross_page_accuracy(self):
        edition = self.open_first()
        _g, token = edition.pin()
        blob = self.volume['blob']
        # Cross-page reads at several boundaries.
        for offset in (0, len(self.volume['a0']) - 3, len(self.volume['a0']),
                       len(blob) - 7):
            size = min(4096, len(blob) - offset)
            self.assertEqual(edition.read_at(token, offset, size),
                             blob[offset:offset + size])
        with self.assertRaises(OggError):
            edition.read_at(token, 0, 64 * KiB + 1)
        with self.assertRaises(OggError):
            edition.read_at(token, len(blob) - 1, 2)
        with self.assertRaises(OggError):
            edition.read_at(token, len(blob), 1)
        self.assertEqual(edition.read_at(token, 50, 0), b'')
        edition.close()

    def test_apply_validation_and_generation_conflict(self):
        edition = self.open_first()
        new_a0, new_a1 = replacement_pair(self.volume, 1)
        # Wrong group sizes.
        with self.assertRaises(OggError):
            edition.apply(0, iter([]))
        with self.assertRaises(OggError):
            edition.apply(0, iter([new_a0] * 17))
        # A non-editable page identity is rejected.
        foreign = page(0xCCCC, 0, BOS | EOS, 1, [1], b'x')
        with self.assertRaises(OggError):
            edition.apply(0, iter([foreign]))
        # Version conflict.
        with self.assertRaises(OggError):
            edition.apply(9, iter([new_a0, new_a1]))
        self.assertEqual(edition.generation(), 0)
        # Length-changing replacement rejected.
        bad = new_a0 + b'x'
        with self.assertRaises(OggError):
            edition.apply(0, iter([bad]))
        # Duplicate target identity.
        with self.assertRaises(OggError):
            edition.apply(0, iter([new_a0, new_a0]))
        # A non-iterable input is an OggError, not a TypeError.
        with self.assertRaises(OggError):
            edition.apply(0, 12345)
        edition.close()

    def test_apply_accepts_async_iterable_and_rejects_its_bad_pages(self):
        import asyncio

        class AsyncPages:
            def __init__(self, items):
                self._items = list(items)

            def __aiter__(self):
                return self

            async def __anext__(self):
                if not self._items:
                    raise StopAsyncIteration
                await asyncio.sleep(0)
                return self._items.pop(0)

        edition = self.open_first()
        new_a0, new_a1 = replacement_pair(self.volume, 1)
        # A legal grouped correction delivered through awaited items.
        generation = edition.apply(0, AsyncPages([new_a0, new_a1]))
        self.assertEqual(generation, 1)
        self.assertEqual(edition.generation(), 1)
        # A bad page arriving through the async path is still an OggError and
        # leaves the published generation untouched.
        bad = illegal_a0(self.volume['a0'])
        with self.assertRaises(OggError):
            edition.apply(1, AsyncPages([bad]))
        self.assertEqual(edition.generation(), 1)
        edition.close()

    def test_close_does_not_invalidate_credentials(self):
        edition = self.open_first()
        _g, token = edition.pin()
        edition.close()
        reopened = open_edition(self.directory)
        self.assertEqual(reopened.read_at(token, 123, 256),
                         self.volume['blob'][123:379])
        reopened.close()
        with self.assertRaises(OggError):
            edition.read_at(token, 0, 1)

    def test_token_crosses_process_boundary_and_survives_editions(self):
        edition = self.open_first()
        _g, token = edition.pin()
        new_a0, new_a1 = replacement_pair(self.volume, 1)
        self.assertEqual(edition.apply(0, iter([new_a0, new_a1])), 1)
        edition.close()
        # A separate process resolves the same opaque token to the pinned
        # generation's exact bytes even though the archive moved to gen 1.
        worker = (
            'import os,sys; sys.path.insert(0,%r); import ogg;'
            'e=ogg.open_edition(%r);'
            'sys.stdout.write(e.read_at(%r, 0, 16).hex());'
            'e.close()'
            % (PROJECT_DIR, self.directory, token))
        result = subprocess.run([sys.executable, '-B', '-c', worker],
                                capture_output=True, text=True, timeout=60)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout, self.volume['blob'][:16].hex())
        self.assertIsInstance(token, str) and token.isascii()


def base64_garbage():
    import base64
    return base64.urlsafe_b64encode(b'x' * 40).decode('ascii')


class EditionAcceptanceTests(unittest.TestCase):
    """Mirror the end-to-end acceptance scenario from the task statement."""

    def setUp(self):
        self.work = tempfile.mkdtemp(prefix='edition-accept-')
        self.directory = os.path.join(self.work, 'archive')
        os.mkdir(self.directory)
        self.volume = build_acceptance_volume(self.work)
        self.archivist = open_edition(
            self.directory, source=self.volume['path'],
            editable=self.volume['editable'])
        self.auditor = open_edition(self.directory)
        self.sampler_max = 0
        self._stop = threading.Event()
        self._sampler = threading.Thread(target=self._sample_loop, daemon=True)
        self._sampler.start()

    def tearDown(self):
        self._stop.set()
        self._sampler.join(timeout=5)
        self.auditor.close()
        self.archivist.close()
        shutil.rmtree(self.work, ignore_errors=True)

    def _sample_loop(self):
        while not self._stop.is_set():
            try:
                size = directory_size(self.directory)
                if size > self.sampler_max:
                    self.sampler_max = size
            except OSError:
                pass
            time.sleep(0.002)

    def _assert_budget(self, label):
        size = directory_size(self.directory)
        limit = len(self.volume['blob']) + 4 * MiB
        self.assertLessEqual(size, limit,
                             f'{label}: directory is {size} bytes, limit {limit}')
        return size

    def _write_worker_pages(self, pages):
        paths = []
        for index, raw in enumerate(pages):
            path = os.path.join(self.work, f'worker-page-{id(pages)}-{index}.bin')
            with open(path, 'wb') as handle:
                handle.write(raw)
            paths.append(path)
        return paths

    def read_whole(self, edition, token):
        """Reassemble a pinned volume in 64 KiB-bounded read_at calls."""
        length = len(self.volume['blob'])
        parts = []
        offset = 0
        while offset < length:
            take = min(64 * KiB, length - offset)
            parts.append(edition.read_at(token, offset, take))
            offset += take
        return b''.join(parts)

    def test_full_acceptance_scenario(self):
        blob = self.volume['blob']
        origin_len = len(blob)

        # 1) The auditor pins the original generation and can re-read it.
        g0, old_token = self.auditor.pin()
        self.assertEqual(g0, 0)
        self.assertEqual(self.read_whole(self.auditor, old_token), blob)

        # 2) Replacing either editable page alone breaks continuation: reject.
        bad_a0 = illegal_a0(self.volume['a0'])
        bad_a1 = illegal_a1(self.volume['a1'])
        for bad in (bad_a0, bad_a1):
            with self.assertRaises(OggError):
                self.archivist.apply(0, iter([bad]))
            self.assertEqual(self.archivist.generation(), 0)
            self._assert_budget('after rejected single-page apply')
        # A rejected correction changes no forensically available bytes.
        self.assertEqual(self.read_whole(self.auditor, old_token), blob)

        # 3) The paired replacement is legal.
        new_a0, new_a1 = replacement_pair(self.volume, 1)
        new_generation = self.archivist.apply(0, iter([new_a0, new_a1]))
        self.assertEqual(new_generation, 1)
        self._assert_budget('after successful paired apply')

        # The new whole volume still reads strictly via ogg.packets.
        expected_new = bytearray(blob)
        a0_off = 0
        a0_len = len(self.volume['a0'])
        a1_off = origin_len - len(self.volume['a1'])
        a1_len = len(self.volume['a1'])
        expected_new[a0_off:a0_off + a0_len] = new_a0
        expected_new[a1_off:a1_off + a1_len] = new_a1
        list(packets(BytesIO(bytes(expected_new))))  # must not raise

        # 4) The old credential still resolves byte-for-byte to the origin.
        self.assertEqual(self.read_whole(self.auditor, old_token), blob)

        # Cross-process pause: the archivist worker feeds page one and blocks.
        new_a0_v2, new_a1_v2 = replacement_pair(self.volume, 2)
        page_paths = self._write_worker_pages([new_a0_v2, new_a1_v2])
        control = os.path.join(self.work, 'proceed')
        ready = os.path.join(self.work, 'ready')
        worker = subprocess.Popen(
            [sys.executable, '-B', '-c', WORKER_SRC, self.directory, control,
             ready, 'exit_paused', '1', '|'.join(page_paths)],
            env=dict(os.environ, OGG_PROJECT_DIR=PROJECT_DIR),
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        # Wait until the worker has consumed the first page and is parked.
        wait_for_file(ready)
        self.assertIsNone(worker.poll(), worker.stderr.read())
        # While the correction is still awaiting its next page, the auditor
        # can query, pin and read the already published generation.
        self.assertEqual(self.auditor.generation(), 1)
        self.assertEqual(self.auditor.read_at(old_token, 0, 64), blob[:64])
        g1, gen1_token = self.auditor.pin()
        self.assertEqual(g1, 1)
        self.assertEqual(self.auditor.read_at(gen1_token, a0_off, a0_len),
                         new_a0)

        # 5) Let the worker be killed (simulated abrupt exit) while parked.
        worker.kill()
        worker.wait(timeout=30)
        worker.stdout.close()
        worker.stderr.close()
        reopened = open_edition(self.directory)
        self.assertEqual(reopened.generation(), 1)
        # Only the complete old version (generation 1) is visible.
        self.assertEqual(self.read_whole(reopened, gen1_token),
                         bytes(expected_new))
        reopened.close()
        # The generation-1 credential has served its forensic purpose.
        self.assertIsNone(self.auditor.release(gen1_token))

        # 6) Retry the whole group in a new process; now it commits.
        control2 = os.path.join(self.work, 'proceed2')
        ready2 = os.path.join(self.work, 'ready2')
        open(control2, 'wb').close()
        result = run_worker(self.directory, control2, ready2, 'finish', 1,
                            page_paths)
        self.assertEqual(result.returncode, 0, result.stderr + result.stdout)
        self.assertIn('APPLY_RESULT=2', result.stdout)
        reopened = open_edition(self.directory)
        self.assertEqual(reopened.generation(), 2)
        gen2_blob = bytearray(blob)
        gen2_blob[a0_off:a0_off + a0_len] = new_a0_v2
        gen2_blob[a1_off:a1_off + a1_len] = new_a1_v2
        list(packets(BytesIO(bytes(gen2_blob))))
        reopened.close()

        # 7) Successful apply whose external reply is lost: reopen sees the
        # complete new generation; the origin credential is still byte-exact.
        new_a0_v3, new_a1_v3 = replacement_pair(self.volume, 3)
        paths3 = self._write_worker_pages([new_a0_v3, new_a1_v3])
        control3 = os.path.join(self.work, 'proceed3')
        ready3 = os.path.join(self.work, 'ready3')
        open(control3, 'wb').close()
        result = run_worker(self.directory, control3, ready3,
                            'exit_after_reply_lost', 2, paths3)
        self.assertEqual(result.returncode, 0, result.stderr + result.stdout)
        self.assertIn('APPLY_RESULT=3', result.stdout)
        reopened = open_edition(self.directory)
        self.assertEqual(reopened.generation(), 3)
        # Old origin credential: still the exact original bytes.
        self.assertEqual(self.read_whole(self.auditor, old_token), blob)
        # Distant pages compared across generations.
        self.assertEqual(reopened.read_at(old_token, a0_off, a0_len),
                         self.volume['a0'])
        g3_token_generation, g3_token = reopened.pin()
        self.assertEqual(g3_token_generation, 3)
        self.assertEqual(reopened.read_at(g3_token, a1_off, a1_len), new_a1_v3)
        self.assertIsNone(reopened.release(g3_token))
        reopened.close()

        # 8) Sustained corrections totalling more than 4 MiB of replacement
        # content on the same page pair; measure the retained footprint.
        cumulative = 0
        variant = 10
        while cumulative <= 4 * MiB + 200 * KiB:
            p0, p1 = replacement_pair(self.volume, variant)
            current = self.archivist.generation()
            new_g = self.archivist.apply(current, iter([p0, p1]))
            self.assertEqual(new_g, current + 1)
            cumulative += len(p0) + len(p1)
            variant += 1
            self._assert_budget(f'after sustained apply variant {variant}')
        self.assertGreater(cumulative, 4 * MiB)
        footprint = self._assert_budget('after sustained corrections')
        # Unreferenced old replacement objects must not exhaust the headroom:
        # retained bytes stay close to one origin plus live editable objects.
        self.assertLess(footprint, origin_len + 4 * MiB)
        self.assertLess(footprint - origin_len, 4 * MiB)

        # Distant pages still match the latest generation and the origin pin.
        latest = open_edition(self.directory)
        latest_g = latest.generation()
        self.assertGreater(latest_g, 3)
        _lg, latest_token = latest.pin()
        p0_final, p1_final = replacement_pair(self.volume, variant - 1)
        self.assertEqual(latest.read_at(latest_token, a0_off, a0_len), p0_final)
        self.assertEqual(latest.read_at(latest_token, a1_off, a1_len), p1_final)
        self.assertEqual(latest.read_at(old_token, a0_off, a0_len),
                         self.volume['a0'])
        self.assertEqual(latest.read_at(old_token, a1_off, a1_len),
                         self.volume['a1'])
        self.assertIsNone(latest.release(latest_token))
        latest.close()

        # 9) Releasing the origin credential invalidates it permanently.
        self.assertIsNone(self.auditor.release(old_token))
        with self.assertRaises(OggError):
            self.auditor.read_at(old_token, 0, 10)
        with self.assertRaises(OggError):
            self.auditor.release(old_token)

        # 10) The original sequential entry point still reads both the origin
        # volume and the fully corrected current volume end to end.
        list(packets(BytesIO(blob)))
        current_blob = bytearray(blob)
        current_blob[a0_off:a0_off + a0_len] = p0_final
        current_blob[a1_off:a1_off + a1_len] = p1_final
        list(packets(BytesIO(bytes(current_blob))))

        # Continuous sampling never crossed the budget line.
        self.assertLessEqual(self.sampler_max, origin_len + 4 * MiB)


if __name__ == '__main__':
    unittest.main(verbosity=2)
