"""Tests for the durable Ogg disk inbox (ogg.open_inbox)."""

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
from ogg import BOS, CONTINUED, EOS, OggError, Packet, open_inbox, packets
from sample import page

MiB = 1 << 20
PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))

WORKER_SRC = r'''
import os, sys
sys.path.insert(0, os.environ["OGG_PROJECT_DIR"])
import ogg

directory, mode, index_text, page_hex = sys.argv[1:5]
index = int(index_text)
raw_page = bytes.fromhex(page_hex)
box = ogg.open_inbox(directory)
try:
    box.append(index, raw_page)
except ogg.OggError as exc:
    print("OGGERR:" + str(exc), file=sys.stderr)
    sys.exit(2)
else:
    print("APPEND_OK", flush=True)
    if mode == "append_exit":
        # The recorder process is gone before its caller receives a reply.
        os._exit(0)
finally:
    box.close()
'''


def run_worker(directory, mode, index, raw_page, timeout=120):
    env = dict(os.environ, OGG_PROJECT_DIR=PROJECT_DIR)
    return subprocess.run(
        [sys.executable, '-B', '-c', WORKER_SRC, directory, mode,
         str(index), raw_page.hex()],
        env=env, capture_output=True, text=True, timeout=timeout)


def lacing_segments(length):
    segments = []
    while length >= 255:
        segments.append(255)
        length -= 255
    segments.append(length)
    return segments


def render_packet_chain(serial, sequence, data, granule, *,
                        first_stream_page=False, last_stream_page=False):
    """Render one packet as a chain of valid Ogg pages; return (pages, next_seq)."""
    segments = lacing_segments(len(data))
    chunks = [segments[i:i + 255] for i in range(0, len(segments), 255)]
    pages = []
    offset = 0
    for chunk_index, chunk in enumerate(chunks):
        chunk_length = sum(chunk)
        payload = data[offset:offset + chunk_length]
        offset += chunk_length
        flags = 0
        if first_stream_page and chunk_index == 0:
            flags |= BOS
        if chunk_index > 0:
            flags |= CONTINUED
        if last_stream_page and chunk_index == len(chunks) - 1:
            flags |= EOS
        page_granule = granule if chunk_index == len(chunks) - 1 and granule is not None else -1
        pages.append(page(serial, sequence, flags, page_granule, chunk, payload))
        sequence = (sequence + 1) & 0xFFFFFFFF
    return pages, sequence


def directory_size(directory):
    total = 0
    for root, _dirs, files in os.walk(directory):
        for name in files:
            try:
                total += os.path.getsize(os.path.join(root, name))
            except OSError:
                pass
    return total


class InboxBasicTests(unittest.TestCase):
    def setUp(self):
        self.work = tempfile.mkdtemp(prefix='inbox-basic-')
        self.directory = os.path.join(self.work, 'box')
        os.mkdir(self.directory)

    def tearDown(self):
        shutil.rmtree(self.work, ignore_errors=True)

    def test_matches_sequential_packets_completion_order(self):
        from sample import sample
        a = page(7, 0, BOS, -1, [255], b'A' * 255)
        b = page(8, 0, BOS | EOS, 50, [3], b'aux')
        c = page(7, 1, CONTINUED | EOS, 100, [5, 0, 2], b'firstOK')
        box = open_inbox(self.directory)
        box.append(0, a)
        box.append(1, b)
        box.append(2, c)
        delivered = []
        while True:
            item = box.peek()
            if item is None:
                break
            delivery, packet = item
            delivered.append((delivery, packet))
            box.ack(delivery)
        expected = list(packets(BytesIO(sample())))
        self.assertEqual([packet for _d, packet in delivered], expected)
        self.assertEqual([delivery for delivery, _p in delivered], [0, 1, 2, 3])
        box.close()

    def test_empty_inbox_peek_and_ack_failures(self):
        box = open_inbox(self.directory)
        self.assertIsNone(box.peek())
        with self.assertRaises(OggError):
            box.ack(0)
        with self.assertRaises(OggError):
            box.ack(-1)
        with self.assertRaises(OggError):
            box.append('0', b'x')
        with self.assertRaises(OggError):
            box.append(0, b'')
        box.close()
        with self.assertRaises(OggError):
            box.peek()
        with self.assertRaises(OggError):
            box.append(0, page(1, 0, BOS, -1, [0], b''))
        box.close()  # idempotent

    def test_append_ordering_and_last_page_retry(self):
        box = open_inbox(self.directory)
        first = page(1, 0, BOS, -1, [1], b'a')
        second = page(1, 1, 0, 7, [1], b'b')
        box.append(0, first)
        # Exact retry of the most recent successful submission is idempotent.
        self.assertIsNone(box.append(0, first))
        self.assertEqual(box.peek(), (0, Packet(1, 0, b'a', None)))
        box.ack(0)
        self.assertIsNone(box.peek())
        # A gap is rejected.
        with self.assertRaises(OggError):
            box.append(5, second)
        # The last index (0) with different bytes is rejected, but the exact
        # original retry keeps succeeding and never redelivers the acked packet.
        mutated = page(1, 0, BOS, -1, [1], b'X')
        with self.assertRaises(OggError):
            box.append(0, mutated)
        self.assertIsNone(box.append(0, first))
        self.assertIsNone(box.peek())
        # The next contiguous index is accepted.
        box.append(1, second)
        self.assertEqual(box.peek(), (1, Packet(1, 1, b'b', 7)))
        box.close()

    def test_failed_append_does_not_consume_index_or_state(self):
        box = open_inbox(self.directory)
        good0 = page(1, 0, BOS, -1, [1], b'a')
        box.append(0, good0)
        box.ack(0)
        bad_crc = bytearray(page(1, 1, 0, -1, [1], b'b'))
        bad_crc[22:26] = b'\0\0\0\0'  # destroy the stored CRC
        with self.assertRaises(OggError):
            box.append(1, bytes(bad_crc))
        # Index 1 is still the next index; a correct page is accepted.
        good1 = page(1, 1, 0, 9, [1], b'b')
        box.append(1, good1)
        self.assertEqual(box.peek(), (1, Packet(1, 1, b'b', 9)))
        # A per-stream sequence gap is rejected and the cursor is unchanged.
        with self.assertRaises(OggError):
            box.append(2, page(1, 5, 0, -1, [1], b'c'))
        box.append(2, page(1, 2, 0, -1, [1], b'c'))
        self.assertEqual(box.peek(), (1, Packet(1, 1, b'b', 9)))
        box.ack(1)
        self.assertEqual(box.peek(), (2, Packet(1, 2, b'c', None)))
        box.close()

    def test_invalid_pages_rejected(self):
        box = open_inbox(self.directory)
        valid = page(1, 0, BOS, -1, [1], b'a')
        box.append(0, valid)
        cases = {
            'truncated header': valid[:10],
            'trailing bytes': valid + b'x',
            'bad magic': b'XXXX' + valid[4:],
            'bad version': valid[:4] + b'\x01' + valid[5:],
            'bad flags': valid[:5] + b'\xff' + valid[6:],
            'bad granule': valid[:6] + struct.pack('<q', -2) + valid[14:],
            'payload flip': valid[:-1] + bytes([valid[-1] ^ 0xFF]),
            'garbage': b'not an ogg page at all' * 4,
        }
        for label, raw in cases.items():
            with self.subTest(label=label):
                with self.assertRaises(OggError):
                    box.append(1, raw)
        # Nothing was committed at index 1.
        box.append(1, page(1, 1, 0, -1, [1], b'b'))
        self.assertEqual(box.peek(), (0, Packet(1, 0, b'a', None)))
        box.close()

    def test_packet_size_cap_and_continuation_rules(self):
        old_limit = ogg.PACKET_LIMIT
        ogg.PACKET_LIMIT = 16
        try:
            box = open_inbox(self.directory)
            huge_start = page(1, 0, BOS, -1, [255], b'X' * 255)
            with self.assertRaises(OggError):
                box.append(0, huge_start)
            # A legal small page still works after the rejection.
            box.append(0, page(1, 0, BOS, -1, [3], b'abc'))
            self.assertEqual(box.peek()[1].data, b'abc')
            box.close()
        finally:
            ogg.PACKET_LIMIT = old_limit

    def test_stream_and_page_limits(self):
        old_streams = ogg.INBOX_STREAM_LIMIT
        old_pages = ogg.INBOX_PAGE_LIMIT
        ogg.INBOX_STREAM_LIMIT = 2
        ogg.INBOX_PAGE_LIMIT = 6
        try:
            box = open_inbox(self.directory)
            box.append(0, page(1, 0, BOS, -1, [0], b''))
            box.append(1, page(2, 0, BOS, -1, [0], b''))
            with self.assertRaises(OggError):
                box.append(2, page(3, 0, BOS, -1, [0], b''))
            # The two streams continue their own sequence numbers interleaved.
            box.append(2, page(1, 1, 0, -1, [0], b''))
            box.append(3, page(2, 1, 0, -1, [0], b''))
            box.append(4, page(1, 2, 0, -1, [0], b''))
            box.append(5, page(2, 2, 0, -1, [0], b''))
            with self.assertRaises(OggError):
                box.append(6, page(1, 3, 0, -1, [0], b''))
            box.close()
        finally:
            ogg.INBOX_STREAM_LIMIT = old_streams
            ogg.INBOX_PAGE_LIMIT = old_pages

    def test_reopen_preserves_cursors_delivery_ids_and_retry_state(self):
        box = open_inbox(self.directory)
        first = page(7, 0, BOS, 42, [2], b'hi')  # stream 7 stays open (no EOS)
        box.append(0, first)
        self.assertEqual(box.peek(), (0, Packet(7, 0, b'hi', 42)))
        box.ack(0)
        box.close()

        # Lost ack result retried on a reopened instance.
        box = open_inbox(self.directory)
        self.assertIsNone(box.peek())
        self.assertIsNone(box.ack(0))
        # The recorder restarts and retries the last page with original bytes.
        self.assertIsNone(box.append(0, first))
        # A changed same-index page is rejected after reopen.
        with self.assertRaises(OggError):
            box.append(0, page(7, 0, BOS, 42, [2], b'ho'))
        # New work continues at global index 1 and delivery id 1.
        second = page(8, 0, BOS, 7, [1], b'!')
        box.append(1, second)
        self.assertEqual(box.peek(), (1, Packet(8, 0, b'!', 7)))
        box.ack(1)
        box.close()

        # Third reopen: reuse stream 8's sequence and monotonic delivery ids.
        box = open_inbox(self.directory)
        third = page(8, 1, 0, -1, [1], b'z')
        box.append(2, third)
        self.assertEqual(box.peek(), (2, Packet(8, 1, b'z', None)))
        box.close()

    def test_out_of_order_ack_rejected_and_retry_window(self):
        box = open_inbox(self.directory)
        box.append(0, page(1, 0, BOS, 1, [1], b'a'))
        box.append(1, page(1, 1, 0, 2, [1], b'b'))
        # Only the earliest unacked delivery (0) may be confirmed.
        with self.assertRaises(OggError):
            box.ack(1)
        self.assertEqual(box.peek()[0], 0)
        box.ack(0)
        # Delivery 0 is now the last successful ack and stays retryable.
        self.assertIsNone(box.ack(0))
        # But delivery 1 is the current earliest and is acked normally.
        self.assertEqual(box.peek(), (1, Packet(1, 1, b'b', 2)))
        box.ack(1)
        self.assertIsNone(box.peek())
        # Once 1 is the last ack, retrying 0 is no longer the latest success.
        with self.assertRaises(OggError):
            box.ack(0)
        self.assertIsNone(box.ack(1))
        box.close()

    def test_pathlib_directory_and_cross_process_ack_retry(self):
        import pathlib
        path = pathlib.Path(self.directory) / 'via-path'
        path.mkdir()
        box = open_inbox(path)
        box.append(0, page(1, 0, BOS, -1, [1], b'p'))
        self.assertEqual(box.peek()[1].data, b'p')
        box.ack(0)
        box.close()
        # A brand-new process reopening the box can retry the last ack by number.
        worker = (
            'import os,sys; sys.path.insert(0,%r); import ogg;'
            'b=ogg.open_inbox(%r); b.ack(0); print("ACK_OK"); b.close()'
            % (PROJECT_DIR, str(path)))
        result = subprocess.run([sys.executable, '-B', '-c', worker],
                               capture_output=True, text=True, timeout=60)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('ACK_OK', result.stdout)
        box = open_inbox(path)
        self.assertIsNone(box.peek())
        box.close()

    def test_two_instances_share_state_and_recovery_removes_orphans(self):
        recorder = open_inbox(self.directory)
        transcriber = open_inbox(self.directory)
        recorder.append(0, page(1, 0, BOS, 3, [2], b'ab'))
        self.assertEqual(transcriber.peek(), (0, Packet(1, 0, b'ab', 3)))
        transcriber.ack(0)
        # Simulate leftovers from a crashed mid-commit writer.
        packets_dir = os.path.join(self.directory, 'packets')
        with open(os.path.join(packets_dir, 'd-999.pkt'), 'wb') as handle:
            handle.write(b'orphan')
        with open(os.path.join(self.directory, '.state.bin.abc.tmp'), 'wb') as handle:
            handle.write(b'temp')
        reopened = open_inbox(self.directory)  # open runs recovery
        self.assertFalse(os.path.exists(os.path.join(packets_dir, 'd-999.pkt')))
        self.assertFalse(os.path.exists(os.path.join(self.directory, '.state.bin.abc.tmp')))
        self.assertIsNone(reopened.peek())
        recorder.close()
        transcriber.close()
        reopened.close()


class InboxAcceptanceTests(unittest.TestCase):
    """Mirror the end-to-end acceptance scenario from the task statement."""

    def setUp(self):
        self.work = tempfile.mkdtemp(prefix='inbox-accept-')
        self.directory = os.path.join(self.work, 'box')
        os.mkdir(self.directory)  # the caller builds the dedicated directory
        self.transcriber = open_inbox(self.directory)
        self.recorder = open_inbox(self.directory)
        self.sampler_max = 0
        self._stop = threading.Event()
        self._sampler = threading.Thread(target=self._sample_loop, daemon=True)
        self._sampler.start()

    def tearDown(self):
        self._stop.set()
        self._sampler.join(timeout=5)
        self.transcriber.close()
        self.recorder.close()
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
        self.assertLessEqual(size, 12 * MiB, f'{label}: directory is {size} bytes')
        return size

    def test_full_acceptance_scenario(self):
        serial_a = 0x0A0A
        serial_b = 0xBEEF
        short = b'A-SHORT-PKT'
        short_granule = 1000
        long_length = 100_000
        long_data = bytes((i * 7 + 3) & 0xFF for i in range(long_length))
        a_prefix_segments = 254  # short terminator + 254 full segments = 255 lacing entries
        a_prefix_len = a_prefix_segments * 255
        a_first_payload = short + long_data[:a_prefix_len]
        a_first = page(serial_a, 0, BOS, short_granule,
                       [len(short)] + [255] * a_prefix_segments, a_first_payload)

        # 1) Stream A's first page completes the short packet and starts the long one.
        self.recorder.append(0, a_first)
        self._assert_budget('after A first page')
        delivery, packet = self.transcriber.peek()
        self.assertEqual((delivery, packet),
                         (0, Packet(serial_a, 0, short, short_granule)))
        self.transcriber.ack(0)
        self._assert_budget('after A short ack')
        self.assertIsNone(self.transcriber.peek())

        # 2) Plan stream B: 64 packets of 200 KiB = 12.8 MiB, each a page chain.
        b_packet_length = 200_000
        b_count = 64
        b_data = [bytes((i * 13 + j * 5 + i) & 0xFF for j in range(b_packet_length))
                  for i in range(b_count)]
        b_granules = [5000 + i * 1000 for i in range(b_count)]

        plan = []  # (global_index, raw_page, packet_index, chain_last, delivery_id)
        global_index = 1
        b_sequence = 0
        for i in range(b_count):
            chain, b_sequence = render_packet_chain(
                serial_b, b_sequence, b_data[i], b_granules[i],
                first_stream_page=(i == 0), last_stream_page=(i == b_count - 1))
            for page_index, raw in enumerate(chain):
                chain_last = page_index == len(chain) - 1
                plan.append((global_index, raw, i, chain_last, 1 + i))
                global_index += 1

        crash_entry = plan[-1]
        crash_index, crash_page, crash_packet_index, _last, crash_delivery = crash_entry
        self.assertEqual(crash_packet_index, b_count - 1)
        crash_seq = ogg.HEADER.unpack(crash_page[:ogg.HEADER.size])[5]
        self.assertEqual(crash_seq, 255)  # 63 packets * 4 pages + 3 earlier pages
        self.assertEqual(crash_delivery, b_count)

        # 3) Commit all B pages except the final one; ack each packet one by one.
        for index, raw, packet_index, chain_last, delivery_id in plan[:-1]:
            self.recorder.append(index, raw)
            self._assert_budget(f'after B packet {packet_index} page')
            if chain_last:
                observed = self.transcriber.peek()
                self.assertIsNotNone(observed)
                delivery, packet = observed
                self.assertEqual(delivery, delivery_id)
                self.assertEqual(packet,
                                 Packet(serial_b,
                                        ogg.HEADER.unpack(raw[:ogg.HEADER.size])[5],
                                        b_data[packet_index], b_granules[packet_index]))
                self.transcriber.ack(delivery)
                self._assert_budget(f'after ack B packet {packet_index}')
                self.assertIsNone(self.transcriber.peek())

        self.assertGreater(sum(len(data) for data in b_data), 12 * MiB)

        # 4) The recorder process commits B's last page and exits before replying.
        result = run_worker(self.directory, 'append_exit', crash_index, crash_page)
        self.assertEqual(result.returncode, 0, result.stderr + result.stdout)
        self.assertIn('APPEND_OK', result.stdout)
        self._assert_budget('after crash-process B last commit')

        # 5) The original long-lived transcriber instance reads that packet.
        observed = self.transcriber.peek()
        self.assertIsNotNone(observed)
        delivery, packet = observed
        self.assertEqual(delivery, crash_delivery)
        self.assertEqual(packet, Packet(serial_b, crash_seq,
                                        b_data[b_count - 1], b_granules[b_count - 1]))

        # 6) Resending the original page is idempotent: no second delivery.
        result = run_worker(self.directory, 'append', crash_index, crash_page)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('APPEND_OK', result.stdout)
        self.assertEqual(self.transcriber.peek(), (delivery, packet))

        # 7) A CRC-valid, content-different page with the same index is rejected.
        mutated = page(serial_b, crash_seq, CONTINUED | EOS,
                        b_granules[b_count - 1], [255] * 19 + [80],
                        bytes((j + 1) & 0xFF for j in range(4925)))
        self.assertNotEqual(mutated, crash_page)
        result = run_worker(self.directory, 'append', crash_index, mutated)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('OGGERR', result.stderr)
        self.assertEqual(self.transcriber.peek(), (delivery, packet))

        # 8) Confirm all of B; acknowledged 12+ MiB history must not stay on disk.
        self.transcriber.ack(delivery)
        self._assert_budget('after ack B last')
        self.assertIsNone(self.transcriber.peek())
        self.assertLess(directory_size(self.directory), MiB)

        # 9) A NEW recorder process submits A's end page with the end timestamp.
        a_end_granule = 999_999
        a_remainder = long_data[a_prefix_len:]
        a_end = page(serial_a, 1, CONTINUED | EOS, a_end_granule,
                      lacing_segments(len(a_remainder)), a_remainder)
        a_end_index = crash_index + 1
        result = run_worker(self.directory, 'append', a_end_index, a_end)
        self.assertEqual(result.returncode, 0, result.stderr + result.stdout)

        observed = self.transcriber.peek()
        self.assertIsNotNone(observed)
        delivery_a, packet_a = observed
        self.assertEqual(delivery_a, 1 + b_count)  # A-short + 64 B packets
        self.assertEqual(packet_a, Packet(serial_a, 1, long_data, a_end_granule))
        self.transcriber.ack(delivery_a)
        self._assert_budget('after ack A long')
        self.assertIsNone(self.transcriber.peek())

        # Continuous sampling never crossed the 12 MiB line either.
        self.assertLessEqual(self.sampler_max, 12 * MiB,
                             f'sampler peak {self.sampler_max}')
        self.assertLess(directory_size(self.directory), MiB)


if __name__ == '__main__':
    unittest.main(verbosity=2)
