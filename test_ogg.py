from io import BytesIO
import unittest

from ogg import (BOS, EOS, CONTINUED, OggError, Packet, READ_BUDGET_MAX,
                 build_exchange, checksum, fetch_exchange, packets)
from ogg import _parse_catalog as parse_catalog
from sample import page, sample


class RangeReader:
    """Emulates the remote volume's bounded range read with optional short reads."""

    def __init__(self, blob, raise_error=False):
        self.blob = blob
        self.raise_error = raise_error
        self.calls = []

    def __call__(self, offset, size):
        self.calls.append((offset, size))
        if self.raise_error:
            raise OSError('volume offline')
        return self.blob[offset:offset + size]


class OggTests(unittest.TestCase):
    def test_known_crc_and_interleaved_packet_completion(self):
        self.assertEqual(checksum(b'123456789'), 0x89A1897F)
        result = list(packets(BytesIO(sample())))
        self.assertEqual(result, [Packet(8, 0, b'aux', 50), Packet(7, 1, b'A' * 255 + b'first', None),
                                  Packet(7, 1, b'', None), Packet(7, 1, b'OK', 100)])

    def test_truncation_and_crc_failure_keep_prior_complete_packet(self):
        for damaged in (sample()[:-1], sample()[:-1] + b'!'):
            stream = packets(BytesIO(damaged))
            self.assertEqual(next(stream).data, b'aux')
            with self.assertRaises(OggError):
                next(stream)

    def test_missing_continuation_sequence_rejected_even_with_valid_crc(self):
        first = page(1, 0, BOS, -1, [255], b'A' * 255)
        for flags, seq in ((EOS, 1), (EOS | CONTINUED, 2)):
            with self.subTest(flags=flags, seq=seq), self.assertRaisesRegex(OggError, 'continuation'):
                list(packets(BytesIO(first + page(1, seq, flags, 20, [0], b''))))

    def test_missing_end_and_incomplete_packet_at_end(self):
        with self.assertRaisesRegex(OggError, 'stream end'):
            list(packets(BytesIO(page(1, 0, BOS, 0, [1], b'x'))))
        with self.assertRaisesRegex(OggError, 'partial packet'):
            list(packets(BytesIO(page(1, 0, BOS | EOS, -1, [255], b'A' * 255))))


class ExchangeTests(unittest.TestCase):
    def acceptance_records(self, first_len=16, target_len=510, target_budget=568):
        # Interleaved completion order: serials 7 and 8, five packets. The short
        # stream-7 packet is sized so it can share its BOS page with the target's
        # first 255-byte segment inside a 300-byte page (27 header + 2 lacing +
        # 16 + 255 = 300), which is what makes the five-page volume possible while
        # every granule-bearing packet stays the last completion on its page.
        target = bytes((ord('T') + i) % 256 for i in range(target_len))
        return [
            (7, b's' * first_len, None, None),
            (8, b'', None, None),
            (8, b'x' * 300, 40, None),
            (7, target, 120, target_budget),
            (7, b'', 900, None),
        ], target

    def assert_sequential_roundtrip(self, blob, records):
        result = list(packets(BytesIO(blob)))
        self.assertEqual(len(result), len(records))
        for observed, (serial, data, granule, _budget) in zip(result, records):
            self.assertEqual(observed, Packet(serial, observed.page, data, granule))

    def test_acceptance_six_pages_then_five_pages_with_budget_520(self):
        for page_limit, budget in ((6, 568), (5, 520)):
            with self.subTest(page_limit=page_limit, budget=budget):
                records, target = self.acceptance_records(target_budget=budget)
                blob, catalog = build_exchange(records, page_bytes=300, page_limit=page_limit)
                self.assertLessEqual(len(catalog), 16 * 1024)
                self.assert_sequential_roundtrip(blob, records)
                # The volume never exceeds the page quota; the tight limit reaches five.
                self.assertLessEqual(blob.count(b'OggS'), page_limit)
                if page_limit == 5:
                    self.assertEqual(blob.count(b'OggS'), 5)
                reader = RangeReader(blob)
                fetched = fetch_exchange(catalog, reader, 7, 1)
                self.assertEqual(fetched, target)
                self.assertLessEqual(len(reader.calls), 2)
                self.assertLessEqual(sum(size for _offset, size in reader.calls), budget)

    def test_acceptance_large_target_exact_budget_two_ranges(self):
        records, target = self.acceptance_records(first_len=100, target_len=1020, target_budget=1020)
        blob, catalog = build_exchange(records, page_bytes=560, page_limit=5)
        self.assert_sequential_roundtrip(blob, records)
        self.assertLessEqual(blob.count(b'OggS'), 5)
        reader = RangeReader(blob)
        fetched = fetch_exchange(catalog, reader, 7, 1)
        self.assertEqual(fetched, target)
        self.assertLessEqual(len(reader.calls), 2)
        self.assertEqual(sum(size for _offset, size in reader.calls), 1020)

    def test_truncated_volumes_and_retry_against_correct_volume(self):
        records, target = self.acceptance_records(target_budget=520)
        blob, catalog = build_exchange(records, page_bytes=300, page_limit=5)

        # Locate the target packet's last byte using the catalog ticket ranges.
        _len, _entries, tickets = parse_catalog(catalog)
        plan = tickets[3]
        target_end = plan[-1][0] + plan[-1][1]

        after = RangeReader(blob[:target_end])           # cut after the target's last byte
        self.assertEqual(fetch_exchange(catalog, after, 7, 1), target)

        short = RangeReader(blob[:target_end - 1])       # cut the target's final byte
        with self.assertRaises(OggError):
            fetch_exchange(catalog, short, 7, 1)

        altered_records = [record for record in records]
        altered_records[3] = (7, b'Z' * len(target), 120, 520)
        other_blob, other_catalog = build_exchange(altered_records, page_bytes=300, page_limit=5)
        self.assertEqual(other_blob.count(b'OggS'), blob.count(b'OggS'))
        different = RangeReader(other_blob)
        with self.assertRaises(OggError):
            fetch_exchange(catalog, different, 7, 1)

        # The same catalog can be retried against the correct volume after failures.
        retry = RangeReader(blob)
        self.assertEqual(fetch_exchange(catalog, retry, 7, 1), target)

    def test_unticketed_packet_and_bad_serial_rejected(self):
        records, target = self.acceptance_records()
        blob, catalog = build_exchange(records, page_bytes=300, page_limit=6)
        with self.assertRaises(OggError):
            fetch_exchange(catalog, RangeReader(blob), 7, 0)
        with self.assertRaises(OggError):
            fetch_exchange(catalog, RangeReader(blob), 8, 0)
        with self.assertRaises(OggError):
            fetch_exchange(catalog, RangeReader(blob), 99, 1)

    def test_reader_oserror_is_ogg_error_and_ordinary_truncation_elsewhere_survives(self):
        records, target = self.acceptance_records(target_budget=520)
        blob, catalog = build_exchange(records, page_bytes=300, page_limit=5)
        _len, _entries, tickets = parse_catalog(catalog)
        plan = tickets[3]
        target_end = plan[-1][0] + plan[-1][1]

        # An OSError from the reader is surfaced as an OggError, never as a leak.
        with self.assertRaises(OggError):
            fetch_exchange(catalog, RangeReader(blob, raise_error=True), 7, 1)

        # Truncation entirely after the target's last byte does not hurt the fetch.
        self.assertLess(target_end, len(blob))
        reader = RangeReader(blob[:target_end])
        self.assertEqual(fetch_exchange(catalog, reader, 7, 1), target)

        # A short read inside a requested range fails this call, but the same
        # catalog still works when retried against the intact volume.
        with self.assertRaises(OggError):
            fetch_exchange(catalog, RangeReader(blob[:target_end - 1]), 7, 1)
        self.assertEqual(fetch_exchange(catalog, RangeReader(blob), 7, 1), target)

    def test_invalid_arguments_and_quota_failures(self):
        good = [(1, b'abc', 0, None)]
        with self.assertRaises(OggError):
            build_exchange([], page_bytes=300, page_limit=1)
        with self.assertRaises(OggError):
            build_exchange(good, page_bytes=299, page_limit=1)
        with self.assertRaises(OggError):
            build_exchange(good, page_bytes=300, page_limit=0)
        with self.assertRaises(OggError):
            build_exchange([(1 << 32, b'a', None, None)], page_bytes=300, page_limit=1)
        with self.assertRaises(OggError):
            build_exchange([(1, b'a', -1, None)], page_bytes=300, page_limit=1)
        with self.assertRaises(OggError):
            build_exchange([(1, b'a', None, -1)], page_bytes=300, page_limit=1)
        with self.assertRaises(OggError):
            build_exchange([(n, b'a', None, None) for n in range(5)],
                           page_bytes=300, page_limit=64)
        with self.assertRaises(OggError):
            build_exchange([(1, b'a', None, 1) for _ in range(5)],
                           page_bytes=300, page_limit=64)

    def test_impossible_layout_and_unfulfillable_budget(self):
        # A page cannot hold the packet under the requested page size; one page is unavailable.
        with self.assertRaises(OggError):
            build_exchange([(1, b'q' * 400, 0, None)], page_bytes=300, page_limit=1)
        # The 510-byte target occupies two clean ranges whose bytes total 510.
        # A budget one byte short cannot honor the ticket; the exact budget can.
        base = [(7, b's' * 16, None, None), (8, b'', None, None),
                (8, b'x' * 300, 40, None), (7, b'', 900, None)]
        too_small = base[:3] + [(7, b'T' * 510, 120, 509)] + base[3:]
        with self.assertRaises(OggError):
            build_exchange(too_small, page_bytes=300, page_limit=8)
        exact = base[:3] + [(7, b'T' * 510, 120, 510)] + base[3:]
        blob, catalog = build_exchange(exact, page_bytes=300, page_limit=8)
        self.assertEqual(fetch_exchange(catalog, RangeReader(blob), 7, 1), b'T' * 510)

    def test_packet_needing_three_ranges_cannot_be_ticketed_in_two_requests(self):
        # A 700-byte packet splits across three pages (255, 255, 190) and the
        # pages are not byte-adjacent, so two clean ranges cannot recover it.
        records = [(7, b'a' * 200, None, None),
                   (7, b't' * 700, 5, READ_BUDGET_MAX)]
        with self.assertRaises(OggError):
            build_exchange(records, page_bytes=300, page_limit=16)
        # The same packet without a ticket still participates in sequential reading.
        unticketed = [(7, b'a' * 200, None, None), (7, b't' * 700, 5, None)]
        blob, _catalog = build_exchange(unticketed, page_bytes=300, page_limit=16)
        self.assertEqual([p.data for p in packets(BytesIO(blob))],
                         [b'a' * 200, b't' * 700])

    def test_empty_ticketed_packet_needs_no_ranges_and_zero_budget(self):
        blob, catalog = build_exchange([(3, b'', 7, 0)], page_bytes=300, page_limit=1)
        reader = RangeReader(blob)
        self.assertEqual(fetch_exchange(catalog, reader, 3, 0), b'')
        self.assertEqual(reader.calls, [])

    def test_corrupt_catalog_rejected(self):
        _blob, catalog = build_exchange([(3, b'abc', 7, 3)], page_bytes=300, page_limit=1)
        with self.assertRaises(OggError):
            fetch_exchange(b'xxxx' + catalog[4:], lambda offset, size: b'', 3, 0)
        with self.assertRaises(OggError):
            fetch_exchange(catalog[:-1], lambda offset, size: b'', 3, 0)
