"""Tests for ogg.clip_opus and the Ogg Opus clipping contract."""

import os
import shutil
import tempfile
import tracemalloc
import unittest
from io import BytesIO

from ogg import (BOS, CONTINUED, EOS, OggError, _scan_opus_volume,
                 _ArchiveReader, clip_opus, packets)
from opus_fixture import (CountingReader, SwitchingReader, build_volume,
                          make_packet, make_tags, make_head,
                          rewrite_eos_granule)

MiB = 1 << 20


def expected_plan(volume_dict, pre_skip, eos_granule, windows):
    """Independent copy of the packet/granule mapping used by clip_opus."""
    from bisect import bisect_left, bisect_right
    bounds = volume_dict['bounds']  # decoded starts, final D sentinel
    plans = []
    for start, end in windows:
        ta = pre_skip + start
        tb = pre_skip + end
        e = bisect_left(bounds, tb) - 1
        back = ta - 3840
        s = 0 if back <= 0 else bisect_right(bounds, back) - 1
        plans.append((s, e, ta - bounds[s], tb - bounds[s]))
    return plans


def scan_blob(blob):
    return _scan_opus_volume(_ArchiveReader(lambda o, s: blob[o:o + s]), len(blob))


def audio_packets_from_file(path):
    """Return (head_bytes, tags_bytes, [audio packet bytes]) from a clip."""
    with open(path, 'rb') as handle:
        blob = handle.read()
    recovered = list(packets(BytesIO(blob)))
    head = recovered[0].data
    tags = recovered[1].data
    audio = [packet.data for packet in recovered[2:]]
    return head, tags, audio


class AcceptanceClipTests(unittest.TestCase):
    def setUp(self):
        self.work = tempfile.mkdtemp(prefix='clip-test-')
        self.dest = os.path.join(self.work, 'clips')

    def tearDown(self):
        shutil.rmtree(self.work, ignore_errors=True)

    def build_acceptance_recording(self, trim_fraction=0.3):
        # Non-zero pre-skip, code-3 multi-frame packets mixed with ordinary
        # 20 ms packets, and a legal end trim on the EOS page.
        audio = []
        for i in range(48):
            if i % 3 == 0:
                packet, duration = make_packet(i, config=5, code=3, frames=2,
                                               payload_len=320)
            else:
                packet, duration = make_packet(i, config=5, code=0,
                                               payload_len=210)
            audio.append((packet, duration))
        last_duration = audio[-1][1]
        return build_volume(pre_skip=480, channels=1, audio=audio,
                            packets_per_page=6,
                            eos_trim=int(last_duration * trim_fraction))

    def test_overlapping_non_aligned_windows_packets_preroll_endpoints(self):
        recording = self.build_acceptance_recording()
        blob = recording['blob']
        audible_end = recording['eos_granule'] - recording['pre_skip']
        # Two overlapping intervals whose endpoints are not packet boundaries.
        windows = [(5000, 12000), (9000, 22000)]
        self.assertLess(windows[-1][1], audible_end)
        plans = expected_plan(recording, recording['pre_skip'],
                               recording['eos_granule'], windows)

        reader = CountingReader(blob)
        result = clip_opus(reader, len(blob), windows, self.dest)

        self.assertEqual(result, [os.path.join(self.dest, f'{i}.ogg')
                                  for i in (1, 2)])
        self.assertTrue(os.path.isdir(self.dest))
        self.assertEqual(sorted(os.listdir(self.dest)), ['1.ogg', '2.ogg'])
        # No staging directories may linger beside the published directory.
        self.assertEqual(os.listdir(self.work), ['clips'])
        # The delivery read pass plus the validation pass stay within 2x length.
        self.assertLessEqual(sum(reader.requests), 2 * len(blob))

        for index, ((s, e, expected_ps, expected_eos), window) in enumerate(
                zip(plans, windows), start=1):
            path = os.path.join(self.dest, f'{index}.ogg')
            head, tags, audio = audio_packets_from_file(path)

            # Original OpusTags preserved byte-for-byte.
            self.assertEqual(tags, recording['tags'])

            # Original OpusHead preserved except the patched pre-skip field.
            expected_head = bytearray(recording['head'])
            import struct
            struct.pack_into('<H', expected_head, 10, expected_ps)
            self.assertEqual(head, bytes(expected_head))
            self.assertEqual(head[8], 1)
            self.assertEqual(head[9], 1)
            self.assertEqual(head[18], 0)

            # Exactly the contiguous source packet run, byte-identical and in
            # original order; the end packet contains the interval's last sample.
            expected_audio = [data for data, _d in recording['audio'][s:e + 1]]
            self.assertEqual(audio, expected_audio)
            self.assertEqual(len(audio), e - s + 1)

            # The rendered clip's own timestamps make a standard player play
            # exactly the requested audible interval.
            with open(path, 'rb') as handle:
                file_blob = handle.read()
            clip_index = _scan_opus_volume(
                _ArchiveReader(lambda o, sz: file_blob[o:o + sz]),
                len(file_blob), max_pages=None)
            self.assertEqual(clip_index.pre_skip, expected_ps)
            self.assertEqual(clip_index.eos_granule, expected_eos)
            self.assertEqual(clip_index.eos_granule - clip_index.pre_skip,
                             window[1] - window[0])

            # Pre-roll guarantee: at least 3840 decoded samples when the source
            # has enough history before the window; otherwise starts at packet 0.
            target_start = recording['pre_skip'] + window[0]
            back = target_start - 3840
            if back > 0:
                self.assertGreaterEqual(expected_ps, 3840)
                self.assertEqual(s, _bisect_right(recording['bounds'], back) - 1)
            else:
                self.assertEqual(s, 0)
                self.assertLess(expected_ps, 3840)

    def test_stereo_and_eight_windows_ordering(self):
        audio = [make_packet(i, config=30, stereo=1, code=0, payload_len=120)
                 for i in range(20)]  # CELT FB 10 ms -> 480 samples
        recording = build_volume(pre_skip=1200, channels=2, audio=audio,
                                 packets_per_page=5)
        windows = [(0, 100), (50, 400), (300, 900), (800, 1500),
                   (1400, 2200), (2100, 3000), (2900, 4200), (4000, 5000)]
        audible_end = recording['eos_granule'] - recording['pre_skip']
        self.assertTrue(all(end <= audible_end for _s, end in windows),
                        (audible_end, windows[-1]))
        clip_opus(CountingReader(recording['blob']), len(recording['blob']),
                  windows, self.dest)
        self.assertEqual(sorted(os.listdir(self.dest)),
                         [f'{i}.ogg' for i in range(1, 9)])
        for i in range(1, 9):
            head, _tags, audio = audio_packets_from_file(
                os.path.join(self.dest, f'{i}.ogg'))
            self.assertEqual(head[9], 2)  # stereo preserved
            self.assertTrue(audio)


class MutationAndRetryTests(unittest.TestCase):
    def setUp(self):
        self.work = tempfile.mkdtemp(prefix='clip-mut-')
        self.dest = os.path.join(self.work, 'clips')
        audio = []
        for i in range(40):
            packet, duration = make_packet(i, config=5, code=0, payload_len=180)
            audio.append((packet, duration))
        self.recording = build_volume(pre_skip=480, audio=audio,
                                     packets_per_page=8, eos_trim=200)
        self.windows = [(1000, 6000), (4000, 12000)]

    def tearDown(self):
        shutil.rmtree(self.work, ignore_errors=True)

    def assertNoDestination(self):
        self.assertFalse(os.path.exists(self.dest))
        self.assertEqual(os.listdir(self.work), [])

    def test_illegal_eos_granule_rejects_batch_then_restore_retry_succeeds(self):
        blob = self.recording['blob']
        bounds = self.recording['bounds']
        last_start = bounds[-2]
        # Trim one sample more than the last audio packet allows.
        illegal = last_start - 1
        mutated = rewrite_eos_granule(blob, illegal)
        self.assertNotEqual(mutated, blob)

        with self.assertRaisesRegex(OggError, 'EOS granule'):
            clip_opus(CountingReader(mutated), len(mutated),
                      self.windows, self.dest)
        self.assertNoDestination()

        # Other illegal EOS values are rejected as well.
        for bad in (0, self.recording['total'] + 5000, -1):
            bad_blob = rewrite_eos_granule(blob, bad)
            with self.subTest(bad=bad):
                with self.assertRaises(OggError):
                    clip_opus(CountingReader(bad_blob), len(bad_blob),
                              self.windows, self.dest)
            self.assertNoDestination()

        # Restore the original recording and retry the same destination path.
        clip_opus(CountingReader(blob), len(blob), self.windows, self.dest)
        self.assertTrue(os.path.isdir(self.dest))
        self.assertEqual(sorted(os.listdir(self.dest)), ['1.ogg', '2.ogg'])

    def test_crc_valid_but_granule_contradiction_on_non_final_page(self):
        # Flip a non-final audio page granule while keeping its CRC valid.
        blob = bytearray(self.recording['blob'])
        from ogg import HEADER, checksum
        pos = 0
        patched = False
        while pos < len(blob):
            raw = bytes(blob[pos:pos + HEADER.size])
            _m, _v, flags, g, _s, seq, _crc, nseg = HEADER.unpack(raw)
            plen = sum(blob[pos + 27:pos + 27 + nseg])
            end = pos + 27 + nseg + plen
            if not (flags & EOS) and seq >= 2:
                import struct as _struct
                _struct.pack_into('<q', blob, pos + 6, g + 12345)
                page = bytes(blob[pos:end])
                zeroed = page[:22] + b'\0\0\0\0' + page[26:]
                _struct.pack_into('<I', blob, pos + 22, checksum(zeroed))
                patched = True
                break
            pos = end
        self.assertTrue(patched)
        with self.assertRaisesRegex(OggError, 'granule'):
            clip_opus(CountingReader(bytes(blob)), len(blob),
                      self.windows, self.dest)
        self.assertNoDestination()


class ResourceQuotaTests(unittest.TestCase):
    def setUp(self):
        self.work = tempfile.mkdtemp(prefix='clip-res-')
        self.dest = os.path.join(self.work, 'clips')

    def tearDown(self):
        shutil.rmtree(self.work, ignore_errors=True)

    def test_large_overlapping_cut_and_both_resource_quota(self):
        # A recording comfortably above 3 MiB with thousands of 20 ms packets.
        count = 5200
        audio = [make_packet(i, config=5, code=0, payload_len=700)
                 for i in range(count)]
        recording = build_volume(pre_skip=480, channels=1, audio=audio,
                                packets_per_page=80)
        blob = recording['blob']
        self.assertGreater(len(blob), 3 * MiB)

        audible_end = recording['eos_granule'] - recording['pre_skip']
        length = audible_end
        windows = []
        for j in range(8):
            start = int(length * j * 0.055)
            end = min(length, start + int(length * 0.60))
            windows.append((start, end))
        plans = expected_plan(recording, recording['pre_skip'],
                            recording['eos_granule'], windows)

        reader = CountingReader(blob)
        tracemalloc.start()
        try:
            result = clip_opus(reader, len(blob), windows, self.dest)
            _current, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()

        self.assertEqual(len(result), 8)
        self.assertLessEqual(sum(reader.requests), 2 * len(blob),
                             'read byte budget exceeded')
        self.assertLessEqual(peak, 3 * MiB,
                              f'tracemalloc peak {peak} exceeds 3 MiB')

        # Every product is correct despite the overlapping large selection.
        for index, ((s, e, expected_ps, expected_eos), window) in enumerate(
                zip(plans, windows), start=1):
            path = os.path.join(self.dest, f'{index}.ogg')
            head, tags, audio_out = audio_packets_from_file(path)
            self.assertEqual(tags, recording['tags'])
            expected_head = bytearray(recording['head'])
            import struct
            struct.pack_into('<H', expected_head, 10, expected_ps)
            self.assertEqual(head, bytes(expected_head))
            expected_audio = [data for data, _d in recording['audio'][s:e + 1]]
            self.assertEqual(audio_out, expected_audio)
            with open(path, 'rb') as handle:
                file_blob = handle.read()
            checked = _scan_opus_volume(
                _ArchiveReader(lambda o, sz: file_blob[o:o + sz]),
                len(file_blob), max_pages=None)
            self.assertEqual(checked.eos_granule - checked.pre_skip,
                             window[1] - window[0])


class IoAndArgumentTests(unittest.TestCase):
    def setUp(self):
        self.work = tempfile.mkdtemp(prefix='clip-io-')
        self.dest = os.path.join(self.work, 'clips')
        audio = [make_packet(i, payload_len=80) for i in range(12)]
        self.recording = build_volume(pre_skip=480, audio=audio,
                                     packets_per_page=4)
        self.blob = self.recording['blob']
        self.windows = [(0, 1000)]

    def tearDown(self):
        shutil.rmtree(self.work, ignore_errors=True)

    def test_invalid_windows(self):
        bad_windows = [
            [], [(1, 2)] * 9, [(1,)], [(1, 2, 3)], [(-1, 2)], [(2, 2)],
            [(5, 1)], [(True, 5)], [('1', 5)], [(1, 2.5)], 'not-a-seq',
        ]
        for windows in bad_windows:
            with self.subTest(windows=windows):
                with self.assertRaises(OggError):
                    clip_opus(CountingReader(self.blob), len(self.blob),
                              windows, self.dest)
                self.assertFalse(os.path.exists(self.dest))

    def test_invalid_length_and_reader(self):
        with self.assertRaises(OggError):
            clip_opus(CountingReader(self.blob), 0, self.windows, self.dest)
        with self.assertRaises(OggError):
            clip_opus(CountingReader(self.blob), 32 * MiB + 1,
                      self.windows, self.dest)
        with self.assertRaises(OggError):
            clip_opus('not-callable', len(self.blob), self.windows, self.dest)

    def test_destination_rules(self):
        os.mkdir(self.dest)
        with self.assertRaises(OggError):
            clip_opus(CountingReader(self.blob), len(self.blob),
                      self.windows, self.dest)
        self.assertTrue(os.path.isdir(self.dest))  # untouched

        file_dest = os.path.join(self.work, 'a-file')
        with open(file_dest, 'wb') as handle:
            handle.write(b'x')
        with self.assertRaises(OggError):
            clip_opus(CountingReader(self.blob), len(self.blob),
                      self.windows, file_dest)

        missing_parent = os.path.join(self.work, 'no-such-parent', 'clips')
        with self.assertRaises(OggError):
            clip_opus(CountingReader(self.blob), len(self.blob),
                      self.windows, missing_parent)

    def test_oserror_and_short_read_report_ogg_error_and_retry(self):
        with self.assertRaises(OggError):
            clip_opus(CountingReader(self.blob, fail=True), len(self.blob),
                      self.windows, self.dest)
        self.assertFalse(os.path.exists(self.dest))

        truncated = self.blob[:len(self.blob) // 2]
        with self.assertRaises(OggError):
            clip_opus(CountingReader(truncated), len(truncated),
                      self.windows, self.dest)
        self.assertFalse(os.path.exists(self.dest))
        self.assertEqual(os.listdir(self.work), [])

        # Correct source retried against the same destination path.
        clip_opus(CountingReader(self.blob), len(self.blob),
                  self.windows, self.dest)
        self.assertTrue(os.path.isfile(os.path.join(self.dest, '1.ogg')))

    def test_switching_copy_readback_mismatch_rejected(self):
        # Volume B has identical layout/timing but different audio payloads.
        audio_b = []
        for i in range(12):
            packet, duration = make_packet(i, config=5, code=0, payload_len=80)
            packet = packet[:10] + bytes([packet[10] ^ 0xFF]) + packet[11:]
            audio_b.append((packet, duration))
        recording_b = build_volume(pre_skip=480, audio=audio_b,
                                   packets_per_page=4)
        self.assertEqual(len(recording_b['blob']), len(self.blob))
        reader = SwitchingReader(self.blob, recording_b['blob'])
        with self.assertRaisesRegex(OggError, 'read-back'):
            clip_opus(reader, len(self.blob), [(0, 5000)], self.dest)
        self.assertFalse(os.path.exists(self.dest))
        self.assertGreater(reader.switched_calls, 0)

        # Retry against the correct copy succeeds at the same path.
        clip_opus(CountingReader(self.blob), len(self.blob),
                  [(0, 5000)], self.dest)
        self.assertTrue(os.path.isfile(os.path.join(self.dest, '1.ogg')))

    def test_window_outside_audible_range(self):
        audible_end = self.recording['eos_granule'] - self.recording['pre_skip']
        with self.assertRaises(OggError):
            clip_opus(CountingReader(self.blob), len(self.blob),
                      [(0, audible_end + 1)], self.dest)
        self.assertFalse(os.path.exists(self.dest))


class ProfileLimitTests(unittest.TestCase):
    def setUp(self):
        self.work = tempfile.mkdtemp(prefix='clip-lim-')
        self.dest = os.path.join(self.work, 'clips')

    def tearDown(self):
        shutil.rmtree(self.work, ignore_errors=True)

    def test_page_limit_boundary(self):
        def build_with_audio_pages(n_audio):
            audio = [(make_packet(i, config=16, code=0, payload_len=0)[0], 120)
                     for i in range(n_audio)]  # CELT NB 2.5 ms -> 120 samples
            return build_volume(pre_skip=0, audio=audio, packets_per_page=1)

        exactly = build_with_audio_pages(4094)  # head + tags + 4094 = 4096 pages
        index = scan_blob(exactly['blob'])
        self.assertEqual(index.pages, 4096)

        too_many = build_with_audio_pages(4095)  # 4097 pages
        with self.assertRaisesRegex(OggError, '4096 page'):
            clip_opus(CountingReader(too_many['blob']), len(too_many['blob']),
                      [(0, 100)], self.dest)
        self.assertFalse(os.path.exists(self.dest))

    def test_tags_size_limit(self):
        big_tags = make_tags(zero_padding=65536)  # > 64 KiB total
        recording = build_volume(tags=big_tags,
                                  audio=[make_packet(0, payload_len=20)],
                                  packets_per_page=1)
        self.assertGreater(len(recording['tags']), 65536)
        with self.assertRaisesRegex(OggError, 'OpusTags'):
            clip_opus(CountingReader(recording['blob']),
                      len(recording['blob']), [(0, 100)], self.dest)
        self.assertFalse(os.path.exists(self.dest))

        exactly_tags = make_tags(zero_padding=65536 - len(make_tags()))
        recording_ok = build_volume(tags=exactly_tags,
                                    audio=[make_packet(0, payload_len=20)],
                                    packets_per_page=1)
        self.assertEqual(len(recording_ok['tags']), 65536)
        clip_opus(CountingReader(recording_ok['blob']),
                 len(recording_ok['blob']), [(0, 100)], self.dest)
        self.assertTrue(os.path.isfile(os.path.join(self.dest, '1.ogg')))

    def test_audio_packet_size_limit(self):
        too_big, _d = make_packet(0, config=5, code=0, payload_len=4096)
        self.assertEqual(len(too_big), 4097)
        recording = build_volume(audio=[(too_big, 960)], packets_per_page=1)
        with self.assertRaisesRegex(OggError, '4096'):
            clip_opus(CountingReader(recording['blob']),
                      len(recording['blob']), [(0, 100)], self.dest)
        self.assertFalse(os.path.exists(self.dest))

        exact, _d = make_packet(0, config=5, code=0, payload_len=4095)
        self.assertEqual(len(exact), 4096)
        recording_ok = build_volume(audio=[(exact, 960)], packets_per_page=1)
        clip_opus(CountingReader(recording_ok['blob']),
                  len(recording_ok['blob']), [(0, 100)], self.dest)
        self.assertTrue(os.path.isfile(os.path.join(self.dest, '1.ogg')))

    def test_bad_opus_head_rejected(self):
        bad_head = make_head(version=2)
        recording = build_volume(head=bad_head,
                                 audio=[make_packet(0)], packets_per_page=1)
        with self.assertRaises(OggError):
            clip_opus(CountingReader(recording['blob']),
                      len(recording['blob']), [(0, 100)], self.dest)
        self.assertFalse(os.path.exists(self.dest))

        bad_family = make_head(mapping_family=1)
        recording = build_volume(head=bad_family,
                                 audio=[make_packet(0)], packets_per_page=1)
        with self.assertRaises(OggError):
            clip_opus(CountingReader(recording['blob']),
                      len(recording['blob']), [(0, 100)], self.dest)


class LegacyPacketsTests(unittest.TestCase):
    def test_ordinary_mixed_stream_still_reads_and_truncation_rejected(self):
        from sample import sample
        data = sample()
        received = list(packets(BytesIO(data)))
        self.assertEqual(len(received), 4)
        with self.assertRaises(OggError):
            list(packets(BytesIO(data[:-1])))


class SplitEncapsulationTests(unittest.TestCase):
    """A source audio packet split across two Ogg pages must survive intact."""

    def test_split_audio_packet_reassembles_byte_exact(self):
        import struct as _struct
        from ogg import HEADER as _HEADER, checksum as _checksum
        from opus_fixture import lacing_segments as _lacing

        work = tempfile.mkdtemp(prefix='clip-split-')
        self.addCleanup(shutil.rmtree, work, ignore_errors=True)
        dest = os.path.join(work, 'clips')
        serial = 0xABCDEF01
        head = make_head(pre_skip=480)
        tags = make_tags()
        packets, durations = [], []
        for i in range(6):
            if i == 2:
                packet, duration = make_packet(i, config=5, code=0, payload_len=2990)
            else:
                packet, duration = make_packet(i, config=5, code=0, payload_len=120)
            packets.append(packet)
            durations.append(duration)
        total = sum(durations)

        blob = bytearray()
        sequence = 0

        def page(flags, granule, lacing, payload):
            nonlocal sequence
            page_bytes = bytearray(_HEADER.pack(
                b'OggS', 0, flags, granule, serial, sequence, 0, len(lacing)))
            page_bytes += bytes(lacing) + payload
            _struct.pack_into('<I', page_bytes, 22, _checksum(page_bytes))
            blob.extend(page_bytes)
            sequence += 1

        page(BOS, 0, _lacing(len(head)), head)
        page(0, 0, _lacing(len(tags)), tags)

        cumulative = 0
        lacing = []
        payload = bytearray()
        for i in (0, 1):
            lacing += _lacing(len(packets[i]))
            payload += packets[i]
            cumulative += durations[i]
        page(0, cumulative, lacing, bytes(payload))

        split_packet = packets[2]
        page(0, -1, [255], split_packet[:255])  # opens the split packet

        remainder = split_packet[255:]
        lacing = list(_lacing(len(remainder)))
        payload = bytearray(remainder)
        cumulative += durations[2]
        for i in (3, 4, 5):
            lacing += _lacing(len(packets[i]))
            payload += packets[i]
            cumulative += durations[i]
        self.assertEqual(cumulative, total)
        page(CONTINUED | EOS, total, lacing, bytes(payload))

        blob = bytes(blob)
        reader = CountingReader(blob)
        clip_opus(reader, len(blob), [(100, 3000)], dest)
        _head, _tags, out_audio = audio_packets_from_file(
            os.path.join(dest, '1.ogg'))
        # Window maps to packets 0..3; the split packet (index 2) is complete.
        self.assertEqual(out_audio, packets[0:4])
        self.assertLessEqual(sum(reader.requests), 2 * len(blob))


class ReaderAdaptationTests(unittest.TestCase):
    def setUp(self):
        self.work = tempfile.mkdtemp(prefix='clip-read-')
        self.dest = os.path.join(self.work, 'clips')
        audio = [make_packet(i, config=5, code=0, payload_len=160)
                 for i in range(16)]
        self.recording = build_volume(pre_skip=480, audio=audio,
                                     packets_per_page=4)
        self.blob = self.recording['blob']

    def tearDown(self):
        shutil.rmtree(self.work, ignore_errors=True)

    def test_short_chunks_and_bytes_like_returns_still_succeed(self):
        def short_reader(offset, size):
            # Always hand back at most 37 bytes (a permitted short read).
            return bytearray(self.blob[offset:offset + min(size, 37)])

        clip_opus(short_reader, len(self.blob), [(0, 2000)], self.dest)
        self.assertTrue(os.path.isfile(os.path.join(self.dest, '1.ogg')))

        import pathlib
        dest_path = pathlib.Path(self.work) / 'via-path'
        clip_opus(lambda o, s: memoryview(self.blob)[o:o + s],
                  len(self.blob), [(0, 2000)], os.fspath(dest_path))
        self.assertTrue((dest_path / '1.ogg').is_file())

    def test_zero_pre_skip_recording(self):
        audio = [(make_packet(i, config=5, code=0, payload_len=100)[0], 960)
                 for i in range(6)]
        recording = build_volume(pre_skip=0, audio=audio, packets_per_page=2)
        dest = os.path.join(self.work, 'zero')
        clip_opus(CountingReader(recording['blob']), len(recording['blob']),
                  [(0, 1500)], dest)
        head, _tags, out_audio = audio_packets_from_file(
            os.path.join(dest, '1.ogg'))
        import struct
        self.assertEqual(struct.unpack_from('<H', head, 10)[0], 0)
        self.assertEqual(len(out_audio), 2)  # packets 0 and 1 (960 each cover 1500)


def _bisect_right(sequence, value):
    from bisect import bisect_right
    return bisect_right(sequence, value)


if __name__ == '__main__':
    unittest.main(verbosity=2)
