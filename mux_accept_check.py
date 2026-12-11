"""Standalone acceptance/resource check for ogg.mux_opus and ogg.extract_opus."""

import os
import shutil
import struct
import sys
import tempfile
import tracemalloc

sys.path.insert(0, '/workspace/project')

import ogg
from opus_fixture import build_volume, make_head, make_tags

MiB = 1 << 20
WORK = tempfile.mkdtemp(prefix='mux-accept-')
print('work', WORK)


def path(name):
    return os.path.join(WORK, name)


def write_blob(name, blob):
    p = path(name)
    with open(p, 'wb') as handle:
        handle.write(blob)
    return p


def measure(label, fn):
    tracemalloc.start(25)
    try:
        result = fn()
        _current, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    print(f'{label}: tracemalloc peak {peak} bytes ({peak / MiB:.3f} MiB)')
    if peak > 2 * MiB:
        raise AssertionError(f'{label} memory peak {peak} exceeds 2 MiB')
    return result, peak


def frames_from_mono_file(p):
    with open(p, 'rb') as handle:
        packets = list(ogg.packets(handle))
    head, tags = packets[0].data, packets[1].data
    audio = [packet.data for packet in packets[2:]]
    parsed = [ogg._parse_normal_opus(packet) for packet in audio]
    frames = []
    for packet, info in zip(audio, parsed):
        frames.extend(packet[f.start:f.end] for f in info.frames)
    granules = [packet.granule for packet in packets[2:]]
    return head, tags, audio, frames, granules, parsed


def multistream_frames(blob_packets):
    left_frames, right_frames, durations = [], [], []
    for packet in blob_packets:
        first, second, boundary = ogg._parse_multistream_audio(packet)
        for frame in first.frames:
            left_frames.append(packet[frame.start:frame.end])
        second_bytes = packet[boundary:]
        for frame in second.frames:
            right_frames.append(second_bytes[frame.start:frame.end])
        assert first.duration == second.duration
        durations.append(first.duration)
    return left_frames, right_frames, durations


try:
    # ------------------------------------------------------------------
    # Primary acceptance: 8x10 ms left in 3+5 packets; 4x20 ms right in
    # 1+1+2 packets; common 1500-sample EOS trim; 60 ms and two packets.
    # ------------------------------------------------------------------
    left_frames_expected = [
        bytes((0x40 + i * 13 + j * 7) & 0xFF for j in range(24 + i * 3))
        for i in range(8)
    ]
    right_frames_expected = [
        bytes((0x80 + i * 17 + j * 5) & 0xFF for j in range(40 + i * 11))
        for i in range(4)
    ]

    left_packets = [
        ogg._build_opus_packet(0x00, left_frames_expected[:3],
                               self_delimited=False),
        ogg._build_opus_packet(0x00, left_frames_expected[3:],
                               self_delimited=False),
    ]
    right_packets = [
        ogg._build_opus_packet(0x08, [right_frames_expected[0]],
                               self_delimited=False),
        ogg._build_opus_packet(0x08, [right_frames_expected[1]],
                               self_delimited=False),
        ogg._build_opus_packet(0x08, right_frames_expected[2:],
                               self_delimited=False),
    ]

    left_tags = make_tags(vendor=b'left-vendor',
                         comments=((b'ENCODER', b'left-recorder'),
                                   (b'CHANNEL', b'left')))
    right_tags = make_tags(vendor=b'right-vendor',
                           comments=((b'ENCODER', b'right-recorder'),))
    left_head = make_head(pre_skip=480, channels=1, input_rate=48000,
                          output_gain=256)
    right_head = make_head(pre_skip=480, channels=1, input_rate=44100,
                           output_gain=256)

    left_blob = build_volume(
        head=left_head, tags=left_tags,
        audio=[(left_packets[0], 1440), (left_packets[1], 2400)],
        packets_per_page=1, eos_trim=1500)['blob']
    right_blob = build_volume(
        head=right_head, tags=right_tags,
        audio=[(right_packets[0], 960), (right_packets[1], 960),
               (right_packets[2], 1920)],
        packets_per_page=1, eos_trim=1500)['blob']
    left_path = write_blob('left.ogg', left_blob)
    right_path = write_blob('right.ogg', right_blob)
    mux_path = path('mux.ogg')

    measure('primary mux', lambda: ogg.mux_opus(
        left_path, right_path, mux_path, packet_samples=2880,
        packet_limit=2))
    assert os.path.isfile(mux_path)
    with open(mux_path, 'rb') as handle:
        mux_packets = list(ogg.packets(handle))
    mux_head = mux_packets[0].data
    mux_tags = mux_packets[1].data
    mux_audio = [packet.data for packet in mux_packets[2:]]
    mux_granules = [packet.granule for packet in mux_packets[2:]]
    expected_mux_head = (make_head(pre_skip=480, channels=2,
                                   input_rate=48000, output_gain=256,
                                   mapping_family=255) +
                         bytes((2, 0, 0, 1)))
    assert mux_head == expected_mux_head, mux_head.hex()
    assert mux_tags == left_tags
    assert len(mux_audio) == 2, len(mux_audio)
    print('primary mux granules', mux_granules,
          'packet sizes', [len(p) for p in mux_audio])
    assert mux_granules[-1] == 2340
    assert all(g is not None and g <= 3840 for g in mux_granules)

    got_left, got_right, durations = multistream_frames(mux_audio)
    assert got_left == left_frames_expected
    assert got_right == right_frames_expected
    # Each packet's two substreams already have equal duration inside
    # multistream_frames; successive output groups may have different lengths.
    assert durations == [960, 2880], durations
    assert all(d <= 2880 for d in durations), durations
    # The final group must be at least the 1500-sample EOS trim.
    assert durations[-1] >= 1500

    ch0_path = path('extract-left.ogg')
    ch1_path = path('extract-right.ogg')
    measure('extract physical 0', lambda: ogg.extract_opus(mux_path, 0, ch0_path))
    measure('extract physical 1', lambda: ogg.extract_opus(mux_path, 1, ch1_path))

    h0, t0, a0, f0, g0, p0 = frames_from_mono_file(ch0_path)
    h1, t1, a1, f1, g1, p1 = frames_from_mono_file(ch1_path)
    expected_mono_head = make_head(pre_skip=480, channels=1,
                                   input_rate=48000, output_gain=256)
    assert h0 == expected_mono_head
    assert h1 == expected_mono_head
    assert t0 == left_tags and t1 == left_tags
    assert f0 == left_frames_expected
    assert f1 == right_frames_expected
    assert g0 == mux_granules and g1 == mux_granules
    assert len(a0) == 2 and len(a1) == 2
    print('primary extraction frame counts', len(f0), len(f1), 'granules', g0)

    # Existing destination is never overwritten.
    with open(path('existing.ogg'), 'wb') as handle:
        handle.write(b'x')
    try:
        ogg.mux_opus(left_path, right_path, path('existing.ogg'),
                     packet_samples=2880, packet_limit=2)
    except ogg.OggError:
        pass
    else:
        raise AssertionError('existing destination was overwritten')
    assert open(path('existing.ogg'), 'rb').read() == b'x'

    # ------------------------------------------------------------------
    # Config switch after left frame 3: no common legal two-packet group.
    # ------------------------------------------------------------------
    switched_left_frames = list(left_frames_expected)
    switched_packets = [
        ogg._build_opus_packet(0x00, switched_left_frames[:3],
                               self_delimited=False),
        ogg._build_opus_packet(0x20, switched_left_frames[3:],
                               self_delimited=False),
    ]  # 0x20 is config 4, also 10 ms / 480 samples per frame.
    switched_blob = build_volume(
        head=left_head, tags=left_tags,
        audio=[(switched_packets[0], 1440), (switched_packets[1], 2400)],
        packets_per_page=1, eos_trim=1500)['blob']
    switched_path = write_blob('left-switched.ogg', switched_blob)
    bad_mux_path = path('mux-switched.ogg')
    try:
        ogg.mux_opus(switched_path, right_path, bad_mux_path,
                     packet_samples=2880, packet_limit=2)
    except ogg.OggError as error:
        print('config-switch rejection:', error)
    else:
        raise AssertionError('config switch was incorrectly muxed')
    assert not os.path.exists(bad_mux_path)

    # Same destination path retried with the legal original left succeeds.
    ogg.mux_opus(left_path, right_path, bad_mux_path,
                 packet_samples=2880, packet_limit=2)
    assert os.path.isfile(bad_mux_path)
    os.unlink(bad_mux_path)

    # ------------------------------------------------------------------
    # Independent reversed-mapping family-255 file: stream 0 is self-delim
    # VBR code-3 with a two-byte length and Opus padding; mapping [1,0].
    # ------------------------------------------------------------------
    rev_path = path('reversed.ogg')
    rev_head = bytearray(make_head(pre_skip=0, channels=2, input_rate=48000,
                                    output_gain=0, mapping_family=255))
    rev_head += bytes((2, 0, 1, 0))  # physical 0 -> stream 1, physical 1 -> stream 0
    rev_tags = make_tags(vendor=b'third-party',
                         comments=((b'ENCODER', b'reversed-mux'),))
    rev_writer = ogg._OggFileWriter(rev_path, bytes(rev_head),
                                     serial=0x52455631)
    rev_writer.write_tags(rev_tags)

    def synthetic(seed, length):
        return bytes((seed * 31 + j * 7 + (j >> 3)) & 0xFF
                     for j in range(length))

    rev_s0_a = [synthetic(1, 300), synthetic(2, 20), synthetic(3, 40)]
    rev_s1_a = [synthetic(10, 50), synthetic(11, 60), synthetic(12, 70)]
    rev_s0_b = [synthetic(20, 260), synthetic(21, 25), synthetic(22, 45)]
    rev_s1_b = [synthetic(30, 55), synthetic(31, 65), synthetic(32, 75)]

    rev_ms_a = (ogg._build_opus_packet(0x28, rev_s0_a, self_delimited=True,
                                       padding=b'\0' * 7) +
                ogg._build_opus_packet(0x28, rev_s1_a, self_delimited=False))
    rev_ms_b = (ogg._build_opus_packet(0x28, rev_s0_b, self_delimited=True,
                                       padding=b'\0' * 11) +
                ogg._build_opus_packet(0x28, rev_s1_b, self_delimited=False))
    rev_writer.write_audio_packet(rev_ms_a, 2880, False)
    rev_writer.write_audio_packet(rev_ms_b, 5760, True)
    rev_writer.close()
    rev_good_blob = open(rev_path, 'rb').read()

    rev_ch0 = path('rev-ch0.ogg')
    rev_ch1 = path('rev-ch1.ogg')
    measure('reversed extract physical 0',
            lambda: ogg.extract_opus(rev_path, 0, rev_ch0))
    measure('reversed extract physical 1',
            lambda: ogg.extract_opus(rev_path, 1, rev_ch1))

    _h0, _t0, _a0, f_rev0, _g0, _p0 = frames_from_mono_file(rev_ch0)
    _h1, _t1, _a1, f_rev1, _g1, _p1 = frames_from_mono_file(rev_ch1)
    # mapping [1,0]: physical 0 is packed stream 1; physical 1 is stream 0.
    assert f_rev0 == rev_s1_a + rev_s1_b
    assert f_rev1 == rev_s0_a + rev_s0_b
    assert _t0 == rev_tags and _t1 == rev_tags
    assert _h0[:19] == make_head(pre_skip=0, channels=1)
    print('reversed mapping extraction OK',
          [len(x) for x in f_rev0], [len(x) for x in f_rev1])

    # CRC-valid mutation of the unselected (stream 0) final duration.
    mut_path = path('reversed-mut.ogg')
    with open(mut_path, 'wb') as handle:
        handle.write(rev_good_blob)

    def patch_last_eos_toc(file_path, new_toc):
        data = bytearray(open(file_path, 'rb').read())
        pos = 0
        target = None
        while pos < len(data):
            raw = bytes(data[pos:pos + ogg.HEADER.size])
            _m, _v, flags, _g, _s, _seq, _crc, nseg = ogg.HEADER.unpack(raw)
            lacing_start = pos + ogg.HEADER.size
            lacing = data[lacing_start:lacing_start + nseg]
            payload_start = lacing_start + nseg
            page_end = payload_start + sum(lacing)
            if flags & ogg.EOS:
                target = (pos, page_end, payload_start)
            pos = page_end
        assert target is not None
        page_start, page_end, payload_start = target
        data[payload_start] = new_toc  # first packed stream's TOC
        page = bytes(data[page_start:page_end])
        zeroed = page[:22] + b'\0\0\0\0' + page[26:]
        struct.pack_into('<I', data, page_start + 22, ogg.checksum(zeroed))
        with open(file_path, 'wb') as handle:
            handle.write(data)

    # Original stream-0 final TOC is config 5 / code 3 = 0x2B.  Config 16
    # uses 120-sample frames, so M=3 changes its duration from 2880 to 360.
    patch_last_eos_toc(mut_path, 0x83)
    mut_out = path('reversed-mut-out.ogg')
    try:
        ogg.extract_opus(mut_path, 0, mut_out)
    except ogg.OggError as error:
        print('cross-stream duration rejection:', error)
    else:
        raise AssertionError('duration mismatch between packed streams accepted')
    assert not os.path.exists(mut_out)

    # Restore the legal input at the same source path and retry the destination.
    with open(mut_path, 'wb') as handle:
        handle.write(rev_good_blob)
    ogg.extract_opus(mut_path, 0, mut_out)
    assert os.path.isfile(mut_out)
    print('mutated source restored and retried OK')

    # ------------------------------------------------------------------
    # Large combined recordings (>2 MiB total): mux and both extractions,
    # with tracemalloc peaks measured for every call.
    # ------------------------------------------------------------------
    large_count = 1700
    from opus_fixture import make_packet
    large_left_audio = [(make_packet(i, config=5, code=0, payload_len=700)[0], 960)
                        for i in range(large_count)]
    large_right_audio = [(make_packet(10000 + i, config=5, code=0,
                                      payload_len=700)[0], 960)
                         for i in range(large_count)]
    large_left_blob = build_volume(head=make_head(pre_skip=480),
                                   tags=make_tags(vendor=b'large-left'),
                                   audio=large_left_audio,
                                   packets_per_page=80)['blob']
    large_right_blob = build_volume(head=make_head(pre_skip=480),
                                    tags=make_tags(vendor=b'large-right'),
                                    audio=large_right_audio,
                                    packets_per_page=80)['blob']
    print('large source sizes MiB', len(large_left_blob) / MiB,
          len(large_right_blob) / MiB,
          'sum', (len(large_left_blob) + len(large_right_blob)) / MiB)
    assert len(large_left_blob) + len(large_right_blob) > 2 * MiB
    large_left_path = write_blob('large-left.ogg', large_left_blob)
    large_right_path = write_blob('large-right.ogg', large_right_blob)
    large_mux_path = path('large-mux.ogg')

    measure('large mux', lambda: ogg.mux_opus(
        large_left_path, large_right_path, large_mux_path,
        packet_samples=5760, packet_limit=65535))
    large_mux_size = os.path.getsize(large_mux_path)
    print('large mux size MiB', large_mux_size / MiB)
    large_track = ogg._load_multistream_track(large_mux_path)
    print('large mux packets/total/eos', large_track.packet_count,
          large_track.total, large_track.eos_granule)
    assert large_track.packet_count <= 65535

    large_ch0 = path('large-ch0.ogg')
    large_ch1 = path('large-ch1.ogg')
    measure('large extract 0',
            lambda: ogg.extract_opus(large_mux_path, 0, large_ch0))
    measure('large extract 1',
            lambda: ogg.extract_opus(large_mux_path, 1, large_ch1))
    h, t, audio, frames, granules, parsed = frames_from_mono_file(large_ch0)
    assert len(frames) == large_count
    assert len(audio) == large_track.packet_count
    h1, t1, audio1, frames1, g1, p1 = frames_from_mono_file(large_ch1)
    assert len(frames1) == large_count
    print('large roundtrip frames', len(frames), len(frames1),
          'output packets', len(audio), len(audio1))

    # The original sequential reader still reads ordinary mixed volumes and
    # rejects a truncated page (already covered by the repository suite, but
    # exercise the imported entry point here too).
    from sample import sample
    from io import BytesIO
    assert [p.data for p in ogg.packets(BytesIO(sample()))] == [
        b'aux', b'A' * 255 + b'first', b'', b'OK']
    try:
        list(ogg.packets(BytesIO(sample()[:-1])))
    except ogg.OggError:
        pass
    else:
        raise AssertionError('truncated ordinary stream was accepted')

    print('ALL ACCEPTANCE CHECKS PASSED')
finally:
    shutil.rmtree(WORK, ignore_errors=True)
