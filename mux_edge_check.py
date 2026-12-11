import os
import shutil
import tempfile
from pathlib import Path

import ogg
from opus_fixture import build_volume, make_head, make_tags, make_packet

W = tempfile.mkdtemp(prefix='mux-edge-')
print('work', W)
try:
    left = Path(W) / 'left.ogg'
    right = Path(W) / 'right.ogg'
    l_frame_a = [bytes(range(30))]
    l_frame_b = [bytes((i * 5 + j) & 0xFF for j in range(30 + i * 10))
                 for i in range(3)]
    r_frame_a = [bytes(range(40))]
    r_frame_b = [bytes(range(50)), bytes(range(60)), bytes(range(70))]
    audio_l = [
        (ogg._build_opus_packet(0x08, l_frame_a, self_delimited=False), 960),
        (ogg._build_opus_packet(0x08, l_frame_b, self_delimited=False), 2880),
    ]
    audio_r = [
        (ogg._build_opus_packet(0x08, r_frame_a, self_delimited=False), 960),
        (ogg._build_opus_packet(0x08, r_frame_b, self_delimited=False), 2880),
    ]
    lb = build_volume(head=make_head(pre_skip=100, input_rate=48000, output_gain=10),
                      tags=make_tags(vendor=b'L'), audio=audio_l,
                      packets_per_page=1, eos_trim=100)['blob']
    rb = build_volume(head=make_head(pre_skip=100, input_rate=44100, output_gain=10),
                      tags=make_tags(vendor=b'R'), audio=audio_r,
                      packets_per_page=1, eos_trim=100)['blob']
    left.write_bytes(lb)
    right.write_bytes(rb)
    dest = Path(W) / 'out.ogg'
    ogg.mux_opus(left, right, dest, packet_samples=5760, packet_limit=10)
    assert dest.is_file()
    print('basic pathlib mux ok', dest.stat().st_size)

    # Argument validation.
    bad_args = [
        dict(packet_samples=119, packet_limit=10),
        dict(packet_samples=5761, packet_limit=10),
        dict(packet_samples=120.0, packet_limit=10),
        dict(packet_samples=True, packet_limit=10),
        dict(packet_samples=120, packet_limit=0),
        dict(packet_samples=120, packet_limit=65536),
        dict(packet_samples=120, packet_limit=1.0),
        dict(packet_samples=120, packet_limit=False),
    ]
    for kw in bad_args:
        try:
            ogg.mux_opus(left, right, Path(W) / 'x.ogg', **kw)
        except ogg.OggError:
            pass
        else:
            raise AssertionError(('accepted bad args', kw))
    for ch in (-1, 2, 0.0, True, '0', None):
        try:
            ogg.extract_opus(dest, ch, Path(W) / 'ch.ogg')
        except ogg.OggError:
            pass
        else:
            raise AssertionError(('accepted bad channel', ch))
    print('argument validation ok')

    # Existing destination and missing parent.
    existing = Path(W) / 'existing'
    existing.write_bytes(b'keep')
    try:
        ogg.mux_opus(left, right, existing, packet_samples=5760, packet_limit=10)
    except ogg.OggError:
        pass
    else:
        raise AssertionError('existing destination accepted')
    assert existing.read_bytes() == b'keep'
    missing_parent = Path(W) / 'no-dir' / 'out.ogg'
    try:
        ogg.extract_opus(dest, 0, missing_parent)
    except ogg.OggError:
        pass
    else:
        raise AssertionError('missing parent accepted')
    print('destination rules ok')

    # Incompatible timing metadata.
    bad_head = make_head(pre_skip=101, input_rate=48000, output_gain=10)
    bad_lb = build_volume(head=bad_head, tags=make_tags(vendor=b'L'),
                          audio=audio_l, packets_per_page=1, eos_trim=100)['blob']
    bad_left = Path(W) / 'bad-left.ogg'
    bad_left.write_bytes(bad_lb)
    bad_dest = Path(W) / 'bad-meta.ogg'
    try:
        ogg.mux_opus(bad_left, right, bad_dest, packet_samples=5760, packet_limit=10)
    except ogg.OggError as e:
        print('metadata mismatch:', e)
    else:
        raise AssertionError('metadata mismatch accepted')
    assert not bad_dest.exists()

    # Truncated source fails late and leaves no destination.
    trunc = Path(W) / 'trunc-left.ogg'
    trunc.write_bytes(lb[:-37])
    trunc_dest = Path(W) / 'trunc-out.ogg'
    try:
        ogg.mux_opus(trunc, right, trunc_dest, packet_samples=5760, packet_limit=10)
    except ogg.OggError as e:
        print('truncation:', e)
    else:
        raise AssertionError('truncated source accepted')
    assert not trunc_dest.exists()

    # CRC corruption in a source page fails and leaves no destination.
    corrupt = bytearray(lb)
    corrupt[-10] ^= 0xFF
    corrupt_path = Path(W) / 'crc-left.ogg'
    corrupt_path.write_bytes(bytes(corrupt))
    crc_dest = Path(W) / 'crc-out.ogg'
    try:
        ogg.mux_opus(corrupt_path, right, crc_dest, packet_samples=5760, packet_limit=10)
    except ogg.OggError as e:
        print('crc:', e)
    else:
        raise AssertionError('corrupt CRC source accepted')
    assert not crc_dest.exists()

    # Extract from truncated mux output leaves no output.
    trunc_multi = Path(W) / 'trunc-mux.ogg'
    trunc_multi.write_bytes(dest.read_bytes()[:-20])
    trunc_ch = Path(W) / 'trunc-ch.ogg'
    try:
        ogg.extract_opus(trunc_multi, 0, trunc_ch)
    except ogg.OggError as e:
        print('truncated multi:', e)
    else:
        raise AssertionError('truncated multistream accepted')
    assert not trunc_ch.exists()

    # Retry same destination after a failed source with the legal input.
    retry_dest = Path(W) / 'retry.ogg'
    try:
        ogg.mux_opus(trunc, right, retry_dest, packet_samples=5760, packet_limit=10)
    except ogg.OggError:
        pass
    assert not retry_dest.exists()
    ogg.mux_opus(left, right, retry_dest, packet_samples=5760, packet_limit=10)
    assert retry_dest.is_file()
    print('failure cleanup/retry ok')

    # Every RFC packing form parses and round-trips through the SD wrapper.
    cases = [
        (0x00, [b'']),
        (0x00, [b'a' * 1275]),
        (0x08, [b'x' * 10, b'x' * 10]),          # code 1 equal
        (0x08, [b'x' * 300, b'y' * 20]),         # code 2 two-byte first len
        (0x28, [bytes((i * 7) & 255 for i in range(100)) for _ in range(3)]),  # CBR code3
        (0x80, [bytes(((index + 1) * 13 + j) & 255 for j in range(n))
                for index, n in enumerate((300, 20, 40, 25))]),  # VBR code3 + two-byte length
    ]
    for prefix, frames in cases:
        regular = ogg._build_opus_packet(prefix, frames, self_delimited=False)
        parsed = ogg._parse_normal_opus(regular)
        assert [f.length for f in parsed.frames] == [len(f) for f in frames]
        sd = ogg._build_opus_packet(prefix, frames, self_delimited=True,
                                   padding=b'\0' * 9 if len(frames) >= 3 else b'')
        info = ogg._parse_self_delimited_opus_prefix(sd)
        assert info.consumed == len(sd)
        unwrapped = ogg._unwrap_self_delimited(sd[:info.consumed], info)
        assert ogg._parse_normal_opus(unwrapped).duration == parsed.duration
    print('RFC framing forms ok')

    print('ALL EDGE CHECKS PASSED')
finally:
    shutil.rmtree(W, ignore_errors=True)
