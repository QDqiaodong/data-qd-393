"""Spec-accurate synthetic Ogg Opus volumes for testing ``ogg.clip_opus``.

The fixture builds valid Ogg pages with correct CRCs, OpusHead v1 family 0,
a parseable OpusTags packet, and Opus audio packets whose TOC declares the
desired durations (including code-3 multi-frame packets).  Frame *bodies*
are arbitrary deterministic bytes: ``clip_opus`` never decodes them.

Nothing here is imported by ``ogg.py``; it is test scaffolding only.
"""

import struct
import zlib

from ogg import BOS, CONTINUED, EOS, HEADER, checksum

# 48 kHz samples per TOC configuration (same table as ogg._OPUS_FRAME_SAMPLES).
FRAME_SAMPLES = (
    480, 960, 1920, 2880,
    480, 960, 1920, 2880,
    480, 960, 1920, 2880,
    480, 960,
    480, 960,
    120, 240, 480, 960,
    120, 240, 480, 960,
    120, 240, 480, 960,
    120, 240, 480, 960,
)


def make_head(pre_skip=480, channels=1, input_rate=48000, output_gain=0,
              mapping_family=0, version=1):
    """Build a 19-byte family-0 OpusHead packet."""
    return struct.pack('<8sBBHIHB', b'OpusHead', version, channels,
                       pre_skip, input_rate, output_gain, mapping_family)


def make_tags(vendor=b'fixture-vendor', comments=((b'ENCODER', b'clip-fixture'),),
              zero_padding=0):
    """Build an OpusTags packet, optionally followed by zero padding."""
    out = bytearray(b'OpusTags')
    out += struct.pack('<I', len(vendor)) + bytes(vendor)
    out += struct.pack('<I', len(comments))
    for key, value in comments:
        comment = bytes(key) + b'=' + bytes(value)
        out += struct.pack('<I', len(comment)) + comment
    out += b'\x00' * zero_padding
    return bytes(out)


def make_packet(index=0, config=5, stereo=0, code=0, frames=1, payload_len=None):
    """Build one Opus packet and return ``(packet_bytes, duration_samples)``.

    ``payload_len`` defaults to a deterministic size derived from ``index``;
    the payload carries the packet index so tests can prove byte identity.
    """
    toc = (config << 3) | ((stereo & 1) << 2) | (code & 3)
    if code == 3:
        if not 1 <= frames <= 48:
            raise ValueError('code-3 frame count must be 1..48 for these fixtures')
        header = bytes([toc, frames & 0x3F])
        duration = FRAME_SAMPLES[config] * frames
    else:
        header = bytes([toc])
        duration = FRAME_SAMPLES[config] * (1 if code == 0 else 2)
    if payload_len is None:
        # Deterministic payload size between ~40 and ~900 bytes.
        payload_len = 40 + (index * 137) % 860
    payload = bytes((index * 31 + j * 7 + (j >> 3)) & 0xFF
                    for j in range(payload_len))
    # Stamp the index at the front so identity checks are meaningful.
    stamp = struct.pack('<I', index)
    payload = stamp + payload[len(stamp):] if payload_len >= 4 else payload
    return header + payload, duration


def lacing_segments(length):
    segments = []
    while length >= 255:
        segments.append(255)
        length -= 255
    segments.append(length)
    return segments


class PageBuilder:
    """Collect whole packets into Ogg pages (never splits audio packets)."""

    def __init__(self, serial):
        self.serial = serial
        self.sequence = 0
        self.lacing = []
        self.payload = bytearray()

    def add(self, packet):
        segments = lacing_segments(len(packet))
        if len(self.lacing) + len(segments) > 255:
            raise AssertionError('page overflow; flush first')
        self.lacing.extend(segments)
        self.payload.extend(packet)

    def flush(self, flags, granule):
        page = bytearray(HEADER.pack(b'OggS', 0, flags, granule, self.serial,
                                     self.sequence, 0, len(self.lacing)))
        page.extend(self.lacing)
        page.extend(self.payload)
        struct.pack_into('<I', page, 22, checksum(page))
        self.sequence += 1
        self.lacing = []
        self.payload = bytearray()
        return bytes(page)


def render_header_pages(serial, sequence_start, head, tags):
    """Render BOS+OpusHead page and the OpusTags page(s).

    Returns ``(blob, next_sequence)``.  The tags packet may span pages when
    its lacing needs more than 255 entries; completion page carries granule 0.
    """
    blob = bytearray()
    seq = sequence_start
    head_pb = PageBuilder(serial)
    # PageBuilder tracks its own sequence; render directly to keep seq consistent.
    head_page = bytearray(HEADER.pack(b'OggS', 0, BOS, 0, serial, seq, 0,
                                      len(lacing_segments(len(head)))))
    head_lacing = lacing_segments(len(head))
    head_page.extend(head_lacing)
    head_page.extend(head)
    struct.pack_into('<I', head_page, 22, checksum(head_page))
    blob.extend(head_page)
    seq += 1

    segments = lacing_segments(len(tags))
    cursor = 0
    first = True
    while segments:
        chunk = segments[:255]
        segments = segments[255:]
        chunk_len = sum(chunk)
        payload = tags[cursor:cursor + chunk_len]
        cursor += chunk_len
        more = bool(segments)
        flags = 0 if first else CONTINUED
        first = False
        granule = -1 if more else 0
        page = bytearray(HEADER.pack(b'OggS', 0, flags, granule, serial, seq, 0,
                                     len(chunk)))
        page.extend(chunk)
        page.extend(payload)
        struct.pack_into('<I', page, 22, checksum(page))
        blob.extend(page)
        seq += 1
    return bytes(blob), seq


def build_volume(*, pre_skip=480, channels=1, serial=0x0D06F00D,
                 tags=None, audio=None, packets_per_page=8,
                 eos_trim=0, eos_granule=None, head=None):
    """Build a complete valid Ogg Opus recording.

    ``audio`` is a list of ``(packet_bytes, duration)``.  Non-final audio
    pages get the exact cumulative granule through their last packet; the
    EOS page granule is ``D - eos_trim`` (or ``eos_granule`` verbatim).
    Returns a dict with the blob and the timeline metadata.
    """
    if tags is None:
        tags = make_tags()
    if head is None:
        head = make_head(pre_skip=pre_skip, channels=channels)
    blob, seq = render_header_pages(serial, 0, head, tags)

    bounds = [0]
    for _packet, duration in audio:
        bounds.append(bounds[-1] + duration)
    total = bounds[-1]
    if eos_granule is None:
        eos_granule = total - eos_trim
    if not (0 <= eos_granule <= total):
        raise ValueError('eos_granule out of range')

    groups = [audio[i:i + packets_per_page]
              for i in range(0, len(audio), packets_per_page)]

    # Render audio pages directly with the global page sequence.  Every page
    # carries whole packets; non-final pages get the exact cumulative granule
    # through their last packet, the EOS page carries the (possibly trimmed)
    # final granule.
    blob = bytearray(blob)
    sequence = seq
    cumulative = 0
    for group_index, group in enumerate(groups):
        lacing = []
        payload = bytearray()
        for packet, _duration in group:
            segs = lacing_segments(len(packet))
            if len(lacing) + len(segs) > 255:
                raise AssertionError('group exceeds one page lacing budget')
            lacing.extend(segs)
            payload.extend(packet)
            cumulative += _duration
        is_last = group_index == len(groups) - 1
        flags = EOS if is_last else 0
        granule = eos_granule if is_last else cumulative
        page = bytearray(HEADER.pack(b'OggS', 0, flags, granule, serial,
                                     sequence, 0, len(lacing)))
        page.extend(lacing)
        page.extend(payload)
        struct.pack_into('<I', page, 22, checksum(page))
        blob.extend(page)
        sequence += 1

    tags_segments = len(lacing_segments(len(tags)))
    tags_pages = (tags_segments + 254) // 255
    return {
        'blob': bytes(blob),
        'serial': serial,
        'head': head,
        'tags': tags,
        'pre_skip': pre_skip,
        'audio': audio,
        'bounds': bounds,
        'total': total,
        'eos_granule': eos_granule,
        'page_count': 1 + tags_pages + len(groups),
    }


def rewrite_eos_granule(blob, new_granule):
    """Return a copy with the EOS page granule replaced and CRC recomputed."""
    data = bytearray(blob)
    pos = 0
    while pos < len(data):
        raw = bytes(data[pos:pos + HEADER.size])
        if len(raw) < HEADER.size:
            raise ValueError('truncated page')
        _m, _v, flags, _g, _s, _seq, _crc, nseg = HEADER.unpack(raw)
        lacing_end = pos + HEADER.size + nseg
        payload_len = sum(data[pos + HEADER.size:lacing_end])
        page_end = lacing_end + payload_len
        if flags & EOS:
            struct.pack_into('<q', data, pos + 6, new_granule)
            page = bytes(data[pos:page_end])
            zeroed = page[:22] + b'\x00\x00\x00\x00' + page[26:]
            struct.pack_into('<I', data, pos + 22, checksum(zeroed))
            return bytes(data)
        pos = page_end
    raise ValueError('no EOS page found')


class CountingReader:
    """read_at wrapper that records every requested size."""

    def __init__(self, blob, *, short_every=None, fail=False):
        self.blob = blob
        self.requests = []
        self.calls = 0
        self.short_every = short_every
        self.fail = fail

    def __call__(self, offset, size):
        self.calls += 1
        self.requests.append(size)
        if self.fail:
            raise OSError('simulated archive failure')
        chunk = self.blob[offset:offset + size]
        if self.short_every is not None and self.calls % self.short_every == 0:
            chunk = chunk[:max(0, len(chunk) // 2)]
        return chunk


class SwitchingReader:
    """Serve volume A during the validation pass and volume B afterwards.

    Pass 1 requests exactly ``len(a)`` bytes in total; once that threshold is
    crossed the next call (the delivery read-back pass) is routed to B.
    Both volumes are independently CRC-valid.
    """

    def __init__(self, blob_a, blob_b):
        self.a = blob_a
        self.b = blob_b
        self.requested = 0
        self.pass1_done = False
        self.switched_calls = 0

    def __call__(self, offset, size):
        use_b = self.pass1_done
        if use_b:
            self.switched_calls += 1
        blob = self.b if use_b else self.a
        self.requested += size
        if self.requested >= len(self.a):
            self.pass1_done = True
        return blob[offset:offset + size]
