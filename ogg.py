"""Assemble bounded packets from CRC-checked Ogg pages."""

import base64
import fcntl
import hashlib
import hmac
import os
import shutil
import struct
import tempfile
import threading
import zlib
from array import array
from bisect import bisect_left, bisect_right
from contextlib import contextmanager
from dataclasses import dataclass, field
from io import BytesIO

HEADER = struct.Struct('<4sBBqIIIB')
CONTINUED, BOS, EOS = 1, 2, 4
PACKET_LIMIT = 1 << 20

# Exchange profile limits.
PAGE_BYTES_MIN = 300
PAGE_BYTES_MAX = 65307
PAGE_LIMIT_MIN = 1
PAGE_LIMIT_MAX = 64
EXCHANGE_PACKET_LIMIT = 16
EXCHANGE_STREAM_LIMIT = 4
EXCHANGE_PAYLOAD_LIMIT = 1 << 20
TICKET_LIMIT = 4
READ_BUDGET_MAX = 2 << 20
CATALOG_LIMIT = 1 << 14
CATALOG_MAGIC = b'OXC1'
CATALOG_VERSION = 1
MAX_FETCH_RANGES = 2
UINT32_MAX = 0xFFFFFFFF
INT64_MAX = (1 << 63) - 1


class OggError(ValueError):
    pass


def crc_entry(value):
    value <<= 24
    for _ in range(8):
        value = ((value << 1) ^ (0x04C11DB7 if value & 0x80000000 else 0)) & 0xFFFFFFFF
    return value


CRC = tuple(crc_entry(n) for n in range(256))


def checksum(data):
    value = 0
    for octet in data:
        value = ((value << 8) & 0xFFFFFFFF) ^ CRC[(value >> 24) ^ octet]
    return value


@dataclass(frozen=True)
class Packet:
    serial: int
    page: int
    data: bytes
    granule: int | None


@dataclass
class LogicalStream:
    sequence: int = 0
    ended: bool = False
    pending: bytearray = field(default_factory=bytearray)

    def consume(self, flags, sequence, lacing, payload):
        if self.ended or sequence != self.sequence or bool(flags & CONTINUED) != bool(self.pending):
            raise OggError('page sequence or continuation mismatch')
        completed = []
        offset = 0
        for length in lacing:
            if len(self.pending) + length > PACKET_LIMIT:
                raise OggError('packet exceeds 1 MiB')
            self.pending.extend(payload[offset:offset + length])
            offset += length
            if length < 255:
                completed.append(bytes(self.pending))
                self.pending.clear()
        if flags & EOS and self.pending:
            raise OggError('stream ended with a partial packet')
        self.ended = bool(flags & EOS)
        self.sequence = (sequence + 1) & 0xFFFFFFFF
        return completed


def exact(source, size):
    result = source.read(size)
    if len(result) != size:
        raise OggError('truncated Ogg page')
    return result


def packets(source):
    """Yield checked packets in completion order from a blocking binary stream."""
    streams = {}
    while raw := source.read(HEADER.size):
        if len(raw) != HEADER.size:
            raise OggError('truncated Ogg page header')
        magic, version, flags, granule, serial, sequence, expected, count = HEADER.unpack(raw)
        if magic != b'OggS' or version != 0 or flags & ~7 or granule < -1:
            raise OggError('invalid Ogg page header')
        lacing = exact(source, count)
        payload = exact(source, sum(lacing))
        if checksum(raw[:22] + b'\0' * 4 + raw[26:] + lacing + payload) != expected:
            raise OggError('Ogg page checksum mismatch')
        if flags & BOS:
            if serial in streams or sequence != 0 or len(streams) >= 32:
                raise OggError('invalid or excessive logical streams')
            streams[serial] = LogicalStream()
        if serial not in streams:
            raise OggError('missing beginning of logical stream')
        completed = streams[serial].consume(flags, sequence, lacing, payload)
        if not completed and granule != -1:
            raise OggError('granule without a complete packet')
        for n, packet in enumerate(completed):
            end = granule if n == len(completed) - 1 and granule >= 0 else None
            yield Packet(serial, sequence, packet, end)
    if not streams or any(not stream.ended for stream in streams.values()):
        raise OggError('missing logical stream end')


@dataclass(frozen=True)
class _ExchangePacket:
    serial: int
    ordinal: int
    data: bytes
    granule: int | None
    budget: int | None
    ticketed: bool


def _is_uint(value, bits):
    return isinstance(value, int) and not isinstance(value, bool) and 0 <= value <= (1 << bits) - 1


def _validate_records(records, page_bytes, page_limit):
    if not isinstance(records, (list, tuple)):
        raise OggError('records must be a sequence')
    if not (1 <= len(records) <= EXCHANGE_PACKET_LIMIT):
        raise OggError('an exchange volume holds 1 to 16 packets')
    if not _is_uint(page_bytes, 32) or not (PAGE_BYTES_MIN <= page_bytes <= PAGE_BYTES_MAX):
        raise OggError('page_bytes out of range')
    if not _is_uint(page_limit, 32) or not (PAGE_LIMIT_MIN <= page_limit <= PAGE_LIMIT_MAX):
        raise OggError('page_limit out of range')

    prepared = []
    serials = set()
    ordinals = {}
    total_payload = 0
    tickets = 0
    for record in records:
        if not isinstance(record, (list, tuple)) or len(record) != 4:
            raise OggError('each record must be (serial, data, granule, read_budget)')
        serial, data, granule, budget = record
        if not _is_uint(serial, 32):
            raise OggError('serial must be an unsigned 32-bit integer')
        if not isinstance(data, (bytes, bytearray, memoryview)):
            raise OggError('packet data must be bytes')
        data = bytes(data)
        if granule is not None and (not isinstance(granule, int) or isinstance(granule, bool)
                                    or not (0 <= granule <= INT64_MAX)):
            raise OggError('granule must be None or a non-negative signed 64-bit integer')
        if budget is not None:
            if not _is_uint(budget, 32) or budget > READ_BUDGET_MAX:
                raise OggError('read_budget must be None or between 0 and 2 MiB')
        serials.add(serial)
        if len(serials) > EXCHANGE_STREAM_LIMIT:
            raise OggError('an exchange volume holds at most 4 streams')
        ordinal = ordinals.get(serial, 0)
        ordinals[serial] = ordinal + 1
        total_payload += len(data)
        if total_payload > EXCHANGE_PAYLOAD_LIMIT:
            raise OggError('total packet payload exceeds 1 MiB')
        ticketed = budget is not None
        if ticketed:
            tickets += 1
            if tickets > TICKET_LIMIT:
                raise OggError('at most 4 packets may be ticketed per volume')
        prepared.append(_ExchangePacket(serial, ordinal, data, granule, budget, ticketed))
    return prepared


def _plan_layout(packets, page_bytes, page_limit):
    """Return a list of pages; each page is a list of (packet index, segment count, completes)."""
    n = len(packets)
    lengths = [len(packet.data) for packet in packets]
    serial_of = [packet.serial for packet in packets]
    stream_ids = sorted({packet.serial for packet in packets})
    # For every stream, the global packet indices belonging to it, in order.
    members = {sid: [index for index in range(n) if serial_of[index] == sid]
               for sid in stream_ids}
    dead = set()

    def fill_stream(sid, position, carry):
        """Enumerate legal pages for one stream starting at its member position."""
        indices = members[sid]
        options = []

        def extend(pos, current_carry, nseg, size, placements):
            if pos >= len(indices):
                return
            j = indices[pos]
            remaining = lengths[j] - current_carry
            if remaining == 0:
                # Empty packet, or a continued packet ending exactly on a 255-byte
                # boundary: the only lacing is a single zero terminator segment.
                if nseg >= 255 or size + 1 > page_bytes:
                    return
                zero_placements = placements + [(j, 1, True)]
                options.append((zero_placements, pos + 1, 0))
                if packets[j].granule is None:
                    extend(pos + 1, 0, nseg + 1, size + 1, zero_placements)
                return
            cap_segments = 255 - nseg
            cap_full = max(0, (page_bytes - size) // 256)
            full = min(remaining // 255, cap_segments, cap_full)
            left = remaining - full * 255
            terminator_cost = 1 if left == 0 else 1 + left
            can_terminate = nseg + full < 255 and size + full * 256 + terminator_cost <= page_bytes
            if not can_terminate:
                # Packet cannot finish here; flush after as many full segments as fit.
                if full:
                    options.append((placements + [(j, full, False)],
                                    pos, current_carry + full * 255))
                return
            new_nseg = nseg + full + 1
            new_size = size + full * 256 + terminator_cost
            new_placements = placements + [(j, full + 1, True)]
            # Flush immediately after completing packet j.
            options.append((new_placements, pos + 1, 0))
            # Optional earlier flushes at 255-byte segment boundaries (1 <= k < full),
            # which lets a granule-bearing packet be isolated on the next page.
            for k in range(1, full):
                options.append((placements + [(j, k, False)],
                                pos, current_carry + k * 255))
            # A granule-bearing packet may only be the last completion on its page,
            # otherwise its time stamp has nowhere to live in the Ogg header.
            if packets[j].granule is not None:
                return
            extend(pos + 1, 0, new_nseg, new_size, new_placements)

        extend(position, carry, 0, HEADER.size, [])
        # Deduplicate while preserving order.
        seen = set()
        unique = []
        for option in options:
            marker = (tuple(option[0]), option[1], option[2])
            if marker not in seen:
                seen.add(marker)
                unique.append(option)
        return unique

    def completed_frontier(state):
        # Smallest global packet index not yet fully completed. Pages may place
        # later same-stream segments (a non-terminating split) beyond it, but any
        # packet a page completes must be the current frontier so the sequential
        # reader observes packets in the input's completion order.
        completed = set()
        for stream_pos, sid in enumerate(stream_ids):
            pos, _carry = state[stream_pos]
            for member_position in range(pos):
                completed.add(members[sid][member_position])
        frontier = 0
        while frontier in completed:
            frontier += 1
        return frontier

    def solve(state, pages_used, started):
        # state: tuple of (position, carry) per stream; position indexes members[sid].
        if all(pos == len(members[sid]) and carry == 0
               for sid, (pos, carry) in zip(stream_ids, state)):
            return []
        key = (state, pages_used, started)
        if key in dead:
            return None
        if pages_used >= page_limit:
            dead.add(key)
            return None
        frontier = completed_frontier(state)
        for stream_pos, sid in enumerate(stream_ids):
            pos, carry = state[stream_pos]
            if pos == len(members[sid]) and carry == 0:
                continue
            # A stream's first page must be its BOS page, so a fresh stream may
            # only begin at its first packet with nothing carried in.
            if sid not in started and (pos != 0 or carry != 0):
                continue
            # The page must start at the completion frontier; later same-stream
            # packets may still ride along as non-terminating segments.
            if members[sid][pos] != frontier:
                continue
            choices = sorted(fill_stream(sid, pos, carry),
                             key=lambda option: option[0][-1][2], reverse=True)
            for placements, next_pos, next_carry in choices:
                next_state = list(state)
                if next_carry:
                    # Non-terminating split: completed packets on this page still
                    # advance the stream cursor; only the final packet stays open.
                    last_open_global = placements[-1][0]
                    open_position = members[sid].index(last_open_global)
                    next_state[stream_pos] = (open_position, next_carry)
                else:
                    next_state[stream_pos] = (next_pos, 0)
                tail = solve(tuple(next_state), pages_used + 1, started | {sid})
                if tail is not None:
                    return [placements] + tail
        dead.add(key)
        return None

    initial_state = tuple((0, 0) for _ in stream_ids)
    plan = solve(initial_state, 0, frozenset())
    if plan is None:
        raise OggError('no page layout satisfies the page size and page count limits')
    return plan


def _render_volume(packets, plan):
    """Render pages and locate every packet's payload bytes inside the blob."""
    blob = bytearray()
    sequences = {}
    started = set()
    carried = {}
    pending_serials = set()
    ranges = [[] for _ in packets]  # (blob offset, length) per packet
    page_sizes = []

    for placements in plan:
        first = placements[0][0]
        sid = packets[first].serial
        flags = CONTINUED if sid in pending_serials else 0
        if sid not in started:
            flags |= BOS
            started.add(sid)
        lacing = []
        payload = bytearray()
        # (packet index, payload offset within this page, payload length)
        payload_runs = []
        last_completed = None
        for index, segment_count, completes in placements:
            packet = packets[index]
            already = carried.get(index, 0)
            if not completes:
                lacing.extend(b'\xff' * segment_count)
                chunk = segment_count * 255
                payload_runs.append((index, len(payload), chunk))
                payload.extend(packet.data[already:already + chunk])
                carried[index] = already + chunk
                pending_serials.add(sid)
                continue
            full = segment_count - 1
            terminator = len(packet.data) - already - full * 255
            if full:
                lacing.extend(b'\xff' * full)
                chunk = full * 255
                payload_runs.append((index, len(payload), chunk))
                payload.extend(packet.data[already:already + chunk])
            lacing.append(terminator)
            if terminator:
                payload_runs.append((index, len(payload), terminator))
                payload.extend(packet.data[already + full * 255:])
            carried.pop(index, None)
            pending_serials.discard(sid)
            last_completed = index
        if last_completed is not None and last_index_of(packets, sid) == last_completed:
            flags |= EOS
        granule = -1
        if last_completed is not None and packets[last_completed].granule is not None:
            granule = packets[last_completed].granule
        sequence = sequences.get(sid, 0)
        sequences[sid] = sequence + 1
        page = bytearray(HEADER.pack(b'OggS', 0, flags, granule, sid, sequence, 0, len(lacing)))
        page.extend(lacing)
        header_and_lacing = len(page)
        page.extend(payload)
        struct.pack_into('<I', page, 22, checksum(page))
        payload_base = len(blob) + header_and_lacing
        for index, page_offset, length in payload_runs:
            if length:
                ranges[index].append((payload_base + page_offset, length))
        blob.extend(page)
        page_sizes.append(len(page))

    merged_ranges = []
    for packet_runs in ranges:
        merged = []
        for offset, length in packet_runs:
            if merged and merged[-1][0] + merged[-1][1] == offset:
                previous_off, previous_len = merged[-1]
                merged[-1] = (previous_off, previous_len + length)
            else:
                merged.append((offset, length))
        merged_ranges.append(merged)
    return bytes(blob), page_sizes, merged_ranges


def last_index_of(packets, serial):
    for index in range(len(packets) - 1, -1, -1):
        if packets[index].serial == serial:
            return index
    raise OggError('internal layout error')


def _ticket_request_plan(ranges, budget):
    """Pick at most two byte ranges whose total request size fits the budget.

    ``ranges`` are the packet's payload runs as (blob offset, length). Runs that
    are adjacent in the blob have already been merged; separate runs are disjoint
    and may have page headers between them, so a single read may only cover runs
    that are truly contiguous. We group contiguous runs into at most two requests.
    """
    if not ranges:
        return [] if budget >= 0 else None

    # First, collapse any runs that happen to be byte-adjacent into one request.
    groups = []
    for offset, length in ranges:
        if groups and groups[-1][0] + groups[-1][1] == offset:
            previous_off, previous_len = groups[-1]
            groups[-1] = (previous_off, previous_len + length)
        else:
            groups.append((offset, length))

    total_data = sum(length for _, length in groups)

    def span(start, end):
        return groups[start][0], groups[end][0] + groups[end][1] - groups[start][0]

    candidates = []
    if len(groups) <= MAX_FETCH_RANGES:
        # One request per contiguous group: reads exactly the payload bytes.
        candidates.append((total_data, list(groups)))
    if len(groups) == 1:
        candidates.append((groups[0][1], [groups[0]]))
    else:
        # Two spanning requests are only valid when each span is itself
        # contiguous, i.e. covers adjacent groups with nothing between them.
        for split in range(1, len(groups)):
            left_adjacent = all(groups[k][0] + groups[k][1] == groups[k + 1][0]
                                for k in range(0, split - 1))
            right_adjacent = all(groups[k][0] + groups[k][1] == groups[k + 1][0]
                                 for k in range(split, len(groups) - 1))
            if not left_adjacent or not right_adjacent:
                continue
            left = span(0, split - 1)
            right = span(split, len(groups) - 1)
            candidates.append((left[1] + right[1], [left, right]))
        # A single whole-packet span is valid only if every run is contiguous.
        if len(groups) > 1 and all(groups[k][0] + groups[k][1] == groups[k + 1][0]
                                   for k in range(len(groups) - 1)):
            whole = span(0, len(groups) - 1)
            candidates.append((whole[1], [whole]))

    candidates.sort(key=lambda item: item[0])
    for size, plan in candidates:
        if size <= budget and len(plan) <= MAX_FETCH_RANGES:
            return plan
    return None


def _encode_catalog(packets, blob, ranges, ticket_plans):
    catalog = bytearray()
    catalog.extend(CATALOG_MAGIC)
    catalog.append(CATALOG_VERSION)
    catalog.append(len(packets))
    catalog.append(len(ticket_plans))
    catalog.append(0)
    catalog.extend(struct.pack('<I', len(blob)))
    for index, packet in enumerate(packets):
        if not ranges[index]:
            offset, length = 0, 0
        else:
            offset = ranges[index][0][0]
            length = sum(run_length for _, run_length in ranges[index])
        granule = -1 if packet.granule is None else packet.granule
        catalog.extend(struct.pack('<IIIIIqI', packet.serial, packet.ordinal, offset, length,
                                  0, granule, zlib.crc32(packet.data) & UINT32_MAX))
    for index, plan in ticket_plans:
        if len(plan) > MAX_FETCH_RANGES:
            raise OggError('internal catalog error')
        catalog.append(index)
        catalog.append(len(plan))
        catalog.extend(b'\0\0')
        for offset, size in plan:
            catalog.extend(struct.pack('<II', offset, size))
    if len(catalog) > CATALOG_LIMIT:
        raise OggError('catalog exceeds 16 KiB')
    return bytes(catalog)


def _parse_catalog(catalog):
    if not isinstance(catalog, (bytes, bytearray, memoryview)):
        raise OggError('catalog must be bytes')
    catalog = bytes(catalog)
    if len(catalog) < 8 or catalog[:4] != CATALOG_MAGIC:
        raise OggError('bad exchange catalog magic')
    version, n_packets, n_tickets, flags = catalog[4], catalog[5], catalog[6], catalog[7]
    if version != CATALOG_VERSION or flags != 0 or n_packets == 0:
        raise OggError('unsupported exchange catalog')
    pos = 8
    blob_len = struct.unpack_from('<I', catalog, pos)[0]
    pos += 4
    entries = []
    seen = set()
    for _ in range(n_packets):
        if pos + 32 > len(catalog):
            raise OggError('truncated exchange catalog')
        serial, ordinal, offset, length, _reserved, granule, crc = struct.unpack_from('<IIIIIqI', catalog, pos)
        pos += 32
        if _reserved != 0 or (serial, ordinal) in seen:
            raise OggError('invalid exchange catalog entry')
        if offset + length > blob_len:
            raise OggError('catalog location outside the volume')
        seen.add((serial, ordinal))
        entries.append({'serial': serial, 'ordinal': ordinal, 'offset': offset,
                        'length': length, 'granule': granule, 'crc': crc})
    tickets = {}
    for _ in range(n_tickets):
        if pos + 4 > len(catalog):
            raise OggError('truncated exchange catalog ticket')
        packet_index, n_ranges = catalog[pos], catalog[pos + 1]
        pos += 4
        if packet_index >= n_packets or n_ranges > MAX_FETCH_RANGES:
            raise OggError('invalid exchange catalog ticket')
        plan = []
        previous_end = 0
        for _ in range(n_ranges):
            if pos + 8 > len(catalog):
                raise OggError('truncated exchange catalog range')
            offset, size = struct.unpack_from('<II', catalog, pos)
            pos += 8
            if size == 0 or offset + size > blob_len:
                raise OggError('catalog range outside the volume')
            if plan and offset < previous_end:
                raise OggError('catalog ranges overlap or are unsorted')
            previous_end = offset + size
            plan.append((offset, size))
        if packet_index in tickets:
            raise OggError('duplicate exchange ticket')
        tickets[packet_index] = plan
    if pos != len(catalog):
        raise OggError('trailing bytes in exchange catalog')
    return blob_len, entries, tickets


def build_exchange(records, *, page_bytes, page_limit):
    """Build a sequentially readable Ogg volume and a random-access packet catalog."""
    packets_ready = _validate_records(records, page_bytes, page_limit)
    plan = _plan_layout(packets_ready, page_bytes, page_limit)
    blob, page_sizes, ranges = _render_volume(packets_ready, plan)
    if len(page_sizes) > page_limit or any(size > page_bytes for size in page_sizes):
        raise OggError('layout violates the exchange page quotas')

    ticket_plans = []
    for index, packet in enumerate(packets_ready):
        if not packet.ticketed:
            continue
        plan_ranges = _ticket_request_plan(ranges[index], packet.budget)
        if plan_ranges is None:
            raise OggError('a ticketed packet cannot be fetched within its read budget')
        ticket_plans.append((index, plan_ranges))

    # The sequential reader must recover exactly the submitted packets.
    recovered = list(packets(BytesIO(blob)))
    if len(recovered) != len(packets_ready):
        raise OggError('internal layout error')
    for observed, expected in zip(recovered, packets_ready):
        if (observed.serial != expected.serial or observed.data != expected.data
                or observed.granule != expected.granule):
            raise OggError('internal layout error')

    catalog = _encode_catalog(packets_ready, blob, ranges, ticket_plans)
    return blob, catalog


def fetch_exchange(catalog, read_at, serial, ordinal):
    """Return the bytes of one ticketed packet, located and verified via the catalog."""
    if not callable(read_at) or not _is_uint(serial, 32) or not _is_uint(ordinal, 32):
        raise OggError('invalid fetch_exchange arguments')
    _blob_len, entries, tickets = _parse_catalog(catalog)
    packet_index = None
    for index, entry in enumerate(entries):
        if entry['serial'] == serial and entry['ordinal'] == ordinal:
            packet_index = index
            break
    if packet_index is None or packet_index not in tickets:
        raise OggError('no ticket for the requested packet')

    request_plan = tickets[packet_index]
    chunks = []
    for offset, size in request_plan:
        try:
            chunk = read_at(offset, size)
        except OSError as error:
            raise OggError('volume range is not readable') from error
        if not isinstance(chunk, (bytes, bytearray, memoryview)):
            raise OggError('read_at must return bytes')
        chunk = bytes(chunk)
        if len(chunk) != size:
            raise OggError('short read for ticketed packet')
        chunks.append(chunk)
    data = b''.join(chunks)
    entry = entries[packet_index]
    if len(data) != entry['length'] or (zlib.crc32(data) & UINT32_MAX) != entry['crc']:
        raise OggError('fetched packet does not match the catalog')
    return data


# ---------------------------------------------------------------------------
# Ogg Opus listening clips (ogg.clip_opus)
# ---------------------------------------------------------------------------

OPUS_RATE = 48000
CLIP_VOLUME_LIMIT = 32 << 20
CLIP_PAGE_LIMIT = 4096
OPUS_TAGS_LIMIT = 64 << 10
OPUS_AUDIO_PACKET_LIMIT = 4096
CLIP_WINDOW_LIMIT = 8
OPUS_PREROLL_SAMPLES = 3840
OPUS_HEAD_MAGIC = b'OpusHead'
OPUS_TAGS_MAGIC = b'OpusTags'

# Samples per frame at 48 kHz indexed by the five-bit TOC configuration
# (RFC 6716 Table 2).  The configuration index's low two bits select the
# frame duration inside each mode/bandwidth group.
_OPUS_FRAME_SAMPLES = (
    480, 960, 1920, 2880,          # 0..3   SILK NB    10/20/40/60 ms
    480, 960, 1920, 2880,          # 4..7   SILK MB
    480, 960, 1920, 2880,          # 8..11  SILK WB
    480, 960,                       # 12..13 Hybrid SWB 10/20 ms
    480, 960,                       # 14..15 Hybrid FB  10/20 ms
    120, 240, 480, 960,            # 16..19 CELT NB    2.5/5/10/20 ms
    120, 240, 480, 960,            # 20..23 CELT WB
    120, 240, 480, 960,            # 24..27 CELT SWB
    120, 240, 480, 960,            # 28..31 CELT FB
)


def _opus_packet_duration(packet):
    """Decode only the TOC of an Opus packet and return its 48 kHz samples."""
    if len(packet) < 1:
        raise OggError('empty Opus audio packet')
    per_frame = _OPUS_FRAME_SAMPLES[packet[0] >> 3]
    code = packet[0] & 3
    if code == 0:
        frames = 1
    elif code in (1, 2):
        frames = 2
    else:
        if len(packet) < 2:
            raise OggError('truncated Opus multi-frame packet')
        # RFC 6716 numbers bit 0 as the most significant bit, so the frame
        # count M in bits 2..7 is the low six bits of the second byte.
        frames = packet[1] & 0x3F
        if frames == 0:
            raise OggError('Opus multi-frame packet declares zero frames')
    duration = per_frame * frames
    if duration > OPUS_RATE * 120 // 1000:  # packets are at most 120 ms
        raise OggError('Opus packet duration exceeds the 120 ms limit')
    return duration


class _ArchiveReader:
    """Positional ``read_at`` adapter with exact-fill and error translation."""

    def __init__(self, read_at):
        if not callable(read_at):
            raise OggError('read_at must be callable')
        self.read_at = read_at

    def exact(self, offset, size):
        if isinstance(offset, bool) or not isinstance(offset, int) or offset < 0:
            raise OggError('invalid archive read offset')
        if isinstance(size, bool) or not isinstance(size, int) or size < 0:
            raise OggError('invalid archive read size')
        if size == 0:
            return b''
        result = bytearray()
        position = offset
        remaining = size
        while remaining:
            try:
                chunk = self.read_at(position, remaining)
            except OSError as error:
                raise OggError('archive read failed') from error
            if not isinstance(chunk, (bytes, bytearray, memoryview)):
                raise OggError('read_at must return bytes')
            chunk = bytes(chunk)
            if not chunk:
                raise OggError('short read from archive')
            if len(chunk) > remaining:
                chunk = chunk[:remaining]
            result.extend(chunk)
            taken = len(chunk)
            position += taken
            remaining -= taken
        return bytes(result)


class _OpusVolume:
    """Compact validation index: no audio payload bytes are retained."""

    __slots__ = ('serial', 'head', 'pre_skip', 'tags', 'eos_granule',
                 'bounds', 'crcs', 'run_start', 'run_off', 'run_len',
                 'pages', 'audio_count')

    def __init__(self):
        self.serial = None
        self.head = None
        self.pre_skip = None
        self.tags = None
        self.eos_granule = None
        # bounds[k] is the decoded start sample of audio packet k; the final
        # appended value is the total decoded sample count D.
        self.bounds = array('Q')
        self.crcs = array('I')       # CRC-32 of each complete audio packet
        self.run_start = array('I')  # first run index of packet k (+sentinel)
        self.run_off = array('I')     # absolute archive offset of a payload run
        self.run_len = array('I')     # length of that run
        self.pages = 0
        self.audio_count = 0


def _parse_opus_head(packet):
    # Family 0 ID header is exactly 19 octets: magic(8), version(1),
    # channels(1), pre-skip u16@10, input rate u32@12, output gain u16@16,
    # mapping family u8@18 (RFC 7845 Figure 2).
    if len(packet) != 19 or packet[:8] != OPUS_HEAD_MAGIC:
        raise OggError('invalid OpusHead packet')
    if packet[8] != 1:
        raise OggError('unsupported OpusHead version')
    if packet[9] not in (1, 2):
        raise OggError('OpusHead must declare one or two channels')
    pre_skip = struct.unpack_from('<H', packet, 10)[0]
    if packet[18] != 0:
        raise OggError('only Opus channel mapping family 0 is supported')
    return pre_skip


def _parse_opus_tags(packet):
    if len(packet) > OPUS_TAGS_LIMIT:
        raise OggError('OpusTags exceeds the 64 KiB limit')
    if len(packet) < 16 or packet[:8] != OPUS_TAGS_MAGIC:
        raise OggError('invalid OpusTags packet')
    pos = 8
    vendor_length = struct.unpack_from('<I', packet, pos)[0]
    pos += 4
    if vendor_length > len(packet) - pos:
        raise OggError('truncated OpusTags vendor string')
    pos += vendor_length
    if pos + 4 > len(packet):
        raise OggError('truncated OpusTags comment count')
    comment_count = struct.unpack_from('<I', packet, pos)[0]
    pos += 4
    for _ in range(comment_count):
        if pos + 4 > len(packet):
            raise OggError('truncated OpusTags comment')
        comment_length = struct.unpack_from('<I', packet, pos)[0]
        pos += 4
        if comment_length > len(packet) - pos:
            raise OggError('truncated OpusTags comment value')
        pos += comment_length
    # Some muxers (notably libopusenc) append zero padding to the comment
    # packet; tolerate only all-zero trailing octets, reject other trailing
    # bytes as a malformed header.
    if any(packet[pos:]):
        raise OggError('trailing bytes in OpusTags')


def _scan_opus_volume(reader, length, *, max_pages=CLIP_PAGE_LIMIT, check_crc=True):
    """Validate a complete Ogg Opus recording through ``read_at``.

    Pages are CRC-checked, the two header packets and every audio packet are
    structurally checked, and every granule position is reconciled with the
    TOC-derived packet durations.  The returned index locates every audio
    packet and records its CRC without keeping its bytes.  ``check_crc=False``
    is used for the cheap post-render timing gate on pages this module itself
    just checksummed while writing.
    """
    if isinstance(length, bool) or not isinstance(length, int) or length <= 0:
        raise OggError('length must be a positive integer')
    if length > CLIP_VOLUME_LIMIT:
        raise OggError('recording exceeds the 32 MiB volume limit')

    volume = _OpusVolume()
    pos = 0
    page_index = 0
    sequence_next = 0
    eos_seen = False
    cum_samples = 0

    # State for reassembling one packet that may span several pages.
    pending = bytearray()
    pending_crc = 0
    pending_runs = []  # mutable [absolute_offset, length] runs for the open packet

    while pos < length:
        if max_pages is not None and page_index >= max_pages:
            raise OggError('recording exceeds the 4096 page limit')

        page_pos = pos
        raw = reader.exact(page_pos, HEADER.size)
        magic, version, flags, granule, serial, sequence, expected_crc, segment_count = HEADER.unpack(raw)
        if magic != b'OggS' or version != 0 or flags & ~7 or granule < -1:
            raise OggError('invalid Ogg page header')

        lacing = reader.exact(page_pos + HEADER.size, segment_count)
        payload_length = sum(lacing)
        payload = reader.exact(page_pos + HEADER.size + segment_count, payload_length)
        page_size = HEADER.size + segment_count + payload_length
        if check_crc and checksum(raw[:22] + b'\0' * 4 + raw[26:] + lacing + payload) != expected_crc:
            raise OggError('Ogg page checksum mismatch')

        if page_index == 0:
            if not (flags & BOS):
                raise OggError('the first Ogg page must carry BOS')
            volume.serial = serial
        elif (flags & BOS) or serial != volume.serial:
            raise OggError('the recording must be a single Opus logical stream')
        if sequence != sequence_next:
            raise OggError('Ogg page sequence number mismatch')
        sequence_next = (sequence_next + 1) & 0xFFFFFFFF
        page_index += 1
        volume.pages = page_index
        pos = page_pos + page_size

        if bool(flags & CONTINUED) != bool(pending):
            raise OggError('Ogg continuation flag does not match the open packet')

        payload_base = page_pos + HEADER.size + segment_count
        payload_cursor = 0
        completions_on_page = 0
        last_audio_end = None

        for segment_length in lacing:
            if payload_cursor + segment_length > len(payload):
                raise OggError('Ogg lacing segment exceeds its page payload')
            chunk_offset = payload_base + payload_cursor
            chunk = payload[payload_cursor:payload_cursor + segment_length]
            payload_cursor += segment_length

            pending.extend(chunk)
            pending_crc = zlib.crc32(chunk, pending_crc)
            # Enforce the profile packet caps while reassembling so a malformed
            # split packet cannot grow a large Python buffer before completion.
            if volume.head is None:
                packet_cap = 19  # family-0 OpusHead is exactly 19 octets
            elif volume.tags is None:
                packet_cap = OPUS_TAGS_LIMIT
            else:
                packet_cap = OPUS_AUDIO_PACKET_LIMIT
            if len(pending) > packet_cap:
                if volume.head is None:
                    raise OggError('invalid OpusHead packet size')
                if volume.tags is None:
                    raise OggError('OpusTags exceeds the 64 KiB limit')
                raise OggError('an Opus audio packet exceeds 4096 bytes')
            if pending_runs and pending_runs[-1][0] + pending_runs[-1][1] == chunk_offset:
                pending_runs[-1][1] += segment_length
            else:
                pending_runs.append([chunk_offset, segment_length])

            if segment_length == 255:
                # A 255 segment never terminates the packet.
                continue

            packet = bytes(pending)
            packet_crc = pending_crc
            runs = pending_runs
            pending = bytearray()
            pending_crc = 0
            pending_runs = []
            completions_on_page += 1

            if volume.head is None:
                volume.pre_skip = _parse_opus_head(packet)
                volume.head = packet
            elif volume.tags is None:
                _parse_opus_tags(packet)
                volume.tags = packet
            else:
                if len(packet) > OPUS_AUDIO_PACKET_LIMIT:
                    raise OggError('an Opus audio packet exceeds 4096 bytes')
                duration = _opus_packet_duration(packet)
                k = volume.audio_count
                volume.bounds.append(cum_samples)
                volume.crcs.append(packet_crc & UINT32_MAX)
                volume.run_start.append(len(volume.run_off))
                for run_offset, run_length in runs:
                    if run_offset > UINT32_MAX or run_length > UINT32_MAX:
                        raise OggError('packet location exceeds the supported range')
                    volume.run_off.append(run_offset)
                    volume.run_len.append(run_length)
                cum_samples += duration
                volume.audio_count += 1
                last_audio_end = cum_samples

        if payload_cursor != payload_length:
            raise OggError('Ogg payload does not match its lacing table')
        if flags & EOS and pending:
            raise OggError('EOS page ends with a partial packet')

        if completions_on_page == 0:
            if granule != -1:
                raise OggError('a page completing no packet must use granule -1')
        elif last_audio_end is not None:
            if flags & EOS:
                if granule < 0:
                    raise OggError('invalid EOS granule position')
                total_decoded = cum_samples
                last_packet_duration = total_decoded - volume.bounds[-1]
                end_trim = total_decoded - granule
                if end_trim < 0 or end_trim > last_packet_duration:
                    raise OggError('EOS granule contradicts the final audio packet duration')
                if granule < volume.pre_skip:
                    raise OggError('EOS granule is before the Opus pre-skip')
                volume.eos_granule = granule
            elif granule != last_audio_end:
                raise OggError('non-final page granule contradicts its packet durations')
        elif granule != 0:
            # The page completes only OpusHead/OpusTags; RFC 7845 requires 0.
            raise OggError('Opus header page granule must be zero')

        if flags & EOS:
            eos_seen = True
            break

    if not eos_seen:
        raise OggError('recording has no end-of-stream page')
    if volume.head is None or volume.tags is None:
        raise OggError('recording is missing an OpusHead or OpusTags packet')
    if volume.audio_count == 0 or volume.eos_granule is None:
        raise OggError('recording contains no complete Opus audio')
    if pos != length:
        raise OggError('bytes remain after the EOS page')

    volume.bounds.append(cum_samples)
    volume.run_start.append(len(volume.run_off))
    return volume


def _lacing_segments(packet_length):
    """Lacing segment lengths for one complete packet (Ogg segment rules)."""
    segments = []
    while packet_length >= 255:
        segments.append(255)
        packet_length -= 255
    segments.append(packet_length)
    return segments


class _ClipWriter:
    """Streams one output Ogg Opus clip to disk with exact clip timestamps."""

    def __init__(self, path, serial, head, clip_pre_skip):
        self.fh = open(path, 'wb')
        self.serial = serial
        self.sequence = 0
        self.lacing = []
        self.payload = bytearray()
        self.clip_samples = 0
        try:
            clip_head = bytearray(head)
            struct.pack_into('<H', clip_head, 10, clip_pre_skip)
            clip_head = bytes(clip_head)
            self._write_page(BOS, 0, _lacing_segments(len(clip_head)), clip_head)
        except BaseException:
            self.fh.close()
            raise

    def _write_page(self, flags, granule, lacing, payload):
        page = bytearray(HEADER.pack(b'OggS', 0, flags, granule, self.serial,
                                     self.sequence, 0, len(lacing)))
        page.extend(lacing)
        page.extend(payload)
        struct.pack_into('<I', page, 22, checksum(page))
        self.fh.write(page)
        self.sequence = (self.sequence + 1) & 0xFFFFFFFF

    def write_tags(self, tags):
        segments = _lacing_segments(len(tags))
        cursor = 0
        first_page = True
        while segments:
            chunk = segments[:255]
            segments = segments[255:]
            chunk_payload = sum(chunk)
            payload = tags[cursor:cursor + chunk_payload]
            cursor += chunk_payload
            continues = bool(segments)
            if first_page:
                flags = 0
                first_page = False
            else:
                flags = CONTINUED
            # A page that only carries a not-yet-completed header packet has
            # no granule; the page completing OpusTags carries granule zero.
            self._write_page(flags, -1 if continues else 0, chunk, payload)

    def add_audio_packet(self, packet, duration):
        segments = _lacing_segments(len(packet))
        if len(self.lacing) + len(segments) > 255:
            self._flush_page(False, self.clip_samples)
        self.lacing.extend(segments)
        self.payload.extend(packet)
        self.clip_samples += duration

    def finish(self, eos_granule):
        self._flush_page(True, eos_granule)
        self.fh.close()

    def close(self):
        if not self.fh.closed:
            self.fh.close()

    def _flush_page(self, eos, granule):
        self._write_page(EOS if eos else 0, granule, self.lacing, bytes(self.payload))
        self.lacing = []
        self.payload = bytearray()


def _read_indexed_packet(volume, reader, packet_index):
    """Read one validated packet's runs back and confirm the validated CRC."""
    parts = []
    first_run = volume.run_start[packet_index]
    last_run = volume.run_start[packet_index + 1]
    for run_index in range(first_run, last_run):
        parts.append(reader.exact(volume.run_off[run_index], volume.run_len[run_index]))
    packet = b''.join(parts)
    if (zlib.crc32(packet) & UINT32_MAX) != volume.crcs[packet_index]:
        raise OggError('read-back packet bytes disagree with the validated recording')
    return packet


def _validate_windows(windows):
    if not isinstance(windows, (list, tuple)) or not (1 <= len(windows) <= CLIP_WINDOW_LIMIT):
        raise OggError('windows must contain between 1 and 8 intervals')
    normalized = []
    for window in windows:
        if not isinstance(window, (list, tuple)) or len(window) != 2:
            raise OggError('each window must be an integer [start, end) pair')
        start, end = window
        if isinstance(start, bool) or isinstance(end, bool):
            raise OggError('window endpoints must be integers')
        if not isinstance(start, int) or not isinstance(end, int):
            raise OggError('window endpoints must be integers')
        if start < 0 or end <= start:
            raise OggError('window must satisfy 0 <= start < end')
        normalized.append((start, end))
    return normalized


def _prepare_destination(destination):
    if isinstance(destination, os.PathLike):
        destination = os.fspath(destination)
    if not isinstance(destination, str) or not destination:
        raise OggError('destination must be a directory path')
    if os.path.lexists(destination):
        raise OggError('destination already exists and must not be overwritten')
    parent = os.path.dirname(destination) or '.'
    if not os.path.isdir(parent):
        raise OggError('destination parent directory does not exist')
    return destination, parent


def _verify_rendered_clip(path, expected_pre_skip, expected_eos):
    """Lightweight contract/timing gate for a clip this module just wrote.

    Pages were checksummed while writing, so CRCs are not recomputed here;
    the stream is re-parsed to confirm framing, header values and granule
    rules, and that the clip carries exactly the planned pre-skip/EOS pair.
    No per-packet index is retained, keeping the gate's memory bounded.
    """
    size = os.path.getsize(path)
    handle = open(path, 'rb')

    def file_read_at(offset, read_size):
        handle.seek(offset)
        return handle.read(read_size)

    try:
        reader = _ArchiveReader(file_read_at)
        pos = 0
        sequence_next = 0
        serial = None
        completed_packets = 0
        pending = bytearray()
        cum_samples = 0
        last_packet_duration = None
        observed_pre_skip = None
        observed_eos = None

        while pos < size:
            raw = reader.exact(pos, HEADER.size)
            magic, version, flags, granule, sid, sequence, _crc, segment_count = HEADER.unpack(raw)
            if magic != b'OggS' or version != 0 or flags & ~7 or granule < -1:
                raise OggError('rendered clip has an invalid Ogg page header')
            lacing = reader.exact(pos + HEADER.size, segment_count)
            payload_length = sum(lacing)
            payload = reader.exact(pos + HEADER.size + segment_count, payload_length)
            pos += HEADER.size + segment_count + payload_length

            if serial is None:
                if not (flags & BOS):
                    raise OggError('rendered clip must start with BOS')
                serial = sid
            elif (flags & BOS) or sid != serial:
                raise OggError('rendered clip must be a single logical stream')
            if sequence != sequence_next:
                raise OggError('rendered clip has a sequence mismatch')
            sequence_next = (sequence_next + 1) & 0xFFFFFFFF

            if bool(flags & CONTINUED) != bool(pending):
                raise OggError('rendered clip has a continuation mismatch')

            cursor = 0
            completions = 0
            last_audio_end = None
            for segment_length in lacing:
                pending.extend(payload[cursor:cursor + segment_length])
                cursor += segment_length
                if segment_length == 255:
                    continue
                packet = bytes(pending)
                pending = bytearray()
                completions += 1
                if completed_packets == 0:
                    observed_pre_skip = _parse_opus_head(packet)
                    if observed_pre_skip != expected_pre_skip:
                        raise OggError('rendered clip pre-skip does not match its plan')
                elif completed_packets == 1:
                    _parse_opus_tags(packet)
                else:
                    if len(packet) > OPUS_AUDIO_PACKET_LIMIT:
                        raise OggError('rendered clip contains an oversized audio packet')
                    duration = _opus_packet_duration(packet)
                    cum_samples += duration
                    last_packet_duration = duration
                    last_audio_end = cum_samples
                completed_packets += 1

            if flags & EOS and pending:
                raise OggError('rendered clip ends with a partial packet')

            if completions == 0:
                if granule != -1:
                    raise OggError('rendered clip page without a packet needs granule -1')
            elif last_audio_end is not None:
                if flags & EOS:
                    if granule < 0 or last_packet_duration is None:
                        raise OggError('rendered clip has an invalid EOS granule')
                    trim = cum_samples - granule
                    if trim < 0 or trim > last_packet_duration:
                        raise OggError('rendered clip EOS trims beyond its last packet')
                    if granule < observed_pre_skip:
                        raise OggError('rendered clip EOS precedes its pre-skip')
                    observed_eos = granule
                elif granule != last_audio_end:
                    raise OggError('rendered clip granule contradicts its packet durations')
            elif granule != 0:
                raise OggError('rendered clip header page granule must be zero')

            if flags & EOS:
                break

        if observed_eos != expected_eos:
            raise OggError('rendered clip EOS granule does not match its plan')
        if pos != size or completed_packets < 3:
            raise OggError('rendered clip is incomplete')
    finally:
        handle.close()


def clip_opus(read_at, length, windows, destination):
    """Cut 1..8 sample-accurate Opus listening clips from one Ogg Opus volume.

    The whole source recording is validated first.  All clips are rendered
    into a private staging directory and individually re-checked; the
    destination directory appears atomically only after every clip passes.
    Any failure raises :class:`OggError` and leaves no destination behind.
    """
    staging = None
    writers = []
    try:
        windows = _validate_windows(windows)
        destination, parent = _prepare_destination(destination)
        reader = _ArchiveReader(read_at)

        # Pass 1: validate every page/header/packet/timestamp and build the index.
        volume = _scan_opus_volume(reader, length)
        audible_end = volume.eos_granule - volume.pre_skip
        if audible_end <= 0:
            raise OggError('recording has no audible samples')

        # Map every window to a contiguous run of complete source audio
        # packets and to the exact pre-skip/EOS timestamps the clip carries.
        plans = []
        needed = bytearray(volume.audio_count)
        for start, end in windows:
            target_start = volume.pre_skip + start
            target_end = volume.pre_skip + end
            if end > audible_end:
                raise OggError('window lies outside the recording audible range')

            # Packet containing the interval's last sample (target_end - 1):
            # the last packet whose decoded start is strictly below target_end.
            end_packet = bisect_left(volume.bounds, target_end) - 1

            # Carry at least 3840 decoded samples of pre-roll before the interval;
            # when the source has less history, begin at its first audio packet.
            back = target_start - OPUS_PREROLL_SAMPLES
            if back <= 0:
                start_packet = 0
            else:
                start_packet = bisect_right(volume.bounds, back) - 1

            if (start_packet < 0 or end_packet < start_packet
                    or end_packet >= volume.audio_count):
                raise OggError('window cannot be mapped onto the recording packets')

            clip_pre_skip = target_start - volume.bounds[start_packet]
            clip_eos_granule = target_end - volume.bounds[start_packet]
            plans.append((start_packet, end_packet, clip_pre_skip, clip_eos_granule))
            for packet_index in range(start_packet, end_packet + 1):
                needed[packet_index] = 1

        staging = tempfile.mkdtemp(prefix='.' + os.path.basename(destination) + '.clip-',
                                   dir=parent)
        output_paths = []
        for index, (_start, _end, clip_pre_skip, _eos) in enumerate(plans):
            path = os.path.join(staging, f'{index + 1}.ogg')
            writer = _ClipWriter(path, volume.serial, volume.head, clip_pre_skip)
            writer.write_tags(volume.tags)
            writers.append(writer)
            output_paths.append(path)

        # Pass 2: read each union packet exactly once, confirm it against the
        # pass-1 CRC, and fan the same byte-identical packet into every clip
        # whose selection includes it (overlapping windows share packets).
        for packet_index in range(volume.audio_count):
            if not needed[packet_index]:
                continue
            packet = _read_indexed_packet(volume, reader, packet_index)
            duration = volume.bounds[packet_index + 1] - volume.bounds[packet_index]
            for clip_index, (start_packet, end_packet, _pp, _eos) in enumerate(plans):
                if start_packet <= packet_index <= end_packet:
                    writers[clip_index].add_audio_packet(packet, duration)

        for clip_index, (_s, _e, _pp, clip_eos) in enumerate(plans):
            writers[clip_index].finish(clip_eos)
        writers = []

        # Every rendered segment must independently satisfy the Opus contract
        # and carry exactly the requested audible interval.
        for path, plan in zip(output_paths, plans):
            _verify_rendered_clip(path, plan[2], plan[3])

        os.rename(staging, destination)
        staging = None
        return [os.path.join(destination, f'{index + 1}.ogg')
                for index in range(len(plans))]
    except OggError:
        for writer in writers:
            writer.close()
        if staging is not None:
            shutil.rmtree(staging, ignore_errors=True)
        raise
    except Exception as error:
        for writer in writers:
            writer.close()
        if staging is not None:
            shutil.rmtree(staging, ignore_errors=True)
        raise OggError('clip_opus failed while assembling clips') from error


# ---------------------------------------------------------------------------
# Ogg disk inbox (ogg.open_inbox)
#
# A durable directory-based exchange between one recorder process (which
# appends raw Ogg pages under a global commit index) and one transcription
# process (which peeks and acknowledges reassembled packets).  The committed
# state file is the single commit point: packet payload files are written
# before it is atomically replaced, and acknowledged payload files are removed
# afterwards, so the directory never retains acknowledged history and its
# regular-file footprint stays bounded by the unacknowledged backlog.
# ---------------------------------------------------------------------------

INBOX_MAGIC = b'OGIB'
INBOX_VERSION = 1
INBOX_STATE_NAME = 'state.bin'
INBOX_LOCK_NAME = 'inbox.lock'
INBOX_PACKETS_DIR = 'packets'
INBOX_STREAM_LIMIT = 2
INBOX_PAGE_LIMIT = 4096
_INBOX_STATE_HEADER = struct.Struct('<QQQqq')
_INBOX_STREAM_HEADER = struct.Struct('<IIBI')
_INBOX_DELIVERY_HEADER = struct.Struct('<QIIqII')


@dataclass(frozen=True)
class _DeliveryRecord:
    delivery: int
    serial: int
    page: int
    granule: int  # -1 means "no time stamp" (Packet.granule is None)
    length: int
    crc: int


@dataclass
class _InboxState:
    next_index: int = 0          # global append index expected next
    next_delivery: int = 0       # delivery number assigned to the next packet
    next_ack: int = 0            # delivery number of the earliest unacked packet
    last_ack: int = -1           # most recent successfully acked delivery
    last_index: int = -1         # most recent successfully committed append index
    last_page: bytes | None = None
    streams: dict = field(default_factory=dict)  # serial -> LogicalStream
    deliveries: list = field(default_factory=list)  # active, completion ordered


class _StateCursor:
    """Little-endian bounded reader for the inbox state file."""

    __slots__ = ('data', 'pos')

    def __init__(self, data):
        self.data = data
        self.pos = 0

    def take(self, size):
        if size < 0 or self.pos + size > len(self.data):
            raise OggError('corrupt inbox state file')
        chunk = self.data[self.pos:self.pos + size]
        self.pos += size
        return chunk

    def u8(self):
        return self.take(1)[0]

    def u16(self):
        return struct.unpack('<H', self.take(2))[0]

    def u32(self):
        return struct.unpack('<I', self.take(4))[0]

    def u64(self):
        return struct.unpack('<Q', self.take(8))[0]

    def i64(self):
        return struct.unpack('<q', self.take(8))[0]


def _encode_inbox_state(state):
    out = bytearray()
    out += INBOX_MAGIC
    out.append(INBOX_VERSION)
    out.append(0)  # flags
    out += _INBOX_STATE_HEADER.pack(state.next_index, state.next_delivery,
                                    state.next_ack, state.last_ack,
                                    state.last_index)
    last_page = state.last_page or b''
    out += struct.pack('<I', len(last_page))
    out += last_page
    out += struct.pack('<H', len(state.streams))
    for serial, stream in state.streams.items():
        pending = bytes(stream.pending)
        out += _INBOX_STREAM_HEADER.pack(serial, stream.sequence,
                                         1 if stream.ended else 0, len(pending))
        out += pending
    out += struct.pack('<I', len(state.deliveries))
    for record in state.deliveries:
        out += _INBOX_DELIVERY_HEADER.pack(record.delivery, record.serial,
                                           record.page, record.granule,
                                           record.length, record.crc)
    return bytes(out)


def _decode_inbox_state(data):
    if len(data) < 6 or data[:4] != INBOX_MAGIC:
        raise OggError('invalid inbox state file magic')
    cursor = _StateCursor(data)
    cursor.take(4)
    version = cursor.u8()
    flags = cursor.u8()
    if version != INBOX_VERSION or flags != 0:
        raise OggError('unsupported inbox state version')
    next_index, next_delivery, next_ack, last_ack, last_index = _INBOX_STATE_HEADER.unpack(
        cursor.take(_INBOX_STATE_HEADER.size))
    last_page_len = cursor.u32()
    if last_page_len > INBOX_PAGE_LIMIT * HEADER.size + 255 + (255 * 255):
        raise OggError('corrupt inbox state: last page too large')
    last_page = cursor.take(last_page_len) if last_page_len else None
    stream_count = cursor.u16()
    if stream_count > INBOX_STREAM_LIMIT:
        raise OggError('corrupt inbox state: too many streams')
    streams = {}
    for _ in range(stream_count):
        serial, sequence, ended, pending_len = _INBOX_STREAM_HEADER.unpack(
            cursor.take(_INBOX_STREAM_HEADER.size))
        pending = cursor.take(pending_len)
        streams[serial] = LogicalStream(sequence=sequence, ended=bool(ended),
                                        pending=bytearray(pending))
    delivery_count = cursor.u32()
    deliveries = []
    for _ in range(delivery_count):
        delivery, serial, page, granule, length, crc = _INBOX_DELIVERY_HEADER.unpack(
            cursor.take(_INBOX_DELIVERY_HEADER.size))
        deliveries.append(_DeliveryRecord(delivery, serial, page, granule, length, crc))
    if cursor.pos != len(data):
        raise OggError('trailing bytes in inbox state file')
    state = _InboxState(next_index=next_index, next_delivery=next_delivery,
                        next_ack=next_ack, last_ack=last_ack,
                        last_index=last_index, last_page=last_page,
                        streams=streams, deliveries=deliveries)
    if deliveries and deliveries[0].delivery != next_ack:
        raise OggError('corrupt inbox state: ack cursor mismatch')
    return state


def _load_inbox_state(directory):
    path = os.path.join(directory, INBOX_STATE_NAME)
    try:
        with open(path, 'rb') as handle:
            data = handle.read()
    except FileNotFoundError:
        return _InboxState()
    except OSError as error:
        raise OggError('cannot read inbox state') from error
    return _decode_inbox_state(data)


def _fsync_directory(directory):
    flags = os.O_RDONLY
    if hasattr(os, 'O_DIRECTORY'):
        flags |= os.O_DIRECTORY
    descriptor = os.open(directory, flags)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _atomic_write(path, data):
    """Durably replace ``path`` with ``data`` via a same-directory temp file."""
    directory = os.path.dirname(path) or '.'
    descriptor, temporary = tempfile.mkstemp(prefix='.' + os.path.basename(path) + '.',
                                              suffix='.tmp', dir=directory)
    try:
        with os.fdopen(descriptor, 'wb') as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        _fsync_directory(directory)
    except BaseException:
        try:
            os.unlink(temporary)
        except OSError:
            pass
        raise


def _packet_path(directory, delivery):
    return os.path.join(directory, INBOX_PACKETS_DIR, f'd-{delivery}.pkt')


def _sweep_temporary_files(directory):
    """Remove leftover atomic-write temp files (a crashed writer leaves these)."""
    for base in (directory, os.path.join(directory, INBOX_PACKETS_DIR)):
        try:
            names = os.listdir(base)
        except FileNotFoundError:
            continue
        for name in names:
            if name.endswith('.tmp'):
                try:
                    os.unlink(os.path.join(base, name))
                except FileNotFoundError:
                    pass


def _garbage_collect_packets(directory, state):
    """Delete packet payload files no longer referenced by committed state.

    Acknowledged packets are removed from the active state before their file
    is unlinked; orphans from a crash between the state commit and the unlink
    (or between a packet write and the state commit) are reclaimed here.
    """
    packets_directory = os.path.join(directory, INBOX_PACKETS_DIR)
    try:
        names = os.listdir(packets_directory)
    except FileNotFoundError:
        return
    live = {record.delivery for record in state.deliveries}
    for name in names:
        if not (name.startswith('d-') and name.endswith('.pkt')):
            continue
        number = name[2:-4]
        if not number.isdigit() or int(number) in live:
            continue
        try:
            os.unlink(os.path.join(packets_directory, name))
        except FileNotFoundError:
            pass


def _parse_single_page(page):
    """Validate one exactly-sized raw Ogg page using the ``packets`` rules."""
    if len(page) < HEADER.size:
        raise OggError('truncated Ogg page header')
    raw_header = page[:HEADER.size]
    magic, version, flags, granule, serial, sequence, expected_crc, segment_count = \
        HEADER.unpack(raw_header)
    if magic != b'OggS' or version != 0 or flags & ~7 or granule < -1:
        raise OggError('invalid Ogg page header')
    lacing_start = HEADER.size
    lacing = page[lacing_start:lacing_start + segment_count]
    if len(lacing) != segment_count:
        raise OggError('truncated Ogg lacing table')
    payload_length = sum(lacing)
    payload_start = lacing_start + segment_count
    payload_end = payload_start + payload_length
    payload = page[payload_start:payload_end]
    if len(payload) != payload_length:
        raise OggError('truncated Ogg page payload')
    if len(page) != payload_end:
        raise OggError('append accepts exactly one complete Ogg page')
    if checksum(raw_header[:22] + b'\0' * 4 + raw_header[26:] + lacing + payload) != expected_crc:
        raise OggError('Ogg page checksum mismatch')
    return flags, granule, serial, sequence, lacing, payload


class Inbox:
    """A durable multi-process Ogg page receiving box.

    Instances are bound to one directory and one role usage pattern; every
    operation reloads the committed state from disk and takes an advisory
    file lock, so a long-lived transcriber instance observes pages committed
    by a recorder process that exited and restarted.
    """

    def __init__(self, directory, lock_fd):
        self.directory = directory
        self._lock_fd = lock_fd
        self._thread_lock = threading.RLock()
        self._closed = False

    @contextmanager
    def _locked(self):
        if self._closed:
            raise OggError('inbox instance is closed')
        with self._thread_lock:
            if self._closed:
                raise OggError('inbox instance is closed')
            try:
                fcntl.flock(self._lock_fd, fcntl.LOCK_EX)
            except OSError as error:
                raise OggError('could not lock the inbox directory') from error
            try:
                yield
            finally:
                try:
                    fcntl.flock(self._lock_fd, fcntl.LOCK_UN)
                except OSError:
                    pass

    def _recover_on_open(self):
        with self._locked():
            state = _load_inbox_state(self.directory)
            _sweep_temporary_files(self.directory)
            _garbage_collect_packets(self.directory, state)

    def append(self, index, page):
        """Commit exactly one raw Ogg page under the recorder's global index.

        ``index`` must be the next contiguous commit index, or the most recent
        successful index together with the exact original page bytes (an
        idempotent retry).  Any validation or ordering failure rejects the
        whole call without advancing the commit cursor.
        """
        try:
            if isinstance(index, bool) or not isinstance(index, int) or index < 0:
                raise OggError('append index must be a non-negative integer')
            if not isinstance(page, (bytes, bytearray, memoryview)):
                raise OggError('append page must be a bytes object')
            page = bytes(page)
            with self._locked():
                state = _load_inbox_state(self.directory)
                _sweep_temporary_files(self.directory)
                _garbage_collect_packets(self.directory, state)

                # Idempotent retry of the most recent successful submission.
                if (index == state.last_index and state.last_page is not None
                        and page == state.last_page):
                    return None

                if index != state.next_index:
                    if index == state.last_index:
                        raise OggError('retry of the last append must use its original bytes')
                    raise OggError('append index is a gap or is too old')
                if state.next_index >= INBOX_PAGE_LIMIT:
                    raise OggError('inbox has reached its 4096-page limit')

                flags, granule, serial, sequence, lacing, payload = _parse_single_page(page)

                stream = state.streams.get(serial)
                if stream is None:
                    if not (flags & BOS) or sequence != 0:
                        raise OggError('a new stream must start with a BOS page numbered 0')
                    if len(state.streams) >= INBOX_STREAM_LIMIT:
                        raise OggError('an inbox holds at most two distinct stream serials')
                    stream = LogicalStream()
                    state.streams[serial] = stream
                elif flags & BOS:
                    raise OggError('BOS page for a stream serial already in the inbox')

                # Same per-page sequence/continuation/segment/packet-cap rules
                # as ogg.packets; consume mutates only the in-memory state,
                # which is discarded entirely if this call fails.
                completed = stream.consume(flags, sequence, lacing, payload)
                if not completed and granule != -1:
                    raise OggError('granule without a complete packet')

                new_items = []
                for position, packet_bytes in enumerate(completed):
                    packet_granule = (granule
                                      if position == len(completed) - 1 and granule >= 0
                                      else -1)
                    delivery = state.next_delivery + len(new_items)
                    record = _DeliveryRecord(
                        delivery=delivery, serial=serial, page=sequence,
                        granule=packet_granule, length=len(packet_bytes),
                        crc=zlib.crc32(packet_bytes) & UINT32_MAX)
                    new_items.append((record, packet_bytes))

                # Payload files are durable and named by their delivery id
                # before the state commit that publishes the delivery records.
                for record, packet_bytes in new_items:
                    _atomic_write(_packet_path(self.directory, record.delivery), packet_bytes)

                state.next_index = index + 1
                state.last_index = index
                state.last_page = page
                state.deliveries.extend(record for record, _packet in new_items)
                state.next_delivery += len(new_items)
                _atomic_write(os.path.join(self.directory, INBOX_STATE_NAME),
                              _encode_inbox_state(state))
            return None
        except OggError:
            raise
        except OSError as error:
            raise OggError('inbox append failed while persisting the page') from error

    def peek(self):
        """Return ``(delivery, Packet)`` for the earliest unacked packet.

        Returns ``None`` when no complete packet is waiting.  Repeated calls
        return the same packet until it is acknowledged.  State is read from
        disk on every call, so commits from other processes are visible.
        """
        try:
            with self._locked():
                state = _load_inbox_state(self.directory)
                _sweep_temporary_files(self.directory)
                _garbage_collect_packets(self.directory, state)
                if not state.deliveries:
                    return None
                record = state.deliveries[0]
                try:
                    with open(_packet_path(self.directory, record.delivery), 'rb') as handle:
                        data = handle.read()
                except OSError as error:
                    raise OggError('an inbox packet payload is unreadable') from error
                if (len(data) != record.length
                        or (zlib.crc32(data) & UINT32_MAX) != record.crc):
                    raise OggError('an inbox packet failed its integrity check')
                granule = None if record.granule < 0 else record.granule
                packet = Packet(serial=record.serial, page=record.page,
                                data=data, granule=granule)
                return record.delivery, packet
        except OggError:
            raise
        except OSError as error:
            raise OggError('inbox peek failed while reading state') from error

    def ack(self, delivery):
        """Acknowledge the earliest unacked delivery.

        The most recent successful acknowledgement may be retried with its
        original delivery number; every other acknowledgement is rejected.
        """
        try:
            if isinstance(delivery, bool) or not isinstance(delivery, int) or delivery < 0:
                raise OggError('ack delivery must be a non-negative integer')
            with self._locked():
                state = _load_inbox_state(self.directory)
                _sweep_temporary_files(self.directory)
                if delivery == state.next_ack:
                    if (not state.deliveries
                            or state.deliveries[0].delivery != delivery):
                        raise OggError('ack does not match the earliest unconfirmed packet')
                    state.deliveries.pop(0)
                    state.next_ack += 1
                    state.last_ack = delivery
                    # The state replacement is the acknowledgement commit; the
                    # payload file is reclaimed immediately afterwards.
                    _atomic_write(os.path.join(self.directory, INBOX_STATE_NAME),
                                  _encode_inbox_state(state))
                    _garbage_collect_packets(self.directory, state)
                    return None
                if delivery == state.last_ack:
                    # Lost-result retry of the last successful acknowledgement:
                    # make sure its payload is reclaimed and report success.
                    _garbage_collect_packets(self.directory, state)
                    return None
                raise OggError('ack only confirms the earliest unconfirmed delivery')
        except OggError:
            raise
        except OSError as error:
            raise OggError('inbox ack failed while persisting the acknowledgement') from error

    def close(self):
        """Release this instance's resources.  Committed work needs no close."""
        with self._thread_lock:
            if self._closed:
                return
            self._closed = True
            try:
                os.close(self._lock_fd)
            except OSError:
                pass

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        self.close()
        return False


def open_inbox(directory):
    """Open (or reopen) the durable Ogg page inbox rooted at ``directory``.

    The directory is prepared by the caller and is empty on first use; all
    inbox data lives beneath it and survives process exit.  One recorder and
    one transcriber may each keep their own instance open on the same machine.
    Every open, read or commit failure is reported as :class:`OggError`.
    """
    if isinstance(directory, os.PathLike):
        directory = os.fspath(directory)
    if not isinstance(directory, str) or not directory:
        raise OggError('open_inbox requires a directory path')
    directory = os.path.abspath(directory)
    try:
        os.makedirs(directory, exist_ok=True)
        os.makedirs(os.path.join(directory, INBOX_PACKETS_DIR), exist_ok=True)
        lock_fd = os.open(os.path.join(directory, INBOX_LOCK_NAME),
                          os.O_RDWR | os.O_CREAT, 0o644)
    except OSError as error:
        raise OggError('could not open the inbox directory') from error
    inbox = Inbox(directory, lock_fd)
    try:
        inbox._recover_on_open()
    except BaseException:
        try:
            os.close(lock_fd)
        except OSError:
            pass
        raise
    return inbox


# ---------------------------------------------------------------------------
# Bidirectional Ogg Opus stereo muxing / channel extraction
#
# A muxed file is one Ogg logical stream whose OpusHead uses mapping family
# 255, two uncoupled Opus streams and the mapping table [0, 1].  Each Ogg
# audio packet contains the first stream's Opus packet in RFC 6716 Appendix B
# self-delimiting form followed by the second stream's regular packet.
# ---------------------------------------------------------------------------

MUX_MONO_VOLUME_LIMIT = 32 << 20
MUX_MONO_PAGE_LIMIT = 4096
MULTI_VOLUME_LIMIT = 96 << 20
MULTI_PAGE_LIMIT = 65540
MUX_PACKET_SAMPLES_MIN = 120
MUX_PACKET_SAMPLES_MAX = 5760
MUX_PACKET_COUNT_MAX = 65535
MULTISTREAM_HEAD_SIZE = 23
_OGG_PACKET_REASSEMBLY_LIMIT = OPUS_TAGS_LIMIT


@dataclass(frozen=True)
class _OpusFrameInfo:
    prefix: int          # TOC byte with the two code bits cleared
    duration: int        # decoded 48 kHz samples for this frame
    length: int          # compressed frame bytes
    start: int           # absolute offset in the parsed packet
    end: int


@dataclass(frozen=True)
class _OpusPacketInfo:
    prefix: int
    duration: int
    frames: tuple
    consumed: int
    extra_start: int | None = None
    extra_length: int | None = None


@dataclass(frozen=True)
class _OggFileEvent:
    packet: bytes
    granule: int | None
    page_granule: int
    eos_page: bool
    last_on_page: bool


def _path_text(path):
    if isinstance(path, os.PathLike):
        path = os.fspath(path)
    if isinstance(path, bytes):
        return path
    if not isinstance(path, str) or not path:
        raise OggError('path must be a non-empty local file path')
    return path


def _destination_path(path):
    path = _path_text(path)
    try:
        if os.path.lexists(path):
            raise OggError('destination already exists and must not be overwritten')
        parent = os.path.dirname(path) or '.'
        if not os.path.isdir(parent):
            raise OggError('destination parent directory does not exist')
    except OSError as error:
        raise OggError('cannot inspect destination path') from error
    return path


def _file_size(path):
    try:
        return os.path.getsize(path)
    except OSError as error:
        raise OggError('cannot read input file metadata') from error


def _read_opus_length(buffer, pos):
    """Read the RFC 6716 3.2.1 one/two-byte frame length."""
    if pos >= len(buffer):
        raise OggError('truncated Opus frame length')
    first = buffer[pos]
    pos += 1
    if first < 252:
        return first, pos
    if pos >= len(buffer):
        raise OggError('truncated two-byte Opus frame length')
    second = buffer[pos]
    pos += 1
    length = second * 4 + first
    if length > 1275:
        raise OggError('Opus frame length exceeds 1275 bytes')
    return length, pos


def _encoded_length_size(length):
    return 1 if length < 252 else 2


def _encode_opus_length(length):
    if length < 252:
        return bytes((length,))
    first = 252 + (length & 0x03)
    second = (length - first) >> 2
    return bytes((first, second))


def _parse_opus_padding(buffer, pos):
    """Parse the chained Opus padding-length encoding in code-3 packets."""
    padded_bytes = 0
    header_bytes = 0
    while True:
        if pos >= len(buffer):
            raise OggError('truncated Opus padding length')
        value = buffer[pos]
        pos += 1
        header_bytes += 1
        if value == 255:
            padded_bytes += 254
            continue
        padded_bytes += value
        break
    return padded_bytes, header_bytes, pos


def _parse_normal_opus(packet):
    """Validate a regular (non-self-delimiting) RFC 6716 Opus packet."""
    if not isinstance(packet, (bytes, bytearray, memoryview)) or len(packet) < 1:
        raise OggError('empty Opus audio packet')
    packet = bytes(packet)
    size = len(packet)
    toc = packet[0]
    config = toc >> 3
    prefix = toc & 0xFC
    frame_samples = _OPUS_FRAME_SAMPLES[config]
    code = toc & 0x03
    frames = []

    def add_frame(start, end):
        if start < 0 or end < start or end > size:
            raise OggError('Opus frame extends outside its packet')
        length = end - start
        if length > 1275:
            raise OggError('Opus frame exceeds the 1275-byte repacketization limit')
        frames.append(_OpusFrameInfo(prefix, frame_samples, length, start, end))

    if code == 0:
        if size - 1 > 1275:
            raise OggError('Opus frame exceeds the 1275-byte repacketization limit')
        add_frame(1, size)

    elif code == 1:
        payload_size = size - 1
        if payload_size & 1:
            raise OggError('code-1 Opus packet has an odd payload length')
        frame_length = payload_size // 2
        if frame_length > 1275:
            raise OggError('Opus frame exceeds the 1275-byte repacketization limit')
        add_frame(1, 1 + frame_length)
        add_frame(1 + frame_length, size)

    elif code == 2:
        first_length, pos = _read_opus_length(packet, 1)
        if first_length > size - pos:
            raise OggError('code-2 Opus first frame length is too large')
        first_end = pos + first_length
        add_frame(pos, first_end)
        second_length = size - first_end
        if second_length > 1275:
            raise OggError('Opus frame exceeds the 1275-byte repacketization limit')
        add_frame(first_end, size)

    else:
        if size < 2:
            raise OggError('truncated code-3 Opus packet')
        count_byte = packet[1]
        frame_count = count_byte & 0x3F
        padding_flag = bool(count_byte & 0x40)
        vbr = bool(count_byte & 0x80)
        if frame_count == 0:
            raise OggError('code-3 Opus packet declares zero frames')
        if frame_samples * frame_count > MUX_PACKET_SAMPLES_MAX:
            raise OggError('Opus packet duration exceeds 120 ms')

        pos = 2
        padding_bytes = 0
        padding_header = 0
        if padding_flag:
            padding_bytes, padding_header, pos = _parse_opus_padding(packet, pos)
            if padding_header + padding_bytes > size - 2:
                raise OggError('Opus padding exceeds its packet')
        frame_data_end = size - padding_bytes
        if frame_data_end < pos:
            raise OggError('truncated code-3 Opus frame data')

        if not vbr:
            remaining = frame_data_end - pos
            if remaining < 0 or remaining % frame_count:
                raise OggError('CBR code-3 Opus frame lengths do not divide the payload')
            frame_length = remaining // frame_count
            if frame_length > 1275:
                raise OggError('Opus frame exceeds the 1275-byte repacketization limit')
            for index in range(frame_count):
                start = pos + index * frame_length
                end = start + frame_length
                if end > frame_data_end:
                    raise OggError('truncated CBR code-3 Opus frame')
                add_frame(start, end)
            if pos + frame_count * frame_length != frame_data_end:
                raise OggError('CBR code-3 Opus packet has trailing frame bytes')
        else:
            signaled_lengths = []
            for _ in range(frame_count - 1):
                length, pos = _read_opus_length(packet, pos)
                if pos > frame_data_end:
                    raise OggError('code-3 VBR length field runs into Opus padding')
                signaled_lengths.append(length)
            cursor = pos
            for length in signaled_lengths:
                end = cursor + length
                if end > frame_data_end:
                    raise OggError('code-3 VBR frame exceeds its packet payload')
                add_frame(cursor, end)
                cursor = end
            last_length = frame_data_end - cursor
            if last_length < 0 or last_length > 1275:
                raise OggError('Opus last frame has an invalid implicit length')
            add_frame(cursor, frame_data_end)

    duration = sum(frame.duration for frame in frames)
    if duration > MUX_PACKET_SAMPLES_MAX:
        raise OggError('Opus packet duration exceeds 120 ms')
    return _OpusPacketInfo(prefix, duration, tuple(frames), size)


def _parse_self_delimited_opus_prefix(packet):
    """Parse the Appendix B framing used for all but the last packed stream."""
    if not isinstance(packet, (bytes, bytearray, memoryview)) or len(packet) < 1:
        raise OggError('empty packed Opus subpacket')
    packet = bytes(packet)
    size = len(packet)
    toc = packet[0]
    prefix = toc & 0xFC
    frame_samples = _OPUS_FRAME_SAMPLES[toc >> 3]
    code = toc & 0x03
    frames = []
    extra_start = None
    extra_length = None

    def add_frame(start, end):
        if start < 0 or end < start or end > size:
            raise OggError('self-delimited Opus frame extends outside its packet')
        length = end - start
        if length > 1275:
            raise OggError('Opus frame exceeds the 1275-byte repacketization limit')
        frames.append(_OpusFrameInfo(prefix, frame_samples, length, start, end))

    def take_extra_length(pos):
        nonlocal extra_start, extra_length
        length, new_pos = _read_opus_length(packet, pos)
        extra_start = pos
        extra_length = new_pos - pos
        return length, new_pos

    if code == 0:
        frame_length, pos = take_extra_length(1)
        end = pos + frame_length
        if end > size:
            raise OggError('truncated self-delimited code-0 Opus frame')
        add_frame(pos, end)
        consumed = end

    elif code == 1:
        frame_length, pos = take_extra_length(1)
        end = pos + 2 * frame_length
        if end > size:
            raise OggError('truncated self-delimited code-1 Opus frames')
        add_frame(pos, pos + frame_length)
        add_frame(pos + frame_length, end)
        consumed = end

    elif code == 2:
        first_length, regular_pos = _read_opus_length(packet, 1)
        second_length, pos = take_extra_length(regular_pos)
        frame_end = pos + first_length + second_length
        if frame_end > size:
            raise OggError('truncated self-delimited code-2 Opus frames')
        first_end = pos + first_length
        add_frame(pos, first_end)
        add_frame(first_end, frame_end)
        consumed = frame_end

    else:
        if size < 2:
            raise OggError('truncated self-delimited code-3 Opus packet')
        count_byte = packet[1]
        frame_count = count_byte & 0x3F
        padding_flag = bool(count_byte & 0x40)
        vbr = bool(count_byte & 0x80)
        if frame_count == 0:
            raise OggError('self-delimited code-3 packet declares zero frames')
        if frame_samples * frame_count > MUX_PACKET_SAMPLES_MAX:
            raise OggError('Opus packet duration exceeds 120 ms')

        pos = 2
        padding_bytes = 0
        if padding_flag:
            padding_bytes, _header, pos = _parse_opus_padding(packet, pos)

        frame_lengths = []
        if vbr:
            for _ in range(frame_count - 1):
                length, pos = _read_opus_length(packet, pos)
                frame_lengths.append(length)
            last_length, pos = take_extra_length(pos)
            frame_lengths.append(last_length)
        else:
            frame_length, pos = take_extra_length(pos)
            frame_lengths = [frame_length] * frame_count

        frame_start = pos
        total_frame_bytes = sum(frame_lengths)
        consumed = frame_start + total_frame_bytes + padding_bytes
        if consumed > size:
            raise OggError('self-delimited Opus packet is truncated')
        cursor = frame_start
        for length in frame_lengths:
            end = cursor + length
            add_frame(cursor, end)
            cursor = end

    duration = sum(frame.duration for frame in frames)
    if duration > MUX_PACKET_SAMPLES_MAX:
        raise OggError('Opus packet duration exceeds 120 ms')
    if extra_start is None or extra_length is None:
        raise OggError('self-delimited Opus packet lacks its length field')
    return _OpusPacketInfo(prefix, duration, tuple(frames), consumed,
                           extra_start, extra_length)


def _parse_multistream_audio(packet):
    """Split and validate the two Opus subpackets in one family-255 Ogg packet."""
    if len(packet) < 2:
        raise OggError('empty multistream Opus audio packet')
    first = _parse_self_delimited_opus_prefix(packet)
    if first.consumed <= 0 or first.consumed >= len(packet):
        raise OggError('invalid multistream Opus packet packing boundary')
    first_normal_length = first.consumed - (first.extra_length or 0)
    if first_normal_length > OPUS_AUDIO_PACKET_LIMIT:
        raise OggError('a packed Opus subpacket exceeds 4096 bytes')

    second_bytes = packet[first.consumed:]
    second = _parse_normal_opus(second_bytes)
    if len(second_bytes) > OPUS_AUDIO_PACKET_LIMIT:
        raise OggError('a packed Opus subpacket exceeds 4096 bytes')
    if first.duration != second.duration:
        raise OggError('multistream Opus substreams have different packet durations')
    return first, second, first.consumed


def _unwrap_self_delimited(prefix_bytes, info):
    """Remove Appendix B's extra length field, yielding a regular Opus packet."""
    if info.extra_start is None or info.extra_length is None:
        raise OggError('not a self-delimited Opus subpacket')
    start = info.extra_start
    end = start + info.extra_length
    if end > len(prefix_bytes):
        raise OggError('invalid self-delimited length field location')
    return prefix_bytes[:start] + prefix_bytes[end:]


def _iter_ogg_file_packets(path, max_size, max_pages):
    """Stream CRC-checked Ogg packets from a local file with strict limits."""
    path = _path_text(path)
    if _file_size(path) > max_size:
        raise OggError('Ogg recording exceeds its supported byte limit')

    handle = open(path, 'rb')
    serial = None
    sequence_next = 0
    page_count = 0
    pending = bytearray()
    eos_seen = False
    try:
        while True:
            raw_header = handle.read(HEADER.size)
            if not raw_header:
                break
            if len(raw_header) != HEADER.size:
                raise OggError('truncated Ogg page header')

            (magic, version, flags, granule, page_serial, sequence,
             expected_crc, segment_count) = HEADER.unpack(raw_header)
            if magic != b'OggS' or version != 0 or flags & ~7 or granule < -1:
                raise OggError('invalid Ogg page header')

            page_count += 1
            if page_count > max_pages:
                raise OggError('Ogg recording exceeds its page limit')

            lacing = handle.read(segment_count)
            if len(lacing) != segment_count:
                raise OggError('truncated Ogg lacing table')
            payload_length = sum(lacing)
            payload = handle.read(payload_length)
            if len(payload) != payload_length:
                raise OggError('truncated Ogg page payload')

            actual_crc = checksum(raw_header[:22] + b'\0\0\0\0' +
                                  raw_header[26:] + lacing + payload)
            if actual_crc != expected_crc:
                raise OggError('Ogg page checksum mismatch')

            if page_count == 1:
                if not (flags & BOS):
                    raise OggError('the first Ogg page must carry BOS')
                serial = page_serial
            elif (flags & BOS) or page_serial != serial:
                raise OggError('the recording must be one Ogg logical stream')

            if sequence != sequence_next:
                raise OggError('Ogg page sequence number mismatch')
            sequence_next = (sequence_next + 1) & 0xFFFFFFFF

            if bool(flags & CONTINUED) != bool(pending):
                raise OggError('Ogg continuation flag does not match the open packet')

            completed = []
            payload_cursor = 0
            for segment_length in lacing:
                if payload_cursor + segment_length > payload_length:
                    raise OggError('Ogg lacing segment exceeds its page payload')
                chunk = payload[payload_cursor:payload_cursor + segment_length]
                payload_cursor += segment_length
                pending.extend(chunk)
                if len(pending) > _OGG_PACKET_REASSEMBLY_LIMIT:
                    raise OggError('an Ogg packet exceeds the supported header/packet size')
                if segment_length < 255:
                    completed.append(bytes(pending))
                    pending.clear()

            if payload_cursor != payload_length:
                raise OggError('Ogg payload does not match its lacing table')
            if flags & EOS and pending:
                raise OggError('EOS page ends with a partial Ogg packet')

            for index, packet in enumerate(completed):
                last_on_page = index == len(completed) - 1
                assigned_granule = (granule
                                    if last_on_page and granule >= 0 else None)
                yield _OggFileEvent(packet, assigned_granule, granule,
                                    bool(flags & EOS), last_on_page)

            if flags & EOS:
                eos_seen = True
                break

        if not eos_seen:
            raise OggError('Ogg recording has no end-of-stream page')
        trailing = handle.read(1)
        if trailing:
            raise OggError('bytes remain after the Ogg EOS page')
    finally:
        handle.close()


class _MonoTrack:
    __slots__ = ('path', 'head', 'tags', 'pre_skip', 'gain', 'input_rate',
                 'eos_granule', 'total', 'page_count', 'prefix', 'lengths',
                 'ends', 'frame_count')

    def __init__(self, path):
        self.path = path
        self.head = None
        self.tags = None
        self.pre_skip = None
        self.gain = None
        self.input_rate = None
        self.eos_granule = None
        self.total = 0
        self.page_count = 0
        self.prefix = array('B')
        self.lengths = array('H')
        self.ends = array('Q')
        self.frame_count = 0


def _load_mono_track(path):
    """Validate one family-0 mono Ogg Opus source and retain compact frame data."""
    track = _MonoTrack(path)
    stage = 0  # 0=OpusHead, 1=OpusTags, 2=audio
    cumulative = 0
    last_packet_duration = 0
    audio_packets = 0

    for event in _iter_ogg_file_packets(path, MUX_MONO_VOLUME_LIMIT,
                                         MUX_MONO_PAGE_LIMIT):
        packet = event.packet

        if stage == 0:
            if (len(packet) != 19 or packet[:8] != OPUS_HEAD_MAGIC or
                    packet[8] != 1 or packet[9] != 1 or packet[18] != 0):
                raise OggError('expected a family-0 mono OpusHead packet')
            track.pre_skip = struct.unpack_from('<H', packet, 10)[0]
            track.input_rate = struct.unpack_from('<I', packet, 12)[0]
            track.gain = struct.unpack_from('<h', packet, 16)[0]
            if event.page_granule != 0 or not event.last_on_page:
                raise OggError('OpusHead page must carry granule zero and only its packet')
            track.head = packet
            stage = 1
            continue

        if stage == 1:
            _parse_opus_tags(packet)
            if event.page_granule != 0 or not event.last_on_page:
                raise OggError('OpusTags completion page must carry granule zero')
            track.tags = packet
            stage = 2
            continue

        if len(packet) > OPUS_AUDIO_PACKET_LIMIT:
            raise OggError('a mono Opus audio packet exceeds 4096 bytes')
        parsed = _parse_normal_opus(packet)
        if any(frame.prefix & 0x04 for frame in parsed.frames):
            raise OggError('a mono family-0 source contains a stereo TOC frame')

        for frame in parsed.frames:
            track.prefix.append(frame.prefix)
            track.lengths.append(frame.length)
            cumulative += frame.duration
            track.ends.append(cumulative)
        track.frame_count = len(track.ends)
        audio_packets += 1
        last_packet_duration = parsed.duration

        if event.last_on_page:
            granule = event.page_granule
            if event.eos_page:
                if granule < 0:
                    raise OggError('invalid EOS granule position')
                trim = cumulative - granule
                if trim < 0 or trim > last_packet_duration:
                    raise OggError('EOS tail trim is outside the final Opus packet')
                if granule < track.pre_skip:
                    raise OggError('EOS granule precedes the Opus pre-skip')
                track.eos_granule = granule
            elif granule != cumulative:
                raise OggError('Ogg granule position contradicts Opus packet durations')

    if stage != 2 or audio_packets == 0 or track.eos_granule is None:
        raise OggError('mono Opus source is missing audio or an EOS timestamp')
    track.total = cumulative
    track.frame_count = len(track.ends)
    return track


class _MultiTrack:
    __slots__ = ('path', 'head', 'tags', 'pre_skip', 'gain', 'input_rate',
                 'eos_granule', 'total', 'packet_count', 'mapping')

    def __init__(self, path):
        self.path = path
        self.head = None
        self.tags = None
        self.pre_skip = None
        self.gain = None
        self.input_rate = None
        self.eos_granule = None
        self.total = 0
        self.packet_count = 0
        self.mapping = None


def _load_multistream_track(path):
    """Validate a family-255 two-uncoupled-stream file, including the unused channel."""
    track = _MultiTrack(path)
    stage = 0
    cumulative = 0
    last_packet_duration = 0

    for event in _iter_ogg_file_packets(path, MULTI_VOLUME_LIMIT,
                                         MULTI_PAGE_LIMIT):
        packet = event.packet

        if stage == 0:
            if (len(packet) != MULTISTREAM_HEAD_SIZE or
                    packet[:8] != OPUS_HEAD_MAGIC or packet[8] != 1 or
                    packet[9] != 2 or packet[18] != 255):
                raise OggError('expected a two-channel family-255 OpusHead')
            stream_count = packet[19]
            coupled_count = packet[20]
            mapping = list(packet[21:23])
            if (stream_count != 2 or coupled_count != 0 or
                    sorted(mapping) != [0, 1]):
                raise OggError('family-255 source must have two uncoupled mapped streams')
            track.pre_skip = struct.unpack_from('<H', packet, 10)[0]
            track.input_rate = struct.unpack_from('<I', packet, 12)[0]
            track.gain = struct.unpack_from('<h', packet, 16)[0]
            if event.page_granule != 0 or not event.last_on_page:
                raise OggError('OpusHead page must carry granule zero and only its packet')
            track.head = packet
            track.mapping = mapping
            stage = 1
            continue

        if stage == 1:
            _parse_opus_tags(packet)
            if event.page_granule != 0 or not event.last_on_page:
                raise OggError('OpusTags completion page must carry granule zero')
            track.tags = packet
            stage = 2
            continue

        _first, second, _boundary = _parse_multistream_audio(packet)
        duration = _first.duration
        cumulative += duration
        track.packet_count += 1
        last_packet_duration = duration

        if event.last_on_page:
            granule = event.page_granule
            if event.eos_page:
                if granule < 0:
                    raise OggError('invalid multistream EOS granule')
                trim = cumulative - granule
                if trim < 0 or trim > last_packet_duration:
                    raise OggError('multistream EOS tail trim is outside the final packet')
                if granule < track.pre_skip:
                    raise OggError('EOS granule precedes the Opus pre-skip')
                track.eos_granule = granule
            elif granule != cumulative:
                raise OggError('multistream Ogg granule contradicts packet durations')

    if stage != 2 or track.packet_count == 0 or track.eos_granule is None:
        raise OggError('multistream Opus source is missing audio or an EOS timestamp')
    track.total = cumulative
    return track


def _normal_opus_packet_size(lengths, start, count):
    """Minimum regular Opus packet size for a contiguous same-TOC frame run."""
    if count <= 0:
        raise OggError('an output Opus group must contain frames')
    if count == 1:
        return 1 + lengths[start]
    if count == 2:
        first_length = lengths[start]
        second_length = lengths[start + 1]
        if first_length == second_length:
            return 1 + 2 * first_length  # code 1
        return (1 + _encoded_length_size(first_length)
                + first_length + second_length)  # code 2
    first_length = lengths[start]
    if all(lengths[start + index] == first_length for index in range(count)):
        return 2 + count * first_length  # CBR code 3
    length_header = 2  # TOC + frame-count byte
    length_header += sum(_encoded_length_size(lengths[start + index])
                         for index in range(count - 1))
    payload_size = sum(lengths[start:start + count])
    return length_header + payload_size


def _max_side_run(track, start, packet_samples, current_time):
    """Largest frame count from ``start`` that one output subpacket may hold."""
    if start >= track.frame_count:
        return start
    prefix = track.prefix[start]
    config_end = start + 1
    while (config_end < track.frame_count and
           track.prefix[config_end] == prefix):
        config_end += 1

    duration_end = bisect_right(track.ends, current_time + packet_samples)
    upper = min(config_end, duration_end, track.frame_count)

    # At most 48 frames can fit in 120 ms at the minimum 2.5 ms frame size;
    # testing from the largest endpoint is therefore bounded and also picks
    # the farthest size-legal prefix.
    for end_count in range(upper, start, -1):
        size = _normal_opus_packet_size(track.lengths, start, end_count - start)
        if size <= OPUS_AUDIO_PACKET_LIMIT:
            return end_count
    return start


def _greedy_prefix_plan(left, right, target_left, target_right,
                        packet_samples, max_groups):
    """Greedy minimum-group partition ending at one aligned boundary."""
    plan_left = array('B')
    plan_right = array('B')
    left_index = 0
    right_index = 0

    while left_index != target_left or right_index != target_right:
        if (left_index >= left.frame_count or right_index >= right.frame_count or
                target_left > left.frame_count or target_right > right.frame_count):
            return None
        current_time = left.ends[left_index - 1] if left_index else 0

        max_left = min(_max_side_run(left, left_index, packet_samples, current_time),
                       target_left)
        max_right = min(_max_side_run(right, right_index, packet_samples, current_time),
                       target_right)
        if max_left == left_index or max_right == right_index:
            return None

        best = None
        for candidate_left in range(left_index + 1, max_left + 1):
            endpoint_time = left.ends[candidate_left - 1]
            match = bisect_left(right.ends, endpoint_time,
                                lo=right_index, hi=max_right)
            if match < max_right and right.ends[match] == endpoint_time:
                best = (candidate_left, match + 1, endpoint_time)
        if best is None:
            return None

        next_left, next_right, _endpoint = best
        plan_left.append(next_left - left_index)
        plan_right.append(next_right - right_index)
        left_index = next_left
        right_index = next_right
        if len(plan_left) > max_groups:
            return None

    return plan_left, plan_right


def _valid_final_suffix(track, start):
    """Check the final group's homogeneous TOC and repacked-size constraints."""
    if start >= track.frame_count:
        return False
    prefix = track.prefix[start]
    for index in range(start + 1, track.frame_count):
        if track.prefix[index] != prefix:
            return False
    size = _normal_opus_packet_size(track.lengths, start,
                                    track.frame_count - start)
    return size <= OPUS_AUDIO_PACKET_LIMIT


def _plan_mux_groups(left, right, packet_samples, packet_limit):
    """Find any aligned frame grouping satisfying all mux limits and EOS trim.

    The last output packet must be long enough to contain the common EOS tail
    trim.  Its start therefore lies in ``[D-packet_samples, eos_granule]``.
    There are at most 48 frame endpoints in that window because every Opus
    frame is at least 120 samples.  For each legal aligned suffix, a bounded
    greedy prefix partition supplies the preceding groups.
    """
    total = left.total
    tail_trim = total - left.eos_granule
    if tail_trim < 0 or tail_trim > packet_samples:
        raise OggError('the common EOS trim cannot fit within packet_samples')

    window_low = max(0, total - packet_samples)
    window_high = left.eos_granule
    if window_low > window_high:
        raise OggError('no final mux group can satisfy the EOS tail and packet limit')

    candidates = []
    if window_low <= 0 <= window_high and _valid_final_suffix(left, 0) and \
            _valid_final_suffix(right, 0):
        candidates.append((0, 0, 0))

    first_endpoint = bisect_left(left.ends, window_low)
    last_endpoint = bisect_right(left.ends, window_high) - 1
    for endpoint_index in range(first_endpoint, last_endpoint + 1):
        endpoint_time = left.ends[endpoint_index]
        left_start = endpoint_index + 1
        if left_start >= left.frame_count:
            continue
        right_match = bisect_left(right.ends, endpoint_time)
        if right_match >= right.frame_count or right.ends[right_match] != endpoint_time:
            continue
        right_start = right_match + 1
        if right_start >= right.frame_count:
            continue
        if not (_valid_final_suffix(left, left_start) and
                _valid_final_suffix(right, right_start)):
            continue
        candidates.append((left_start, right_start, endpoint_time))

    for target_left, target_right, _time in candidates:
        prefix = _greedy_prefix_plan(left, right, target_left, target_right,
                                    packet_samples, packet_limit - 1)
        if prefix is None:
            continue
        plan_left, plan_right = prefix
        plan_left.append(left.frame_count - target_left)
        plan_right.append(right.frame_count - target_right)
        if len(plan_left) <= packet_limit:
            return plan_left, plan_right

    raise OggError('no legal aligned mux grouping satisfies packet_limit')


def _encode_opus_padding(length):
    """Encode the chained Opus padding-length indicator for ``length`` bytes."""
    if length <= 254:
        return bytes((length,))
    escapes = length // 254
    remainder = length % 254
    if remainder == 0:
        escapes -= 1
        remainder = 254
    return b'\xff' * escapes + bytes((remainder,))


def _build_opus_packet(prefix, payloads, *, self_delimited, padding=b''):
    """Repack contiguous, same-TOC raw frames into a valid Opus packet."""
    count = len(payloads)
    lengths = [len(payload) for payload in payloads]
    if count == 0:
        raise OggError('cannot build an empty Opus subpacket')

    if count == 1:
        packet = bytearray((prefix | 0x00,))
        if self_delimited:
            packet += _encode_opus_length(lengths[0])
        packet += payloads[0]
        return bytes(packet)

    if count == 2 and lengths[0] == lengths[1]:
        packet = bytearray((prefix | 0x01,))
        if self_delimited:
            packet += _encode_opus_length(lengths[0])
        packet += payloads[0] + payloads[1]
        return bytes(packet)

    if count == 2:
        packet = bytearray((prefix | 0x02,))
        packet += _encode_opus_length(lengths[0])
        if self_delimited:
            # Appendix B adds the second frame's length before frame one.
            packet += _encode_opus_length(lengths[1])
        packet += payloads[0] + payloads[1]
        return bytes(packet)

    padding_flag = 0x40 if padding else 0
    padding_indicator = _encode_opus_padding(len(padding)) if padding else b''
    if all(length == lengths[0] for length in lengths):
        # CBR code 3: M is in bits 0..5; bit 6 is the padding flag.  The
        # padding-length indicator is in the header; the padding bytes follow
        # all frame data at the end of the packet.
        packet = bytearray((prefix | 0x03, padding_flag | (count & 0x3F)))
        packet += padding_indicator
        if self_delimited:
            packet += _encode_opus_length(lengths[0])
        packet += b''.join(payloads)
        packet += padding
        return bytes(packet)

    # VBR code 3: signal lengths for the first M-1 frames, then the last
    # frame is implicit in a regular packet or explicitly added by Appendix B.
    packet = bytearray((prefix | 0x03,
                        0x80 | padding_flag | (count & 0x3F)))
    packet += padding_indicator
    for length in lengths[:-1]:
        packet += _encode_opus_length(length)
    if self_delimited:
        packet += _encode_opus_length(lengths[-1])
    packet += b''.join(payloads)
    packet += padding
    return bytes(packet)


def _mux_opus_head(left_head):
    if len(left_head) != 19 or left_head[:8] != OPUS_HEAD_MAGIC:
        raise OggError('invalid left OpusHead while building multistream header')
    head = bytearray(left_head)
    head[9] = 2          # two physical output channels
    head[18] = 255       # undefined/no fixed channel meaning mapping family
    head += bytes((2, 0, 0, 1))  # N=2 streams, M=0 coupled, mapping [0,1]
    return bytes(head)


def _mono_opus_head(track):
    return struct.pack('<8sBBHIHB', OPUS_HEAD_MAGIC, 1, 1,
                       track.pre_skip, track.input_rate, track.gain, 0)


class _OggFileWriter:
    """Streaming Ogg page writer with one complete packet per audio page."""

    def __init__(self, destination, head, serial=0x4D555831):
        self.destination = destination
        self._fd = os.open(destination, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
        try:
            self.handle = os.fdopen(self._fd, 'wb')
        except BaseException:
            os.close(self._fd)
            raise
        self.serial = serial & UINT32_MAX
        self.sequence = 0
        self.closed = False
        self._write_page(BOS, 0, _lacing_segments(len(head)), head)

    def _write_page(self, flags, granule, lacing, payload):
        page = bytearray(HEADER.pack(b'OggS', 0, flags, granule, self.serial,
                                     self.sequence, 0, len(lacing)))
        page.extend(lacing)
        page.extend(payload)
        struct.pack_into('<I', page, 22, checksum(page))
        self.handle.write(page)
        self.sequence = (self.sequence + 1) & 0xFFFFFFFF

    def write_tags(self, tags):
        segments = _lacing_segments(len(tags))
        cursor = 0
        first_page = True
        while segments:
            chunk = segments[:255]
            segments = segments[255:]
            chunk_length = sum(chunk)
            payload = tags[cursor:cursor + chunk_length]
            cursor += chunk_length
            continues = bool(segments)
            if first_page:
                flags = 0
                first_page = False
            else:
                flags = CONTINUED
            self._write_page(flags, -1 if continues else 0, chunk, payload)

    def write_audio_packet(self, packet, granule, eos):
        lacing = _lacing_segments(len(packet))
        if len(lacing) > 255:
            raise OggError('output audio packet cannot fit in one Ogg page lacing table')
        self._write_page(EOS if eos else 0, granule, lacing, packet)

    def close(self):
        if not self.closed:
            self.closed = True
            self.handle.close()


class _MonoFrameCursor:
    """Sequential RFC-frame cursor over one validated mono Ogg Opus file."""

    def __init__(self, path):
        self._events = _iter_ogg_file_packets(path, MUX_MONO_VOLUME_LIMIT,
                                               MUX_MONO_PAGE_LIMIT)
        try:
            next(self._events)  # OpusHead
            next(self._events)  # OpusTags
        except StopIteration as error:
            raise OggError('mono source is missing an Opus header packet') from error
        self._packet = b''
        self._frames = ()
        self._index = 0

    def next_frame(self):
        while self._index >= len(self._frames):
            try:
                event = next(self._events)
            except StopIteration as error:
                raise OggError('mux grouping requested more frames than the source has') from error
            parsed = _parse_normal_opus(event.packet)
            if any(frame.prefix & 0x04 for frame in parsed.frames):
                raise OggError('a mono family-0 source contains a stereo TOC frame')
            self._packet = event.packet
            self._frames = parsed.frames
            self._index = 0
        frame = self._frames[self._index]
        self._index += 1
        return self._packet[frame.start:frame.end], frame.prefix, frame.duration

    def close(self):
        self._events.close()


def _remove_failed_destination(destination):
    if destination is None:
        return
    try:
        if os.path.lexists(destination):
            os.unlink(destination)
    except OSError:
        pass


def _close_quietly(resource):
    if resource is None:
        return
    try:
        resource.close()
    except Exception:
        pass


def _verify_mono_output(path, track):
    """Streaming timing/container gate for a newly extracted family-0 file."""
    expected_head = _mono_opus_head(track)
    stage = 0
    cumulative = 0
    packet_count = 0
    last_duration = 0
    eos_granule = None

    # The output page layout is chosen by this writer and is not subject to
    # the 4096-page quota that applies to the original mono mux inputs.
    for event in _iter_ogg_file_packets(path, (1 << 63) - 1, 1 << 30):
        packet = event.packet
        if stage == 0:
            if packet != expected_head or event.page_granule != 0 or not event.last_on_page:
                raise OggError('extracted output OpusHead does not match the source timing')
            stage = 1
            continue
        if stage == 1:
            if packet != track.tags or event.page_granule != 0 or not event.last_on_page:
                raise OggError('extracted output OpusTags were not preserved')
            _parse_opus_tags(packet)
            stage = 2
            continue

        if len(packet) > OPUS_AUDIO_PACKET_LIMIT:
            raise OggError('extracted Opus packet exceeds 4096 bytes')
        info = _parse_normal_opus(packet)
        if any(frame.prefix & 0x04 for frame in info.frames):
            raise OggError('extracted mono output contains a stereo TOC frame')
        cumulative += info.duration
        packet_count += 1
        last_duration = info.duration

        if event.last_on_page:
            granule = event.page_granule
            if event.eos_page:
                if granule < 0:
                    raise OggError('invalid extracted EOS granule')
                trim = cumulative - granule
                if trim < 0 or trim > last_duration:
                    raise OggError('extracted EOS tail trim is outside the final packet')
                if granule < track.pre_skip:
                    raise OggError('extracted EOS granule precedes pre-skip')
                eos_granule = granule
            elif granule != cumulative:
                raise OggError('extracted output granule contradicts packet durations')

    if (stage != 2 or packet_count != track.packet_count or
            cumulative != track.total or eos_granule != track.eos_granule):
        raise OggError('extracted mono output failed its timing/count gate')


def _validate_mux_arguments(packet_samples, packet_limit):
    if (isinstance(packet_samples, bool) or not isinstance(packet_samples, int) or
            not (MUX_PACKET_SAMPLES_MIN <= packet_samples <= MUX_PACKET_SAMPLES_MAX)):
        raise OggError('packet_samples must be an integer from 120 to 5760')
    if (isinstance(packet_limit, bool) or not isinstance(packet_limit, int) or
            not (1 <= packet_limit <= MUX_PACKET_COUNT_MAX)):
        raise OggError('packet_limit must be an integer from 1 to 65535')


def mux_opus(left, right, destination, *, packet_samples, packet_limit):
    """Mux two aligned family-0 mono Opus files into one family-255 stereo file.

    Encoded frames are copied byte-for-byte and may be regrouped across the
    original Ogg packet boundaries.  The destination is published only after
    the complete plan, rendering and revalidation succeed.
    """
    destination_path = None
    writer = None
    left_cursor = None
    right_cursor = None
    try:
        _validate_mux_arguments(packet_samples, packet_limit)
        destination_path = _destination_path(destination)

        left_track = _load_mono_track(left)
        right_track = _load_mono_track(right)

        if (left_track.pre_skip != right_track.pre_skip or
                left_track.gain != right_track.gain or
                left_track.total != right_track.total or
                left_track.eos_granule != right_track.eos_granule):
            raise OggError('the two mono sources do not share pre-skip, gain, '
                           'decoded total and EOS timestamp')

        plan_left, plan_right = _plan_mux_groups(
            left_track, right_track, packet_samples, packet_limit)
        output_head = _mux_opus_head(left_track.head)
        output_tags = left_track.tags
        output_eos = left_track.eos_granule

        # Compact planning arrays are no longer needed while streaming frames.
        del left_track, right_track

        writer = _OggFileWriter(destination_path, output_head)
        writer.write_tags(output_tags)

        left_cursor = _MonoFrameCursor(left)
        right_cursor = _MonoFrameCursor(right)
        sample_position = 0
        group_count = len(plan_left)

        for group_index, (left_count, right_count) in enumerate(
                zip(plan_left, plan_right)):
            left_payloads = []
            right_payloads = []
            left_prefix = None
            right_prefix = None
            group_duration = 0

            for _ in range(left_count):
                payload, prefix, duration = left_cursor.next_frame()
                left_prefix = prefix if left_prefix is None else left_prefix
                if prefix != left_prefix:
                    raise OggError('a mux group mixes different TOC configurations')
                left_payloads.append(payload)
                group_duration += duration

            right_duration = 0
            for _ in range(right_count):
                payload, prefix, duration = right_cursor.next_frame()
                right_prefix = prefix if right_prefix is None else right_prefix
                if prefix != right_prefix:
                    raise OggError('a mux group mixes different TOC configurations')
                right_payloads.append(payload)
                right_duration += duration

            if group_duration != right_duration:
                raise OggError('aligned mux group durations disagree')
            if group_duration > packet_samples:
                raise OggError('a mux group exceeds packet_samples')

            # Stream 0 (physical left) is Appendix B self-delimited; stream 1
            # (physical right) uses regular undelimited Opus framing.
            left_subpacket = _build_opus_packet(
                left_prefix, left_payloads, self_delimited=True)
            right_subpacket = _build_opus_packet(
                right_prefix, right_payloads, self_delimited=False)
            multistream_packet = left_subpacket + right_subpacket

            sample_position += group_duration
            is_final = group_index == group_count - 1
            granule = output_eos if is_final else sample_position
            writer.write_audio_packet(multistream_packet, granule, is_final)

        left_cursor.close()
        right_cursor.close()
        left_cursor = None
        right_cursor = None
        writer.close()
        writer = None

        verified = _load_multistream_track(destination_path)
        if (verified.packet_count != group_count or
                verified.total != sample_position or
                verified.eos_granule != output_eos or
                verified.mapping != [0, 1]):
            raise OggError('rendered mux output failed its timing/container gate')
        return None

    except OggError:
        _close_quietly(left_cursor)
        _close_quietly(right_cursor)
        _close_quietly(writer)
        _remove_failed_destination(destination_path)
        raise
    except OSError as error:
        _close_quietly(left_cursor)
        _close_quietly(right_cursor)
        _close_quietly(writer)
        _remove_failed_destination(destination_path)
        raise OggError('mux_opus failed while reading or writing a file') from error
    except Exception as error:
        _close_quietly(left_cursor)
        _close_quietly(right_cursor)
        _close_quietly(writer)
        _remove_failed_destination(destination_path)
        raise OggError('mux_opus failed while assembling the stereo file') from error


def extract_opus(source, channel, destination):
    """Extract one physical channel from a family-255 two-stream Ogg Opus file.

    Both packed streams and the whole container are validated before the output
    file is created.  The selected stream is unwrapped from Appendix B framing
    when necessary and written as a standard family-0 mono Ogg Opus file.
    """
    destination_path = None
    writer = None
    events = None
    try:
        if isinstance(channel, bool) or not isinstance(channel, int) or channel not in (0, 1):
            raise OggError('channel must be the physical channel number 0 or 1')
        destination_path = _destination_path(destination)

        track = _load_multistream_track(source)
        selected_stream = track.mapping[channel]
        if selected_stream not in (0, 1):
            raise OggError('the requested physical channel is not an uncoupled stream')

        output_head = _mono_opus_head(track)
        writer = _OggFileWriter(destination_path, output_head)
        writer.write_tags(track.tags)

        events = _iter_ogg_file_packets(source, MULTI_VOLUME_LIMIT,
                                        MULTI_PAGE_LIMIT)
        try:
            next(events)  # OpusHead
            next(events)  # OpusTags
        except StopIteration as error:
            raise OggError('multistream source is missing an Opus header packet') from error

        packet_index = 0
        sample_position = 0
        for event in events:
            first_info, second_info, first_end = _parse_multistream_audio(event.packet)
            if selected_stream == 0:
                self_delimited_bytes = event.packet[:first_info.consumed]
                output_packet = _unwrap_self_delimited(
                    self_delimited_bytes, first_info)
                output_duration = first_info.duration
            else:
                output_packet = event.packet[first_end:]
                output_duration = second_info.duration

            if len(output_packet) > OPUS_AUDIO_PACKET_LIMIT:
                raise OggError('extracted Opus packet exceeds 4096 bytes')
            # The output is a standard mono family-0 stream; its TOC must be mono.
            if output_packet and (output_packet[0] & 0x04):
                raise OggError('selected uncoupled stream contains a stereo TOC frame')

            sample_position += output_duration
            is_final = packet_index == track.packet_count - 1
            granule = track.eos_granule if is_final else sample_position
            writer.write_audio_packet(output_packet, granule, is_final)
            packet_index += 1

        events.close()
        events = None
        if packet_index != track.packet_count:
            raise OggError('extraction did not observe every multistream audio packet')
        writer.close()
        writer = None

        _verify_mono_output(destination_path, track)
        return None

    except OggError:
        _close_quietly(events)
        _close_quietly(writer)
        _remove_failed_destination(destination_path)
        raise
    except OSError as error:
        _close_quietly(events)
        _close_quietly(writer)
        _remove_failed_destination(destination_path)
        raise OggError('extract_opus failed while reading or writing a file') from error
    except Exception as error:
        _close_quietly(events)
        _close_quietly(writer)
        _remove_failed_destination(destination_path)
        raise OggError('extract_opus failed while extracting the channel') from error


# ---------------------------------------------------------------------------
# Auditable Ogg edition archive (ogg.open_edition)
#
# A durable directory in which an archivist may publish grouped corrections
# to a bounded original Ogg volume while auditors keep opaque credentials
# ("pins") that always resolve to the exact bytes of the generation they
# were taken against.  The origin volume and every replacement page object
# are content-addressed, immutable files under the directory; the binary
# state file is the single commit point and is atomically replaced, so a
# crash between commits can only leave a complete old or a complete new
# generation.  Objects unreferenced by the committed state are reclaimed,
# which keeps the directory footprint bounded even under an unbounded
# sequence of corrections to the same editable pages.
# ---------------------------------------------------------------------------

EDITION_MAGIC = b'OGE1'
EDITION_VERSION = 1
EDITION_STATE_NAME = 'edition.bin'
EDITION_LOCK_NAME = 'edition.lock'
EDITION_OBJECTS_DIR = 'objects'
EDITION_ORIGIN_ID = 0
EDITION_VOLUME_LIMIT = 32 << 20
EDITION_PAGE_LIMIT = 4096
EDITION_STREAM_LIMIT = 2
EDITION_GROUP_MIN = 1
EDITION_GROUP_MAX = 16
EDITION_EDITABLE_MAX = 16
EDITION_EDITABLE_BYTES = 512 << 10
EDITION_PIN_LIMIT = 2
EDITION_READ_MAX = 64 << 10
EDITION_BUDGET_HEADROOM = 4 << 20

# Byte-level reflection tables used to run the Ogg (non-reflected) CRC
# through zlib's reflected CRC-32 engine.
_CRC_REV8 = bytes(int(f'{value:08b}'[::-1], 2) for value in range(256))


def _crc_reflect32(value):
    return int(f'{value:032b}'[::-1], 2)


def _ogg_crc_fast(data):
    """Ogg page CRC computed via zlib's reflected engine.

    The Ogg CRC is CRC-32/MPEG-2 (poly 0x04C11DB7, init 0, no reflection, no
    final XOR).  Reflecting every input octet, running the reflected engine
    with init 0xFFFFFFFF, reflecting the result and XORing 0xFFFFFFFF yields
    the identical value, which makes whole-volume verification ~100x faster
    than the portable table loop.
    """
    return _crc_reflect32(zlib.crc32(data.translate(_CRC_REV8),
                                     UINT32_MAX)) ^ UINT32_MAX


def _verify_strict_volume(blob):
    """Validate a complete volume under the edition profile.

    Mirrors the strict rules of :func:`packets` (page CRCs, per-stream
    sequence and continuation state, packet completion and a start and end
    for every stream) and additionally enforces the edition quotas of at
    most 32 MiB, 4096 pages and two logical streams.  Returns the parsed
    page table ``[(offset, length, serial, sequence), ...]``.
    """
    if not isinstance(blob, (bytes, bytearray, memoryview)):
        raise OggError('volume must be bytes')
    blob = bytes(blob)
    size = len(blob)
    if size == 0 or size > EDITION_VOLUME_LIMIT:
        raise OggError('edition volume must be between 1 and 32 MiB')
    streams = {}
    pages = []
    pos = 0
    while pos < size:
        if len(pages) >= EDITION_PAGE_LIMIT:
            raise OggError('edition volume exceeds the 4096-page limit')
        page_pos = pos
        if pos + HEADER.size > size:
            raise OggError('truncated Ogg page header')
        raw = blob[pos:pos + HEADER.size]
        magic, version, flags, granule, serial, sequence, expected, count = \
            HEADER.unpack(raw)
        if magic != b'OggS' or version != 0 or flags & ~7 or granule < -1:
            raise OggError('invalid Ogg page header')
        lacing_start = pos + HEADER.size
        if lacing_start + count > size:
            raise OggError('truncated Ogg lacing table')
        lacing = blob[lacing_start:lacing_start + count]
        payload_length = sum(lacing)
        payload_start = lacing_start + count
        payload_end = payload_start + payload_length
        if payload_end > size:
            raise OggError('truncated Ogg page payload')
        page_length = payload_end - page_pos
        # The Ogg CRC is computed over the page with its own CRC field zeroed.
        crc_input = blob[page_pos:page_pos + 22] + b'\0' * 4 + blob[page_pos + 26:payload_end]
        if _ogg_crc_fast(crc_input) != expected:
            raise OggError('Ogg page checksum mismatch')
        if flags & BOS:
            if serial in streams or sequence != 0:
                raise OggError('invalid Ogg beginning-of-stream page')
            if len(streams) >= EDITION_STREAM_LIMIT:
                raise OggError('an edition volume holds at most two logical streams')
            streams[serial] = LogicalStream()
        if serial not in streams:
            raise OggError('missing beginning of logical stream')
        payload = blob[payload_start:payload_end]
        streams[serial].consume(flags, sequence, lacing, payload)
        pages.append((page_pos, page_length, serial, sequence))
        pos = payload_end
    if not streams or any(not stream.ended for stream in streams.values()):
        raise OggError('missing logical stream end')
    return pages


def _parse_edition_page(page):
    """Validate one exactly-sized raw Ogg page and return its identity."""
    if not isinstance(page, (bytes, bytearray, memoryview)):
        raise OggError('a replacement page must be a bytes object')
    page = bytes(page)
    if len(page) < HEADER.size:
        raise OggError('truncated Ogg page header')
    magic, version, flags, granule, serial, sequence, expected, count = \
        HEADER.unpack(page[:HEADER.size])
    if magic != b'OggS' or version != 0 or flags & ~7 or granule < -1:
        raise OggError('invalid Ogg page header')
    lacing_start = HEADER.size
    if lacing_start + count > len(page):
        raise OggError('truncated Ogg lacing table')
    lacing = page[lacing_start:lacing_start + count]
    payload_length = sum(lacing)
    payload_start = lacing_start + count
    payload_end = payload_start + payload_length
    if payload_end != len(page):
        raise OggError('an edition page must be exactly one complete Ogg page')
    crc_input = page[:22] + b'\0' * 4 + page[26:]
    if _ogg_crc_fast(crc_input) != expected:
        raise OggError('Ogg page checksum mismatch')
    return page, (serial, sequence), payload_end


class _EditionRevision:
    __slots__ = ('generation', 'slots')

    def __init__(self, generation, slots):
        self.generation = generation
        # tuple aligned with the editable slot order, origin id per slot
        self.slots = tuple(slots)


class _EditionPin:
    __slots__ = ('pin_id', 'generation')

    def __init__(self, pin_id, generation):
        self.pin_id = pin_id
        self.generation = generation


class _EditionState:
    __slots__ = ('origin_length', 'editable', 'revisions', 'pins',
                 'next_id', 'secret')

    def __init__(self, origin_length, editable, revisions, pins,
                 next_id, secret):
        self.origin_length = origin_length
        # list of (serial, sequence, offset, length)
        self.editable = editable
        # list of _EditionRevision, index 0 is generation 0
        self.revisions = revisions
        # list of _EditionPin
        self.pins = pins
        self.next_id = next_id
        self.secret = secret

    def find_editable(self, identity):
        for index, entry in enumerate(self.editable):
            if (entry[0], entry[1]) == identity:
                return index
        return -1

    def pin_by_id(self, pin_id):
        for pin in self.pins:
            if pin.pin_id == pin_id:
                return pin
        return None


def _encode_edition_state(state):
    out = bytearray()
    out += EDITION_MAGIC
    out.append(EDITION_VERSION)
    out.append(0)  # flags
    out += struct.pack('<QII', state.origin_length, state.next_id,
                       len(state.secret))
    out += state.secret
    out += struct.pack('<H', len(state.editable))
    for serial, sequence, offset, length in state.editable:
        out += struct.pack('<IIQQ', serial, sequence, offset, length)
    out += struct.pack('<I', len(state.revisions))
    for revision in state.revisions:
        out += struct.pack('<QH', revision.generation, len(revision.slots))
        for object_id in revision.slots:
            out += struct.pack('<Q', object_id)
    out += struct.pack('<H', len(state.pins))
    for pin in state.pins:
        out += struct.pack('<QQ', pin.pin_id, pin.generation)
    return bytes(out)


def _decode_edition_state(data):
    if len(data) < 11 or data[:4] != EDITION_MAGIC:
        raise OggError('invalid edition state file magic')
    if data[4] != EDITION_VERSION or data[5] != 0:
        raise OggError('unsupported edition state version')
    pos = 6
    if pos + 16 > len(data):
        raise OggError('truncated edition state header')
    origin_length, next_id, secret_len = struct.unpack_from('<QII', data, pos)
    pos += 16
    if origin_length == 0 or origin_length > EDITION_VOLUME_LIMIT:
        raise OggError('corrupt edition state: bad origin length')
    if pos + secret_len > len(data) or secret_len == 0:
        raise OggError('truncated edition state secret')
    secret = data[pos:pos + secret_len]
    pos += secret_len

    if pos + 2 > len(data):
        raise OggError('truncated edition state editable table')
    editable_count = struct.unpack_from('<H', data, pos)[0]
    pos += 2
    if not (EDITION_GROUP_MIN <= editable_count <= EDITION_EDITABLE_MAX):
        raise OggError('corrupt edition state: editable count out of range')
    editable = []
    seen_identities = set()
    editable_total = 0
    for _ in range(editable_count):
        if pos + 24 > len(data):
            raise OggError('truncated edition state editable entry')
        serial, sequence, offset, length = struct.unpack_from('<IIQQ', data, pos)
        pos += 24
        identity = (serial, sequence)
        if identity in seen_identities or offset + length > origin_length:
            raise OggError('corrupt edition state: duplicate or unmapped page')
        seen_identities.add(identity)
        editable.append((serial, sequence, offset, length))
        editable_total += length
    if editable_total > EDITION_EDITABLE_BYTES:
        raise OggError('corrupt edition state: editable pages exceed 512 KiB')

    if pos + 4 > len(data):
        raise OggError('truncated edition state revision table')
    revision_count = struct.unpack_from('<I', data, pos)[0]
    pos += 4
    revisions = []
    for revision_index in range(revision_count):
        if pos + 10 > len(data):
            raise OggError('truncated edition state revision header')
        generation, slot_count = struct.unpack_from('<QH', data, pos)
        pos += 10
        if generation != revision_index or slot_count != editable_count:
            raise OggError('corrupt edition state: revision layout mismatch')
        slots = []
        for _ in range(slot_count):
            if pos + 8 > len(data):
                raise OggError('truncated edition state revision slot')
            object_id = struct.unpack_from('<Q', data, pos)[0]
            pos += 8
            if object_id != EDITION_ORIGIN_ID and object_id >= next_id:
                raise OggError('corrupt edition state: revision references unknown object')
            slots.append(object_id)
        revisions.append(_EditionRevision(generation, slots))

    if pos + 2 > len(data):
        raise OggError('truncated edition state pin table')
    pin_count = struct.unpack_from('<H', data, pos)[0]
    pos += 2
    if pin_count > EDITION_PIN_LIMIT:
        raise OggError('corrupt edition state: too many pins')
    pins = []
    seen_pins = set()
    for _ in range(pin_count):
        if pos + 16 > len(data):
            raise OggError('truncated edition state pin entry')
        pin_id, generation = struct.unpack_from('<QQ', data, pos)
        pos += 16
        if pin_id in seen_pins or generation >= revision_count:
            raise OggError('corrupt edition state: invalid pin')
        seen_pins.add(pin_id)
        pins.append(_EditionPin(pin_id, generation))
    if pos != len(data):
        raise OggError('trailing bytes in edition state file')
    return _EditionState(origin_length, editable, revisions, pins,
                         next_id, secret)


def _edition_object_path(directory, object_id):
    return os.path.join(directory, EDITION_OBJECTS_DIR, f'o-{object_id}.bin')


def _sweep_edition_temporaries(directory):
    """Remove atomic-write temp files left by a crashed writer."""
    for base in (directory, os.path.join(directory, EDITION_OBJECTS_DIR)):
        try:
            names = os.listdir(base)
        except FileNotFoundError:
            continue
        for name in names:
            if name.endswith('.tmp'):
                try:
                    os.unlink(os.path.join(base, name))
                except FileNotFoundError:
                    pass


def _garbage_collect_edition(directory, state):
    """Unlink object files no live revision can reach.

    Only the current generation and the generations held by a credential
    need their backing objects; an older, superseded generation that nobody
    has pinned is unreachable and its replacement objects are reclaimed.
    The origin object is always retained (generation 0 reads directly from
    it), so a sustained stream of corrections cannot grow the directory
    beyond one origin plus the currently reachable replacement pages.
    """
    live = {EDITION_ORIGIN_ID}
    live.update(state.revisions[-1].slots)
    for pin in state.pins:
        live.update(state.revisions[pin.generation].slots)
    try:
        names = os.listdir(os.path.join(directory, EDITION_OBJECTS_DIR))
    except FileNotFoundError:
        return
    for name in names:
        if not (name.startswith('o-') and name.endswith('.bin')):
            continue
        number_text = name[2:-4]
        if not number_text.isdigit():
            continue
        object_id = int(number_text)
        if object_id in live:
            continue
        try:
            os.unlink(os.path.join(directory, EDITION_OBJECTS_DIR, name))
        except FileNotFoundError:
            pass


class Edition:
    """A durable auditable Ogg edition archive bound to one directory."""

    def __init__(self, directory, lock_fd):
        self.directory = directory
        self._lock_fd = lock_fd
        self._thread_lock = threading.RLock()
        self._closed = False

    # -- shared plumbing ---------------------------------------------------

    @contextmanager
    def _locked(self):
        if self._closed:
            raise OggError('edition instance is closed')
        with self._thread_lock:
            if self._closed:
                raise OggError('edition instance is closed')
            try:
                fcntl.flock(self._lock_fd, fcntl.LOCK_EX)
            except OSError as error:
                raise OggError('could not lock the edition directory') from error
            try:
                yield
            finally:
                try:
                    fcntl.flock(self._lock_fd, fcntl.LOCK_UN)
                except OSError:
                    pass

    def _load_state(self):
        try:
            with open(os.path.join(self.directory, EDITION_STATE_NAME),
                      'rb') as handle:
                data = handle.read()
        except OSError as error:
            raise OggError('cannot read the edition state') from error
        return _decode_edition_state(data)

    def _commit_state(self, state):
        _atomic_write(os.path.join(self.directory, EDITION_STATE_NAME),
                      _encode_edition_state(state))

    def _resolve_token(self, state, token):
        if not isinstance(token, str):
            raise OggError('invalid edition credential')
        try:
            raw = base64.urlsafe_b64decode(token.encode('ascii'))
        except (ValueError, UnicodeEncodeError) as error:
            raise OggError('invalid edition credential') from error
        if len(raw) != 8 + hashlib.sha256().digest_size:
            raise OggError('invalid edition credential')
        pin_id = struct.unpack('<Q', raw[:8])[0]
        digest = raw[8:]
        expected = hmac.new(state.secret, struct.pack('<Q', pin_id),
                            hashlib.sha256).digest()
        if not hmac.compare_digest(digest, expected):
            raise OggError('invalid edition credential')
        pin = state.pin_by_id(pin_id)
        if pin is None:
            raise OggError('edition credential is no longer valid')
        return pin

    # -- auditor side ------------------------------------------------------

    def generation(self):
        """Return the currently published generation number."""
        with self._locked():
            return self._load_state().revisions[-1].generation

    def pin(self):
        """Pin the current generation and return ``(generation, token)``."""
        with self._locked():
            state = self._load_state()
            if len(state.pins) >= EDITION_PIN_LIMIT:
                raise OggError('the edition already holds two credentials')
            pin_id = state.next_id
            state.next_id += 1
            current = state.revisions[-1].generation
            state.pins.append(_EditionPin(pin_id, current))
            self._commit_state(state)
            token = base64.urlsafe_b64encode(
                struct.pack('<Q', pin_id)
                + hmac.new(state.secret, struct.pack('<Q', pin_id),
                           hashlib.sha256).digest()).decode('ascii')
            return current, token

    def _generation_segments(self, state, revision):
        """Return sorted ``(global_off, object_id, local_base, length)`` segments
        covering the pinned generation's whole volume exactly once.

        An editable slot backed by a dedicated replacement object is exactly
        one page, so its local offset starts at zero.  A slot still backed by
        the origin object (generation 0, or an untouched slot) is a window
        into the full origin volume, whose local offset is the page's global
        offset.  Plain origin ranges likewise use their global offset.
        """
        segments = []
        cursor = 0
        for slot, (_serial, _sequence, page_offset,
                   page_length) in enumerate(state.editable):
            if page_offset > cursor:
                segments.append((cursor, EDITION_ORIGIN_ID, cursor,
                                 page_offset - cursor))
            object_id = revision.slots[slot]
            local_base = 0 if object_id != EDITION_ORIGIN_ID else page_offset
            segments.append((page_offset, object_id, local_base, page_length))
            cursor = page_offset + page_length
        if cursor < state.origin_length:
            segments.append((cursor, EDITION_ORIGIN_ID, cursor,
                             state.origin_length - cursor))
        return segments

    def read_at(self, token, offset, size):
        """Read exactly ``size`` bytes of the pinned generation at ``offset``."""
        if isinstance(offset, bool) or not isinstance(offset, int) or offset < 0:
            raise OggError('read offset must be a non-negative integer')
        if isinstance(size, bool) or not isinstance(size, int) or not (
                0 <= size <= EDITION_READ_MAX):
            raise OggError('read size must be between 0 and 64 KiB')
        with self._locked():
            state = self._load_state()
            pin = self._resolve_token(state, token)
            if pin.generation >= len(state.revisions):
                raise OggError('edition credential references a missing generation')
            if offset > state.origin_length or (
                    size and offset + size > state.origin_length):
                raise OggError('read range lies outside the pinned volume')
            if size == 0:
                return b''
            revision = state.revisions[pin.generation]
            segments = self._generation_segments(state, revision)
            remaining = size
            position = offset
            chunks = []
            while remaining:
                segment_index = 0
                while segment_index < len(segments) and not (
                        segments[segment_index][0] <= position
                        < segments[segment_index][0] + segments[segment_index][3]):
                    segment_index += 1
                if segment_index >= len(segments):
                    raise OggError('edition read failed to resolve a page')
                global_off, object_id, local_base, seg_length = \
                    segments[segment_index]
                within = position - global_off
                local = local_base + within
                take = min(remaining, seg_length - within)
                try:
                    with open(_edition_object_path(self.directory, object_id),
                              'rb') as handle:
                        handle.seek(local)
                        chunk = handle.read(take)
                except OSError as error:
                    raise OggError('an edition object is not readable') from error
                if len(chunk) != take:
                    raise OggError('short read from an edition object')
                chunks.append(chunk)
                position += take
                remaining -= take
            return b''.join(chunks)

    def release(self, token):
        """Permanently invalidate a credential; returns ``None``."""
        with self._locked():
            state = self._load_state()
            pin = self._resolve_token(state, token)
            state.pins = [item for item in state.pins
                          if item.pin_id != pin.pin_id]
            self._commit_state(state)
            _garbage_collect_edition(self.directory, state)
            return None

    # -- archivist side ----------------------------------------------------

    def _collect_group_pages(self, pages):
        """Drain a sync or async iterable of at most 16 raw correction pages.

        The input may be an ordinary iterable or an object whose items are
        awaited one at a time; parsing happens as each item arrives so a
        malformed page is rejected without touching the archive.
        """
        collected = []

        async def drain_async(iterator):
            for _ in range(EDITION_GROUP_MAX + 1):
                try:
                    raw = await iterator.__anext__()
                except StopAsyncIteration:
                    break
                parsed, identity, page_length = _parse_edition_page(raw)
                collected.append((parsed, identity, page_length))

        if hasattr(pages, '__anext__'):
            try:
                import asyncio
                asyncio.run(drain_async(pages))
            except OggError:
                raise
            except (OSError, RuntimeError) as error:
                raise OggError('failed while reading correction pages') from error
            return collected

        try:
            iterator = iter(pages)
        except TypeError as error:
            raise OggError('apply expects an iterable of Ogg pages') from error
        try:
            for _ in range(EDITION_GROUP_MAX + 1):
                try:
                    raw = next(iterator)
                except StopIteration:
                    break
                parsed, identity, page_length = _parse_edition_page(raw)
                collected.append((parsed, identity, page_length))
        except OggError:
            raise
        except OSError as error:
            raise OggError('failed while reading correction pages') from error
        return collected

    def apply(self, expected, pages):
        """Apply one grouped correction and return the new generation.

        ``pages`` is an iterable (or an async iterable whose items are
        awaited one at a time) of 1..16 complete raw Ogg pages; each
        replaces a distinct editable page while preserving its identity,
        file offset and total length.  The correction is only published
        when ``expected`` matches the current generation and the assembled
        whole volume still passes strict :func:`packets` rules.
        """
        if isinstance(expected, bool) or not isinstance(expected, int) or expected < 0:
            raise OggError('expected generation must be a non-negative integer')
        collected = self._collect_group_pages(pages)
        if not (EDITION_GROUP_MIN <= len(collected) <= EDITION_GROUP_MAX):
            raise OggError('an edition group holds 1 to 16 pages')

        written_objects = []
        try:
            with self._locked():
                state = self._load_state()
                current = state.revisions[-1].generation
                if current != expected:
                    raise OggError('edition generation conflict')

                chosen_slots = []
                identities = set()
                for parsed, identity, page_length in collected:
                    slot = state.find_editable(identity)
                    if slot < 0:
                        raise OggError('replacement page is not editable')
                    if identity in identities:
                        raise OggError('each editable page may be replaced only once')
                    identities.add(identity)
                    entry = state.editable[slot]
                    if page_length != entry[3]:
                        raise OggError('replacement page must keep the original page length')
                    chosen_slots.append((slot, parsed))

                try:
                    with open(_edition_object_path(
                            self.directory, EDITION_ORIGIN_ID), 'rb') as handle:
                        origin = handle.read()
                except OSError as error:
                    raise OggError('the edition origin volume is not readable') from error
                if len(origin) != state.origin_length:
                    raise OggError('the edition origin object is corrupt')

                candidate = bytearray(origin)
                new_slots = list(state.revisions[-1].slots)
                for slot, parsed in chosen_slots:
                    _serial, _sequence, page_offset, page_length = \
                        state.editable[slot]
                    candidate[page_offset:page_offset + page_length] = parsed
                # Strict whole-volume check, including every untouched page
                # and the cross-page packet relationships between replacements.
                _verify_strict_volume(candidate)

                for slot, parsed in chosen_slots:
                    object_id = state.next_id
                    state.next_id += 1
                    _atomic_write(_edition_object_path(self.directory, object_id),
                                  parsed)
                    written_objects.append(object_id)
                    new_slots[slot] = object_id

                new_generation = current + 1
                state.revisions.append(_EditionRevision(new_generation, new_slots))
                self._commit_state(state)
                _garbage_collect_edition(self.directory, state)
                return new_generation
        except OggError:
            for object_id in written_objects:
                try:
                    os.unlink(_edition_object_path(self.directory, object_id))
                except OSError:
                    pass
            raise
        except OSError as error:
            for object_id in written_objects:
                try:
                    os.unlink(_edition_object_path(self.directory, object_id))
                except OSError:
                    pass
            raise OggError('edition apply failed while persisting the correction') \
                from error

    # -- lifecycle ---------------------------------------------------------

    def close(self):
        """Release this instance's process resources.  Credentials survive."""
        with self._thread_lock:
            if self._closed:
                return
            self._closed = True
            try:
                os.close(self._lock_fd)
            except OSError:
                pass

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        self.close()
        return False


def open_edition(directory, *, source=None, editable=None):
    """Open (or create) a durable auditable Ogg edition archive.

    On first use ``directory`` is an empty caller-created private directory,
    ``source`` is the local path of the original Ogg volume and ``editable``
    is the set of 1..16 ``(serial, sequence)`` page identities that later
    corrections may replace.  Later opens use only the directory and remain
    usable after the original source path has been deleted.  One archivist
    process and one auditor process may each open the archive.
    """
    if isinstance(directory, os.PathLike):
        directory = os.fspath(directory)
    if not isinstance(directory, str) or not directory:
        raise OggError('open_edition requires a directory path')
    directory = os.path.abspath(directory)
    try:
        if not os.path.isdir(directory):
            raise OggError('open_edition directory does not exist')
        os.makedirs(os.path.join(directory, EDITION_OBJECTS_DIR), exist_ok=True)
        lock_fd = os.open(os.path.join(directory, EDITION_LOCK_NAME),
                          os.O_RDWR | os.O_CREAT, 0o644)
    except OggError:
        raise
    except OSError as error:
        raise OggError('could not open the edition directory') from error

    try:
        edition = Edition(directory, lock_fd)
        with edition._locked():
            state_path = os.path.join(directory, EDITION_STATE_NAME)
            if not os.path.exists(state_path):
                # ---- first-open initialization ---------------------------
                if source is None or editable is None:
                    raise OggError('first open_edition requires source and editable')
                source = _path_text(source)
                if not isinstance(editable, (set, frozenset, list, tuple)) or not (
                        EDITION_GROUP_MIN <= len(editable) <= EDITION_EDITABLE_MAX):
                    raise OggError('editable must contain 1 to 16 page identities')
                try:
                    entries = set(os.listdir(directory))
                    objects_empty = not os.listdir(
                        os.path.join(directory, EDITION_OBJECTS_DIR))
                    if entries != {EDITION_LOCK_NAME, EDITION_OBJECTS_DIR} \
                            or not objects_empty:
                        raise OggError('the edition directory must be empty on first use')
                except OggError:
                    raise
                except OSError as error:
                    raise OggError('cannot inspect the edition directory') from error
                try:
                    size = os.path.getsize(source)
                except OSError as error:
                    raise OggError('cannot read the edition source volume') from error
                if size > EDITION_VOLUME_LIMIT:
                    raise OggError('edition source exceeds the 32 MiB limit')
                try:
                    with open(source, 'rb') as handle:
                        origin = handle.read()
                except OSError as error:
                    raise OggError('cannot read the edition source volume') from error
                if len(origin) != size:
                    raise OggError('the edition source volume changed while opening')

                page_table = _verify_strict_volume(origin)
                if len(page_table) > EDITION_PAGE_LIMIT:
                    raise OggError('edition source exceeds the 4096-page limit')
                identities = set()
                editable_entries = []
                editable_total = 0
                for identity in editable:
                    if (not isinstance(identity, tuple) or len(identity) != 2
                            or not all(isinstance(value, int) and not isinstance(value, bool)
                                       and 0 <= value <= UINT32_MAX
                                       for value in identity)):
                        raise OggError('each editable identity must be (serial, sequence)')
                    if identity in identities:
                        raise OggError('editable identities must be distinct')
                    identities.add(identity)
                identity_to_page = {(serial, sequence): (offset, length)
                                    for offset, length, serial, sequence in page_table}
                for identity in sorted(identities):
                    if identity not in identity_to_page:
                        raise OggError('an editable identity is not a page of the source')
                    offset, length = identity_to_page[identity]
                    editable_entries.append((identity[0], identity[1], offset, length))
                    editable_total += length
                if editable_total > EDITION_EDITABLE_BYTES:
                    raise OggError('editable pages exceed 512 KiB in total')

                _atomic_write(_edition_object_path(directory, EDITION_ORIGIN_ID),
                              origin)
                secret = os.urandom(32)
                state = _EditionState(
                    origin_length=len(origin),
                    editable=editable_entries,
                    revisions=[_EditionRevision(0, (EDITION_ORIGIN_ID,)
                                                * len(editable_entries))],
                    pins=[], next_id=1, secret=secret)
                _atomic_write(state_path, _encode_edition_state(state))
            else:
                if source is not None or editable is not None:
                    raise OggError('an existing edition is reopened without source/editable')
                try:
                    with open(state_path, 'rb') as handle:
                        state = _decode_edition_state(handle.read())
                except OSError as error:
                    raise OggError('cannot read the edition state') from error
                _sweep_edition_temporaries(directory)
                _garbage_collect_edition(directory, state)
        return edition
    except BaseException:
        try:
            os.close(lock_fd)
        except OSError:
            pass
        raise


# ---------------------------------------------------------------------------
# WebM/Matroska -> single-stream Ogg Opus (ogg.webm_to_ogg)
#
# The parser is random-access and streaming.  EBML element headers and the
# selected track's lacing tables are read as metadata; payload bytes of
# non-selected tracks are never requested.  Selected Opus packets are copied
# byte-for-byte into a private staging Ogg file.  The destination path is
# published with a hard link only after the complete WebM timeline and the
# rendered Ogg volume have passed their contracts.
# ---------------------------------------------------------------------------

WEBM_SEGMENT_LIMIT = 96 << 20
WEBM_TRACK_LIMIT = 4
WEBM_BLOCK_LIMIT = 32768
WEBM_PACKET_LIMIT = 4092
WEBM_PACKETS_PER_BLOCK_LIMIT = 8
_WEBM_UINT64_MAX = (1 << 64) - 1
_WEBM_NS_PER_SECOND = 1_000_000_000

_WEBM_EBML_HEADER_ID = b'\x1a\x45\xdf\xa3'
_WEBM_SEGMENT_ID = b'\x18\x53\x80\x67'
_WEBM_SEEKHEAD_ID = b'\x11\x4d\x9b\x74'
_WEBM_SEEKENTRY_ID = b'\x4d\xbb'
_WEBM_SEEKID_ID = b'\x53\xab'
_WEBM_SEEKPOSITION_ID = b'\x53\xac'
_WEBM_INFO_ID = b'\x15\x49\xa9\x66'
_WEBM_TIMESTAMP_SCALE_ID = b'\x2a\xd7\xb1'
_WEBM_TRACKS_ID = b'\x16\x54\xae\x6b'
_WEBM_TRACKENTRY_ID = b'\xae'
_WEBM_TRACK_NUMBER_ID = b'\xd7'
_WEBM_TRACK_UID_ID = b'\x73\xc5'
_WEBM_TRACK_TYPE_ID = b'\x83'
_WEBM_CODEC_ID_ID = b'\x86'
_WEBM_CODEC_PRIVATE_ID = b'\x63\xa2'
_WEBM_CODEC_DELAY_ID = b'\x56\xaa'
_WEBM_TRACK_TIMESTAMP_SCALE_ID = b'\x23\x31\x4f'
_WEBM_TRACK_OFFSET_ID = b'\x53\x7f'
_WEBM_CONTENT_ENCODINGS_ID = b'\x6d\x80'
_WEBM_CLUSTER_ID = b'\x1f\x43\xb6\x75'
_WEBM_CLUSTER_TIMESTAMP_ID = b'\xe7'
_WEBM_SIMPLE_BLOCK_ID = b'\xa3'
_WEBM_BLOCK_GROUP_ID = b'\xa0'
_WEBM_BLOCK_ID = b'\xa1'
_WEBM_DISCARD_PADDING_ID = b'\x75\xa2'

_WEBM_TAGS_VENDOR = b'ogg.webm_to_ogg'
_WEBM_TAGS_COMMENT = b'ENCODER=' + _WEBM_TAGS_VENDOR
_WEBM_OPUS_TAGS = (
    OPUS_TAGS_MAGIC
    + struct.pack('<I', len(_WEBM_TAGS_VENDOR))
    + _WEBM_TAGS_VENDOR
    + struct.pack('<I', 1)
    + struct.pack('<I', len(_WEBM_TAGS_COMMENT))
    + _WEBM_TAGS_COMMENT
)
_WEBM_OUTPUT_SERIAL = 0x5745424D  # "WEBM"


class _WebmRangeReader:
    """Exact bounded reads over the immutable cold-storage archive."""

    __slots__ = ('read_at', 'length')

    def __init__(self, read_at, length):
        self.read_at = read_at
        self.length = length

    def exact(self, offset, size):
        if isinstance(offset, bool) or not isinstance(offset, int) or offset < 0:
            raise OggError('invalid WebM read offset')
        if isinstance(size, bool) or not isinstance(size, int) or size < 0:
            raise OggError('invalid WebM read size')
        if offset > self.length or offset + size > self.length:
            raise OggError('WebM read lies outside the archive')
        if size == 0:
            return b''

        result = bytearray()
        position = offset
        remaining = size
        while remaining:
            try:
                chunk = self.read_at(position, remaining)
            except OSError as error:
                raise OggError('WebM archive read failed') from error
            if not isinstance(chunk, (bytes, bytearray, memoryview)):
                raise OggError('read_at must return bytes')
            chunk = bytes(chunk)
            if not chunk:
                raise OggError('short read from WebM archive')
            if len(chunk) > remaining:
                chunk = chunk[:remaining]
            result.extend(chunk)
            taken = len(chunk)
            position += taken
            remaining -= taken
        return bytes(result)


class _WebmElement:
    __slots__ = ('eid', 'pos', 'id_width', 'size', 'size_known',
                 'header_end', 'data_start', 'data_end')

    def __init__(self, eid, pos, id_width, size, size_known,
                 header_end, data_start, data_end):
        self.eid = eid
        self.pos = pos
        self.id_width = id_width
        self.size = size
        self.size_known = size_known
        self.header_end = header_end
        self.data_start = data_start
        self.data_end = data_end


class _WebmBlock:
    __slots__ = ('track_number', 'abs_tick', 'packets', 'durations',
                 'discard_ns', 'discard_present', 'discard_samples',
                 'last_duration')

    def __init__(self, track_number, abs_tick, packets, durations,
                 discard_ns, discard_present, discard_samples):
        self.track_number = track_number
        self.abs_tick = abs_tick
        self.packets = packets
        self.durations = durations
        self.discard_ns = discard_ns
        self.discard_present = discard_present
        self.discard_samples = discard_samples
        self.last_duration = durations[-1]


def _webm_vint_width(first):
    if isinstance(first, bool) or not isinstance(first, int) or not (1 <= first <= 255):
        raise OggError('invalid EBML VINT first octet')
    width = 9 - first.bit_length()
    if width > 8:
        raise OggError('EBML VINT is too long')
    return width


def _decode_webm_vint(raw):
    width = len(raw)
    marker_mask = 1 << (8 - width)
    value = raw[0] & (marker_mask - 1)
    for octet in raw[1:]:
        value = (value << 8) | octet
    return value


def _read_webm_vint(reader, pos):
    first = reader.exact(pos, 1)[0]
    width = _webm_vint_width(first)
    raw = bytes((first,))
    if width > 1:
        raw += reader.exact(pos + 1, width - 1)
    return _decode_webm_vint(raw), width, raw


def _read_webm_element(reader, pos, parent_end=None):
    if isinstance(pos, bool) or not isinstance(pos, int) or pos < 0:
        raise OggError('invalid WebM element offset')
    limit = reader.length if parent_end is None else parent_end
    if pos >= limit:
        raise OggError('truncated WebM element header')

    eid, id_width, id_raw = _read_webm_vint(reader, pos)
    eid = id_raw
    size_pos = pos + id_width
    if size_pos >= limit:
        raise OggError('truncated WebM element size')
    size_value, size_width, _size_raw = _read_webm_vint(reader, size_pos)
    header_end = size_pos + size_width
    data_start = header_end
    unknown_size = size_value == ((1 << (7 * size_width)) - 1)

    if unknown_size:
        size_known = False
        data_end = limit
    else:
        size_known = True
        data_end = data_start + size_value

    if header_end > limit or data_start > data_end or data_end > limit:
        raise OggError('WebM element boundary exceeds its parent')
    return _WebmElement(eid, pos, id_width, size_value, size_known,
                        header_end, data_start, data_end)


def _read_webm_uint(reader, element, *, signed=False):
    if not element.size_known:
        raise OggError('WebM integer element has unknown size')
    size = element.size
    if size == 0:
        return 0
    if size > 8:
        raise OggError('WebM integer value exceeds 64 bits')
    data = reader.exact(element.data_start, size)
    return int.from_bytes(data, 'big', signed=signed)


def _webm_ns_to_opus_samples(nanoseconds):
    product = nanoseconds * OPUS_RATE
    if product % _WEBM_NS_PER_SECOND != 0:
        raise OggError('WebM nanosecond value is not exactly aligned to 48 kHz samples')
    return product // _WEBM_NS_PER_SECOND


def _decode_track_timestamp_scale(data):
    if len(data) == 8:
        value = struct.unpack('>d', data)[0]
    elif len(data) == 4:
        value = struct.unpack('>f', data)[0]
    elif 1 <= len(data) <= 8:
        value = float(int.from_bytes(data, 'big', signed=False))
    else:
        raise OggError('invalid TrackTimestampScale')
    if value != 1.0:
        raise OggError('TrackTimestampScale must be 1')
    return 1.0


class _WebmToOggConverter:
    def __init__(self, read_at, length, track_uid, destination):
        if not callable(read_at):
            raise OggError('read_at must be callable')
        if isinstance(length, bool) or not isinstance(length, int) or length <= 0:
            raise OggError('length must be a positive integer')
        if (isinstance(track_uid, bool) or not isinstance(track_uid, int)
                or not (1 <= track_uid <= _WEBM_UINT64_MAX)):
            raise OggError('track_uid must be a non-zero unsigned 64-bit integer')
        if isinstance(destination, os.PathLike):
            destination = os.fspath(destination)
        if isinstance(destination, bytes):
            destination = os.fsdecode(destination)
        if not isinstance(destination, str) or not destination:
            raise OggError('destination must be a non-empty path')
        self.destination = _destination_path(destination)
        self.parent = os.path.dirname(self.destination) or '.'

        self.reader = _WebmRangeReader(read_at, length)
        self.length = length
        self.track_uid = track_uid

        self.workdir = None
        self.staging = None
        self.writer = None

        self.time_scale = 1_000_000
        self.segment_data_start = 0
        self.segment_end = 0
        self.tracks_by_number = {}
        self.selected_track = None
        self.selected_head = None
        self.pre_skip = 0

        self.tracks_pos = None
        self.tracks_end = None
        self.tracks_preloaded = False
        self.seek_track_positions = []

        self.blocks_seen = 0
        self.packets_seen = 0
        self.cum_samples = 0
        self.flushed_samples = 0
        self.pending_block = None
        self.final_discard_samples = 0

    def cleanup(self):
        if self.writer is not None:
            _close_quietly(self.writer)
            self.writer = None
        if self.workdir is not None:
            shutil.rmtree(self.workdir, ignore_errors=True)
            self.workdir = None

    def run(self):
        try:
            self.workdir = tempfile.mkdtemp(
                prefix='.' + os.path.basename(self.destination) + '.webm-',
                dir=self.parent)
            self.staging = os.path.join(self.workdir, 'output.ogg')

            first_cluster = self._parse_segment()

            if self.selected_track is None or self.selected_head is None:
                raise OggError('requested WebM TrackUID is not an A_OPUS track')

            self.writer = _OggFileWriter(
                self.staging, self.selected_head, serial=_WEBM_OUTPUT_SERIAL)
            self.writer.write_tags(_WEBM_OPUS_TAGS)

            self._scan_clusters(first_cluster)
            self._finish_final_block()

            self.writer.close()
            self.writer = None
            self._verify_staging()

            try:
                os.link(self.staging, self.destination)
            except FileExistsError as error:
                raise OggError('destination already exists and must not be overwritten') from error

            shutil.rmtree(self.workdir, ignore_errors=True)
            self.workdir = None
            return None
        except OggError:
            self.cleanup()
            raise
        except OSError as error:
            self.cleanup()
            raise OggError('webm_to_ogg failed while reading or writing') from error
        except Exception as error:
            self.cleanup()
            raise OggError('webm_to_ogg failed while converting the WebM archive') from error

    # -- Segment/metadata parsing -----------------------------------------

    def _parse_segment(self):
        first = _read_webm_element(self.reader, 0, self.length)
        if first.eid == _WEBM_EBML_HEADER_ID:
            segment = _read_webm_element(self.reader, first.data_end, self.length)
        else:
            segment = first

        if segment.eid != _WEBM_SEGMENT_ID:
            raise OggError('WebM archive does not begin with an EBML Header and Segment')
        if segment.data_end != self.length:
            raise OggError('WebM Segment does not cover the complete archive')

        self.segment_data_start = segment.data_start
        self.segment_end = segment.data_end
        segment_data_size = segment.data_end - segment.data_start
        if segment_data_size > WEBM_SEGMENT_LIMIT:
            raise OggError('WebM Segment exceeds the 96 MiB limit')

        position = segment.data_start
        first_cluster = None
        while position < segment.data_end:
            element = _read_webm_element(self.reader, position, segment.data_end)
            if element.eid == _WEBM_SEEKHEAD_ID:
                self._parse_seek_head(element)
            elif element.eid == _WEBM_INFO_ID:
                self._parse_info(element)
            elif element.eid == _WEBM_TRACKS_ID:
                self._parse_tracks(element, preloaded=False)
            elif element.eid == _WEBM_CLUSTER_ID:
                first_cluster = element
                break
            position = element.data_end if element.size_known else segment.data_end

        if self.selected_track is None:
            if not self.seek_track_positions:
                raise OggError('Tracks are missing before the first Cluster and no SeekHead locates them')
            hint_position = self.segment_data_start + self.seek_track_positions[0]
            if not (self.segment_data_start <= hint_position < self.segment_end):
                raise OggError('SeekHead Tracks position is outside the Segment')
            tracks_element = _read_webm_element(
                self.reader, hint_position, self.segment_end)
            if tracks_element.eid != _WEBM_TRACKS_ID:
                raise OggError('SeekHead Tracks position does not point to a Tracks element')
            self._parse_tracks(tracks_element, preloaded=True)

        if self.seek_track_positions:
            actual_position = self.tracks_pos - self.segment_data_start
            if any(position != actual_position for position in self.seek_track_positions):
                raise OggError('SeekHead Tracks position disagrees with the top-level Tracks element')

        return first_cluster

    def _parse_seek_head(self, element):
        position = element.data_start
        while position < element.data_end:
            entry = _read_webm_element(self.reader, position, element.data_end)
            if entry.eid == _WEBM_SEEKENTRY_ID:
                seek_id = None
                seek_position = None
                child_position = entry.data_start
                while child_position < entry.data_end:
                    child = _read_webm_element(
                        self.reader, child_position, entry.data_end)
                    if child.eid == _WEBM_SEEKID_ID:
                        if not child.size_known or child.size > 8:
                            raise OggError('invalid SeekID')
                        seek_id = self.reader.exact(child.data_start, child.size)
                    elif child.eid == _WEBM_SEEKPOSITION_ID:
                        seek_position = _read_webm_uint(self.reader, child)
                    child_position = child.data_end if child.size_known else entry.data_end
                if seek_id == _WEBM_TRACKS_ID:
                    if seek_position is None:
                        raise OggError('SeekHead Tracks entry has no position')
                    self.seek_track_positions.append(seek_position)
            position = entry.data_end if entry.size_known else element.data_end

    def _parse_info(self, element):
        position = element.data_start
        while position < element.data_end:
            child = _read_webm_element(self.reader, position, element.data_end)
            if child.eid == _WEBM_TIMESTAMP_SCALE_ID:
                scale = _read_webm_uint(self.reader, child)
                if scale == 0:
                    raise OggError('TimestampScale must be non-zero')
                self.time_scale = scale
            position = child.data_end if child.size_known else element.data_end

    def _parse_track_entry(self, element):
        track = {
            'number': None,
            'uid': None,
            'type': None,
            'codec_id': None,
            'private_offset': None,
            'private_length': 0,
            'codec_delay': 0,
            'timestamp_scale': 1.0,
            'track_offset': 0,
            'content_encodings': False,
        }
        position = element.data_start
        while position < element.data_end:
            child = _read_webm_element(self.reader, position, element.data_end)
            if child.eid == _WEBM_TRACK_NUMBER_ID:
                track['number'] = _read_webm_uint(self.reader, child)
            elif child.eid == _WEBM_TRACK_UID_ID:
                track['uid'] = _read_webm_uint(self.reader, child)
            elif child.eid == _WEBM_TRACK_TYPE_ID:
                track['type'] = _read_webm_uint(self.reader, child)
            elif child.eid == _WEBM_CODEC_ID_ID:
                if not child.size_known or not (1 <= child.size <= 64):
                    raise OggError('invalid WebM CodecID')
                track['codec_id'] = self.reader.exact(child.data_start, child.size)
            elif child.eid == _WEBM_CODEC_PRIVATE_ID:
                if not child.size_known:
                    raise OggError('CodecPrivate has unknown size')
                track['private_offset'] = child.data_start
                track['private_length'] = child.size
            elif child.eid == _WEBM_CODEC_DELAY_ID:
                track['codec_delay'] = _read_webm_uint(self.reader, child)
            elif child.eid == _WEBM_TRACK_TIMESTAMP_SCALE_ID:
                if not child.size_known or child.size > 8:
                    raise OggError('invalid TrackTimestampScale')
                scale_data = self.reader.exact(child.data_start, child.size)
                track['timestamp_scale'] = _decode_track_timestamp_scale(scale_data)
            elif child.eid == _WEBM_TRACK_OFFSET_ID:
                track['track_offset'] = _read_webm_uint(self.reader, child, signed=True)
            elif child.eid == _WEBM_CONTENT_ENCODINGS_ID:
                track['content_encodings'] = True
            position = child.data_end if child.size_known else element.data_end
        return track

    def _parse_tracks(self, element, *, preloaded):
        if self.tracks_pos is not None:
            raise OggError('multiple top-level Tracks elements')
        self.tracks_pos = element.pos
        self.tracks_end = element.data_end
        self.tracks_preloaded = preloaded

        by_number = {}
        by_uid = {}
        track_count = 0
        position = element.data_start
        while position < element.data_end:
            child = _read_webm_element(self.reader, position, element.data_end)
            if child.eid == _WEBM_TRACKENTRY_ID:
                track_count += 1
                if track_count > WEBM_TRACK_LIMIT:
                    raise OggError('WebM archive contains more than four tracks')
                track = self._parse_track_entry(child)
                if track['number'] is None or track['number'] == 0:
                    raise OggError('a TrackEntry has no valid TrackNumber')
                if track['uid'] is None or track['uid'] == 0:
                    raise OggError('a TrackEntry has no valid TrackUID')
                if track['number'] in by_number or track['uid'] in by_uid:
                    raise OggError('WebM TrackNumber and TrackUID values must be unique')
                by_number[track['number']] = track
                by_uid[track['uid']] = track
            position = child.data_end if child.size_known else element.data_end

        if not by_uid:
            raise OggError('WebM Tracks element contains no tracks')
        self.tracks_by_number = by_number
        selected = by_uid.get(self.track_uid)
        if selected is None:
            raise OggError('requested WebM TrackUID was not found')
        if selected['codec_id'] != b'A_OPUS':
            raise OggError('requested WebM track is not A_OPUS')
        if selected['content_encodings']:
            raise OggError('selected Opus track has content encoding')
        if selected['track_offset'] != 0:
            raise OggError('selected Opus track has a non-zero TrackOffset')
        if selected['timestamp_scale'] != 1.0:
            raise OggError('selected Opus TrackTimestampScale must be 1')
        if selected['private_length'] != 19 or selected['private_offset'] is None:
            raise OggError('selected A_OPUS CodecPrivate must be a 19-byte OpusHead')

        head = self.reader.exact(selected['private_offset'], 19)
        pre_skip = _parse_opus_head(head)
        codec_delay_samples = _webm_ns_to_opus_samples(selected['codec_delay'])
        if codec_delay_samples != pre_skip:
            raise OggError('WebM CodecDelay does not correspond to the OpusHead pre-skip')

        self.selected_track = selected
        self.selected_head = head
        self.pre_skip = pre_skip

    # -- Cluster/Block parsing ---------------------------------------------

    def _scan_clusters(self, first_cluster):
        cluster = first_cluster
        while cluster is not None:
            cluster_limit = cluster.data_end if cluster.size_known else self.segment_end
            # An unknown-size Cluster immediately followed by the SeekHead-located
            # Tracks element ends at that real Tracks element's first ID octet.
            if (not cluster.size_known and self.tracks_preloaded
                    and cluster.pos < self.tracks_pos <= self.segment_end):
                cluster_limit = self.tracks_pos

            self._process_cluster(cluster, cluster_limit)

            position = cluster_limit
            cluster = None
            while position < self.segment_end:
                if self.tracks_preloaded and position == self.tracks_pos:
                    position = self.tracks_end
                    continue
                element = _read_webm_element(self.reader, position, self.segment_end)
                if element.eid == _WEBM_CLUSTER_ID:
                    cluster = element
                    break
                position = element.data_end if element.size_known else self.segment_end

    def _process_cluster(self, cluster, limit):
        position = cluster.data_start
        cluster_timestamp = None
        while position < limit:
            child = _read_webm_element(self.reader, position, limit)
            if child.eid == _WEBM_CLUSTER_TIMESTAMP_ID:
                cluster_timestamp = _read_webm_uint(self.reader, child)
            elif child.eid == _WEBM_SIMPLE_BLOCK_ID:
                self.blocks_seen += 1
                if self.blocks_seen > WEBM_BLOCK_LIMIT:
                    raise OggError('WebM archive contains more than 32768 Blocks')
                self._handle_simple_block(child, cluster_timestamp)
            elif child.eid == _WEBM_BLOCK_GROUP_ID:
                self.blocks_seen += 1
                if self.blocks_seen > WEBM_BLOCK_LIMIT:
                    raise OggError('WebM archive contains more than 32768 Blocks')
                self._handle_block_group(child, cluster_timestamp)
            position = child.data_end if child.size_known else limit

    def _read_block_header(self, data_start, data_end):
        first = self.reader.exact(data_start, 1)[0]
        track_width = _webm_vint_width(first)
        header_length = track_width + 3
        if data_start + header_length > data_end:
            raise OggError('truncated WebM Block header')
        raw = bytes((first,))
        if track_width > 1:
            raw += self.reader.exact(data_start + 1, track_width - 1)
        track_number = _decode_webm_vint(raw)
        metadata = self.reader.exact(data_start + track_width, 3)
        block_timecode = struct.unpack('>h', metadata[:2])[0]
        flags = metadata[2]
        return track_number, header_length, block_timecode, flags

    def _handle_simple_block(self, element, cluster_timestamp):
        track_number, header_length, block_timecode, flags = self._read_block_header(
            element.data_start, element.data_end)
        if track_number != self.selected_track['number']:
            return
        if cluster_timestamp is None:
            raise OggError('Cluster is missing its Timestamp')
        self._flush_pending_nonfinal()
        block = self._build_selected_block(
            element.data_start, element.data_end, header_length, flags,
            track_number, cluster_timestamp, block_timecode, 0, False)
        self.pending_block = block

    def _handle_block_group(self, group, cluster_timestamp):
        block_element = None
        discard_ns = 0
        discard_present = False
        discard_count = 0
        position = group.data_start
        while position < group.data_end:
            child = _read_webm_element(self.reader, position, group.data_end)
            if child.eid == _WEBM_BLOCK_ID:
                if block_element is not None:
                    raise OggError('a BlockGroup contains more than one Block')
                block_element = child
            elif child.eid == _WEBM_DISCARD_PADDING_ID:
                discard_count += 1
                if discard_count > 1:
                    raise OggError('a BlockGroup contains more than one DiscardPadding')
                discard_ns = _read_webm_uint(self.reader, child, signed=True)
                discard_present = True
            position = child.data_end if child.size_known else group.data_end

        if block_element is None:
            raise OggError('BlockGroup is missing its Block')
        track_number, header_length, block_timecode, flags = self._read_block_header(
            block_element.data_start, block_element.data_end)
        if track_number != self.selected_track['number']:
            return
        if cluster_timestamp is None:
            raise OggError('Cluster is missing its Timestamp')
        self._flush_pending_nonfinal()
        block = self._build_selected_block(
            block_element.data_start, block_element.data_end, header_length, flags,
            track_number, cluster_timestamp, block_timecode,
            discard_ns, discard_present)
        self.pending_block = block

    def _check_block_timeline(self, absolute_tick):
        sample_numerator = absolute_tick * self.time_scale * OPUS_RATE
        expected_numerator = self.cum_samples * _WEBM_NS_PER_SECOND
        # One Segment tick spans time_scale nanoseconds; half a tick is the
        # permitted integer-timestamp quantization error.
        tolerance_numerator = self.time_scale * (OPUS_RATE // 2)
        if abs(sample_numerator - expected_numerator) > tolerance_numerator:
            raise OggError('WebM Block timestamp does not match the accumulated Opus timeline')

    def _lacing_ranges(self, data_start, header_length, data_end, mode):
        table_position = data_start + header_length
        if table_position >= data_end:
            raise OggError('truncated WebM lacing header')

        if mode == 0:
            length = data_end - table_position
            if not (1 <= length <= OPUS_AUDIO_PACKET_LIMIT):
                raise OggError('WebM no-lacing packet has an invalid length')
            return [(table_position, length)]

        count = self.reader.exact(table_position, 1)[0] + 1
        if not (1 <= count <= WEBM_PACKETS_PER_BLOCK_LIMIT):
            raise OggError('WebM Block declares more than eight Opus packets')
        position = table_position + 1

        if mode == 2:  # Fixed-size lacing.
            frame_start = position
            total_length = data_end - frame_start
            if total_length <= 0 or total_length % count:
                raise OggError('invalid fixed-size WebM lacing')
            frame_length = total_length // count
            if not (1 <= frame_length <= OPUS_AUDIO_PACKET_LIMIT):
                raise OggError('fixed-size WebM packet has an invalid length')
            return [(frame_start + index * frame_length, frame_length)
                    for index in range(count)]

        if mode == 1:  # Xiph lacing: sizes of all but the last packet.
            known_lengths = []
            for _ in range(count - 1):
                size = 0
                while True:
                    if position >= data_end:
                        raise OggError('truncated Xiph lacing table')
                    octet = self.reader.exact(position, 1)[0]
                    position += 1
                    size += octet
                    if size > OPUS_AUDIO_PACKET_LIMIT:
                        raise OggError('WebM laced Opus packet exceeds 4096 bytes')
                    if octet != 255:
                        break
                known_lengths.append(size)

            frame_start = position
            last_length = data_end - frame_start - sum(known_lengths)
            if not (1 <= last_length <= OPUS_AUDIO_PACKET_LIMIT):
                raise OggError('invalid last Xiph-laced Opus packet length')
            ranges = []
            cursor = frame_start
            for length in known_lengths:
                ranges.append((cursor, length))
                cursor += length
            ranges.append((cursor, last_length))
            if cursor + last_length != data_end:
                raise OggError('Xiph lacing frame boundary mismatch')
            return ranges

        if mode == 3:  # EBML lacing.
            first_value, width = self._read_lacing_vint(position, data_end)
            position += width
            if not (1 <= first_value <= OPUS_AUDIO_PACKET_LIMIT):
                raise OggError('invalid EBML-laced first packet length')
            known_lengths = [first_value]
            previous = first_value

            for _ in range(count - 2):
                unsigned_value, width = self._read_lacing_vint(position, data_end)
                position += width
                bias = (1 << (7 * width - 1)) - 1
                delta = unsigned_value - bias
                current = previous + delta
                if not (1 <= current <= OPUS_AUDIO_PACKET_LIMIT):
                    raise OggError('invalid EBML-laced Opus packet length')
                known_lengths.append(current)
                previous = current

            frame_start = position
            last_length = data_end - frame_start - sum(known_lengths)
            if not (1 <= last_length <= OPUS_AUDIO_PACKET_LIMIT):
                raise OggError('invalid last EBML-laced Opus packet length')
            ranges = []
            cursor = frame_start
            for length in known_lengths:
                ranges.append((cursor, length))
                cursor += length
            ranges.append((cursor, last_length))
            if cursor + last_length != data_end:
                raise OggError('EBML lacing frame boundary mismatch')
            return ranges

        raise OggError('unsupported WebM lacing mode')

    def _read_lacing_vint(self, position, end):
        if position >= end:
            raise OggError('truncated EBML lacing size')
        first = self.reader.exact(position, 1)[0]
        width = _webm_vint_width(first)
        if position + width > end:
            raise OggError('truncated EBML lacing size')
        raw = bytes((first,))
        if width > 1:
            raw += self.reader.exact(position + 1, width - 1)
        return _decode_webm_vint(raw), width

    def _build_selected_block(self, data_start, data_end, header_length, flags,
                              track_number, cluster_timestamp, block_timecode,
                              discard_ns, discard_present):
        lacing_mode = (flags & 0x06) >> 1
        absolute_tick = cluster_timestamp + block_timecode
        self._check_block_timeline(absolute_tick)

        ranges = self._lacing_ranges(
            data_start, header_length, data_end, lacing_mode)
        packets = []
        durations = []
        for offset, length in ranges:
            if self.packets_seen >= WEBM_PACKET_LIMIT:
                raise OggError('selected WebM track contains more than 4092 Opus packets')
            packet = self.reader.exact(offset, length)
            duration = _opus_packet_duration(packet)
            self.packets_seen += 1
            packets.append(packet)
            durations.append(duration)

        self.cum_samples += sum(durations)
        discard_samples = 0
        if discard_present:
            discard_samples = _webm_ns_to_opus_samples(discard_ns)

        return _WebmBlock(track_number, absolute_tick, packets, durations,
                          discard_ns, discard_present, discard_samples)

    # -- Output sequencing and publication ---------------------------------

    def _write_block(self, block, final, discard_samples=0):
        base = self.flushed_samples
        for index, (packet, duration) in enumerate(zip(block.packets, block.durations)):
            end_sample = base + duration
            is_last_packet = index == len(block.packets) - 1
            if final and is_last_packet:
                granule = self.cum_samples - discard_samples
                eos = True
            else:
                granule = end_sample
                eos = False
            self.writer.write_audio_packet(packet, granule, eos)
            base = end_sample
        self.flushed_samples = base

    def _flush_pending_nonfinal(self):
        if self.pending_block is None:
            return
        block = self.pending_block
        if block.discard_present and block.discard_samples != 0:
            raise OggError('DiscardPadding is allowed only on the final selected Block')
        self._write_block(block, False)
        self.pending_block = None

    def _finish_final_block(self):
        block = self.pending_block
        if block is None:
            raise OggError('WebM selected track contains no complete Opus packets')

        discard_samples = 0
        if block.discard_present and block.discard_ns != 0:
            if block.discard_ns < 0 or block.discard_samples <= 0:
                raise OggError('final DiscardPadding must be positive')
            discard_samples = block.discard_samples
            if discard_samples > block.last_duration:
                raise OggError('DiscardPadding exceeds the final Opus packet duration')

        eos_granule = self.cum_samples - discard_samples
        if eos_granule <= self.pre_skip:
            raise OggError('converted WebM Opus track has no audible sample after pre-skip and trim')

        self.final_discard_samples = discard_samples
        self._write_block(block, True, discard_samples)
        self.pending_block = None

    def _verify_staging(self):
        size = os.path.getsize(self.staging)
        with open(self.staging, 'rb') as handle:
            def file_read_at(offset, read_size):
                handle.seek(offset)
                return handle.read(read_size)

            volume = _scan_opus_volume(_ArchiveReader(file_read_at), size)

        if volume.head != self.selected_head:
            raise OggError('rendered Ogg OpusHead does not preserve the WebM CodecPrivate')
        if volume.tags != _WEBM_OPUS_TAGS:
            raise OggError('rendered Ogg OpusTags are invalid or incomplete')
        if volume.audio_count != self.packets_seen:
            raise OggError('rendered Ogg packet count does not match the WebM track')
        expected_eos = self.cum_samples - self.final_discard_samples
        if volume.eos_granule != expected_eos:
            raise OggError('rendered Ogg EOS timestamp does not match the WebM timeline')


def webm_to_ogg(read_at, length, track_uid, destination):
    """Losslessly remux the selected WebM ``TrackUID`` into one Ogg Opus file.

    The source is parsed through the random-access ``read_at`` interface.  The
    selected Opus packets are preserved byte-for-byte and ordered by their
    WebM Block/lacing sequence.  Timestamps are validated against the Opus
    packet durations, the OpusHead pre-skip/CodecDelay pair and the final
    DiscardPadding.  The destination is published only after the complete
    source and the rendered Ogg volume have been checked.  Any format,
    timeline or I/O failure raises :class:`OggError`, removes the private
    staging area and leaves an existing destination untouched.
    """
    return _WebmToOggConverter(read_at, length, track_uid, destination).run()
