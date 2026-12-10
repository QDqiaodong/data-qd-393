"""Assemble bounded packets from CRC-checked Ogg pages."""

import struct
import zlib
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
