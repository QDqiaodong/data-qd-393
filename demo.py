from io import BytesIO

from ogg import OggError, packets
from sample import sample


def main():
    data = sample()
    received = list(packets(BytesIO(data)))
    assert [packet.data for packet in received] == [b'aux', b'A' * 255 + b'first', b'', b'OK']
    print('Packet (serial, bytes, granule):', [(p.serial, len(p.data), p.granule) for p in received])
    damaged = packets(BytesIO(data[:-1] + b'!'))
    assert next(damaged).data == b'aux'
    try:
        next(damaged)
    except OggError as error:
        print('Keeping completed aux packet:', error)
    else:
        raise AssertionError('corrupt page accepted')


if __name__ == '__main__':
    main()
