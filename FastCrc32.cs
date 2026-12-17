using System;
using System.Buffers.Binary;

namespace SlidingRank.Crypto
{
    /// <summary>
    /// CRC32 (IEEE 802.3) table-based,slicing-by-8.
    /// Быстрый и предсказуемый по времени.
    /// </summary>
    public static class FastCrc32
    {
        // reversed polynomial for CRC-32/ISO-HDLC (IEEE)
        private const uint Poly = 0xEDB88320u;

        // tables[0..7][0..255]
        private static readonly uint[][] _tables = BuildSlicingBy8Tables(Poly);

        /// <summary>
        /// Compute CRC32 of data with optional seed (seed=0 typically).
        /// Matches standard CRC32 when seed=0.
        /// </summary>
        public static uint Compute(ReadOnlySpan<byte> data, uint seed = 0)
        {
            // standard init:~seed
            uint crc = ~seed;

            int i = 0;
            int len = data.Length;

            // process 8 bytes at a time
            while (len - i >= 8)
            {
                ulong block = BinaryPrimitives.ReadUInt64LittleEndian(data.Slice(i, 8));
                uint low = (uint)block;
                uint high = (uint)(block >> 32);

                crc ^= low;

                // zlib-like slicing-by-8 combine
                crc =
                _tables[7][crc & 0xFF] ^
                _tables[6][(crc >> 8) & 0xFF] ^
                _tables[5][(crc >> 16) & 0xFF] ^
                _tables[4][(crc >> 24)] ^
                _tables[3][high & 0xFF] ^
                _tables[2][(high >> 8) & 0xFF] ^
                _tables[1][(high >> 16) & 0xFF] ^
                _tables[0][(high >> 24)];

                i += 8;
            }

            // remaining bytes
            for (; i < len; i++)
            {
                crc = _tables[0][(crc ^ data[i]) & 0xFF] ^ (crc >> 8);
            }

            return ~crc;
        }

        /// <summary>
        /// Update CRC incrementally:crcPrev is previous CRC32 (not inverted).
        /// </summary>
        public static uint Append(uint crcPrev, ReadOnlySpan<byte> data)
        {
            // Compute() uses seed and does ~seed internally.
            // If crcPrev is "final" (non-inverted),then seed should be crcPrev.
            return Compute(data, seed: crcPrev);
        }

        private static uint[][] BuildSlicingBy8Tables(uint poly)
        {
            // table[0] = standard 256 table
            var t0 = new uint[256];
            for (uint i = 0; i < 256; i++)
            {
                uint c = i;
                for (int k = 0; k < 8; k++)
                    c = (c & 1) != 0 ? (c >> 1) ^ poly : (c >> 1);
                t0[i] = c;
            }

            var tables = new uint[8][];
            tables[0] = t0;

            // derive t1..t7
            for (int n = 1; n < 8; n++)
            {
                var tn = new uint[256];
                for (int i = 0; i < 256; i++)
                {
                    uint c = tables[n - 1][i];
                    tn[i] = (c >> 8) ^ tables[0][c & 0xFF];
                }
                tables[n] = tn;
            }

            return tables;
        }
    }
}
