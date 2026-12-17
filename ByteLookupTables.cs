using System;

namespace SlidingRank.FastOps
{
    /// <summary>
    /// Таблицы для byte-домена (0..255):popcount,reverse bits и пр.
    /// Табличный принцип:finite-domain lookup.
    /// </summary>
    public static class ByteLookupTables
    {
        public static ReadOnlySpan<byte> PopCount256 => _popCount256;
        public static ReadOnlySpan<byte> ReverseBits256 => _reverseBits256;

        private static readonly byte[] _popCount256 = new byte[256];
        private static readonly byte[] _reverseBits256 = new byte[256];

        static ByteLookupTables()
        {
            for (int i = 0; i < 256; i++)
            {
                _popCount256[i] = (byte)PopCountSlow((byte)i);
                _reverseBits256[i] = ReverseBitsSlow((byte)i);
            }
        }

        private static int PopCountSlow(byte x)
        {
            int c = 0;
            while (x != 0) { x &= (byte)(x - 1); c++; }
            return c;
        }

        private static byte ReverseBitsSlow(byte x)
        {
            byte r = 0;
            for (int i = 0; i < 8; i++)
            {
                r = (byte)((r << 1) | (x & 1));
                x >>= 1;
            }
            return r;
        }
    }
}
