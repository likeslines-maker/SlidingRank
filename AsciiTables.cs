using System;

namespace SlidingRank.FastOps
{
    /// <summary>
    /// ASCII таблицы (0..255) для классификации и преобразований.
    /// Быстро и без ветвлений:finite-domain lookup.
    /// </summary>
    public static class AsciiTables
    {
        // bit flags
        private const byte IsWhite = 1 << 0;
        private const byte IsDigit = 1 << 1;
        private const byte IsAlpha = 1 << 2;
        private const byte IsUpper = 1 << 3;
        private const byte IsLower = 1 << 4;
        private const byte IsHex = 1 << 5;

        private static readonly byte[] _flags = new byte[256];
        private static readonly byte[] _toLower = new byte[256];
        private static readonly byte[] _toUpper = new byte[256];
        private static readonly sbyte[] _hexValue = new sbyte[256];

        public static ReadOnlySpan<byte> Flags => _flags;
        public static ReadOnlySpan<byte> ToLower => _toLower;
        public static ReadOnlySpan<byte> ToUpper => _toUpper;

        /// <summary>Hex digit value for ASCII char; -1 if not hex.</summary>
        public static int HexValue(byte c) => _hexValue[c];

        static AsciiTables()
        {
            for (int i = 0; i < 256; i++)
            {
                _toLower[i] = (byte)i;
                _toUpper[i] = (byte)i;
                _hexValue[i] = -1;
            }

            // whitespace:space,tab,cr,lf,vt,ff
            MarkWhite((byte)' ');
            MarkWhite((byte)'\t');
            MarkWhite((byte)'\r');
            MarkWhite((byte)'\n');
            MarkWhite((byte)'\v');
            MarkWhite((byte)'\f');

            // digits
            for (byte c = (byte)'0'; c <= (byte)'9'; c++)
            {
                _flags[c] |= IsDigit | IsHex;
                _hexValue[c] = (sbyte)(c - (byte)'0');
            }

            // alpha
            for (byte c = (byte)'A'; c <= (byte)'Z'; c++)
            {
                _flags[c] |= IsAlpha | IsUpper;
                _toLower[c] = (byte)(c + 32); // 'A'->'a'
            }
            for (byte c = (byte)'a'; c <= (byte)'z'; c++)
            {
                _flags[c] |= IsAlpha | IsLower;
                _toUpper[c] = (byte)(c - 32); // 'a'->'A'
            }

            // hex A-F / a-f
            for (byte c = (byte)'A'; c <= (byte)'F'; c++)
            {
                _flags[c] |= IsHex;
                _hexValue[c] = (sbyte)(10 + (c - (byte)'A'));
            }
            for (byte c = (byte)'a'; c <= (byte)'f'; c++)
            {
                _flags[c] |= IsHex;
                _hexValue[c] = (sbyte)(10 + (c - (byte)'a'));
            }
        }

        private static void MarkWhite(byte c) => _flags[c] |= IsWhite;

        public static bool IsWhitespace(byte c) => (_flags[c] & IsWhite) != 0;
        public static bool IsDigitAscii(byte c) => (_flags[c] & IsDigit) != 0;
        public static bool IsAlphaAscii(byte c) => (_flags[c] & IsAlpha) != 0;
        public static bool IsUpperAscii(byte c) => (_flags[c] & IsUpper) != 0;
        public static bool IsLowerAscii(byte c) => (_flags[c] & IsLower) != 0;
        public static bool IsHexAscii(byte c) => (_flags[c] & IsHex) != 0;
    }
}
