using System;
using System.Buffers;
using System.Text;

namespace SlidingRank.FastOps
{
    /// <summary>
    /// Быстрые операции над строками с ASCII fast-path и Span без аллокаций.
    /// </summary>
    public static class AsciiStringOps
    {
        /// <summary>Проверка,что строка целиком ASCII (char <= 0x7F).</summary>
        public static bool IsAscii(ReadOnlySpan<char> s)
        {
            for (int i = 0; i < s.Length; i++)
                if (s[i] > 0x7F) return false;
            return true;
        }

        /// <summary>
        /// Быстрый Trim по ASCII whitespace. Для non-ASCII fallback на стандартный Trim().
        /// </summary>
        public static string TrimAsciiFast(string s)
        {
            if (s == null) throw new ArgumentNullException(nameof(s));
            var span = s.AsSpan();

            if (!IsAscii(span))
                return s.Trim();

            int start = 0;
            int end = span.Length - 1;

            // ASCII whitespace set in AsciiTables covers common whitespace
            while (start <= end && IsWhite(span[start])) start++;
            while (end >= start && IsWhite(span[end])) end--;

            if (start == 0 && end == span.Length - 1) return s;
            if (start > end) return string.Empty;

            return s.Substring(start, end - start + 1);

            static bool IsWhite(char c) => c <= 0x7F && AsciiTables.IsWhitespace((byte)c);
        }

        /// <summary>
        /// Быстрый ASCII ToLower. Если строка содержит non-ASCII,использует invariant ToLower.
        /// </summary>
        public static string ToLowerAsciiFast(string s)
        {
            if (s == null) throw new ArgumentNullException(nameof(s));
            var span = s.AsSpan();

            if (!IsAscii(span))
                return s.ToLowerInvariant();

            // rent char buffer to avoid large stackalloc
            char[] rented = ArrayPool<char>.Shared.Rent(span.Length);
            try
            {
                for (int i = 0; i < span.Length; i++)
                {
                    byte b = (byte)span[i];
                    rented[i] = (char)AsciiTables.ToLower[b];
                }
                return new string(rented, 0, span.Length);
            }
            finally
            {
                ArrayPool<char>.Shared.Return(rented);
            }
        }

        /// <summary>
        /// Быстрый ASCII ToUpper. Если строка содержит non-ASCII,использует invariant ToUpper.
        /// </summary>
        public static string ToUpperAsciiFast(string s)
        {
            if (s == null) throw new ArgumentNullException(nameof(s));
            var span = s.AsSpan();

            if (!IsAscii(span))
                return s.ToUpperInvariant();

            char[] rented = ArrayPool<char>.Shared.Rent(span.Length);
            try
            {
                for (int i = 0; i < span.Length; i++)
                {
                    byte b = (byte)span[i];
                    rented[i] = (char)AsciiTables.ToUpper[b];
                }
                return new string(rented, 0, span.Length);
            }
            finally
            {
                ArrayPool<char>.Shared.Return(rented);
            }
        }

        /// <summary>
        /// Парсинг HEX (ASCII) в bytes без аллокаций результата (пишет в destination).
        /// Возвращает число записанных байт или -1 при ошибке.
        /// </summary>
        public static int TryDecodeHex(ReadOnlySpan<char> hex, Span<byte> destination)
        {
            // allow optional 0x prefix
            int i = 0;
            if (hex.Length >= 2 && hex[0] == '0' && (hex[1] == 'x' || hex[1] == 'X'))
                i = 2;

            int n = hex.Length - i;
            if ((n & 1) != 0) return -1;

            int outLen = n / 2;
            if (destination.Length < outLen) return -1;

            int outPos = 0;
            for (; i < hex.Length; i += 2)
            {
                char c1 = hex[i];
                char c2 = hex[i + 1];

                if (c1 > 0xFF || c2 > 0xFF) return -1;

                int h1 = AsciiTables.HexValue((byte)c1);
                int h2 = AsciiTables.HexValue((byte)c2);
                if (h1 < 0 || h2 < 0) return -1;

                destination[outPos++] = (byte)((h1 << 4) | h2);
            }

            return outLen;
        }

        /// <summary>
        /// Энкодинг bytes в HEX (lowercase) в destination.
        /// Возвращает число символов или -1 если destination мал.
        /// </summary>
        public static int EncodeHexLower(ReadOnlySpan<byte> data, Span<char> destination)
        {
            int needed = data.Length * 2;
            if (destination.Length < needed) return -1;

            const string hex = "0123456789abcdef";
            int j = 0;
            for (int i = 0; i < data.Length; i++)
            {
                byte b = data[i];
                destination[j++] = hex[b >> 4];
                destination[j++] = hex[b & 0xF];
            }
            return needed;
        }
    }
}
