using System;

namespace SlidingRank.FastOps
{
    /// <summary>
    /// Быстрый парсер целых чисел из UTF-8/ASCII (ReadOnlySpan<byte>) без аллокаций.
    /// Поддержка:leading/trailing ASCII whitespace,знак +/-.
    /// Семантика как у int.Parse/long.Parse (trunc not relevant; integers only).
    /// </summary>
    public static class Utf8NumberParser
    {
        // =========================
        // Public API (full-span)
        // =========================

        public static bool TryParseInt32(
        ReadOnlySpan<byte> s,
        out int value,
        bool allowLeadingWhitespace = true,
        bool allowTrailingWhitespace = true)
        {
            return TryParseInt32Core(s, out value, out _, allowLeadingWhitespace, allowTrailingWhitespace, requireFullConsumption: true);
        }

        public static bool TryParseInt64(
        ReadOnlySpan<byte> s,
        out long value,
        bool allowLeadingWhitespace = true,
        bool allowTrailingWhitespace = true)
        {
            return TryParseInt64Core(s, out value, out _, allowLeadingWhitespace, allowTrailingWhitespace, requireFullConsumption: true);
        }

        public static bool TryParseUInt32(
        ReadOnlySpan<byte> s,
        out uint value,
        bool allowLeadingWhitespace = true,
        bool allowTrailingWhitespace = true)
        {
            return TryParseUInt32Core(s, out value, out _, allowLeadingWhitespace, allowTrailingWhitespace, requireFullConsumption: true);
        }

        public static bool TryParseUInt64(
        ReadOnlySpan<byte> s,
        out ulong value,
        bool allowLeadingWhitespace = true,
        bool allowTrailingWhitespace = true)
        {
            return TryParseUInt64Core(s, out value, out _, allowLeadingWhitespace, allowTrailingWhitespace, requireFullConsumption: true);
        }

        // =========================
        // Public API (prefix parse)
        // Useful for CSV/token streams:
        // parses number prefix and returns bytesConsumed.
        // =========================

        public static bool TryParseInt32Prefix(
        ReadOnlySpan<byte> s,
        out int value,
        out int bytesConsumed,
        bool allowLeadingWhitespace = true)
        {
            return TryParseInt32Core(s, out value, out bytesConsumed, allowLeadingWhitespace, allowTrailingWhitespace: false, requireFullConsumption: false);
        }

        public static bool TryParseInt64Prefix(
        ReadOnlySpan<byte> s,
        out long value,
        out int bytesConsumed,
        bool allowLeadingWhitespace = true)
        {
            return TryParseInt64Core(s, out value, out bytesConsumed, allowLeadingWhitespace, allowTrailingWhitespace: false, requireFullConsumption: false);
        }

        public static bool TryParseUInt32Prefix(
        ReadOnlySpan<byte> s,
        out uint value,
        out int bytesConsumed,
        bool allowLeadingWhitespace = true)
        {
            return TryParseUInt32Core(s, out value, out bytesConsumed, allowLeadingWhitespace, allowTrailingWhitespace: false, requireFullConsumption: false);
        }

        public static bool TryParseUInt64Prefix(
        ReadOnlySpan<byte> s,
        out ulong value,
        out int bytesConsumed,
        bool allowLeadingWhitespace = true)
        {
            return TryParseUInt64Core(s, out value, out bytesConsumed, allowLeadingWhitespace, allowTrailingWhitespace: false, requireFullConsumption: false);
        }

        // =========================
        // Implementation
        // =========================

        private static bool TryParseInt32Core(
        ReadOnlySpan<byte> s,
        out int value,
        out int bytesConsumed,
        bool allowLeadingWhitespace,
        bool allowTrailingWhitespace,
        bool requireFullConsumption)
        {
            value = 0;
            bytesConsumed = 0;

            int i = 0;
            int n = s.Length;

            if (allowLeadingWhitespace)
            {
                while (i < n && AsciiTables.IsWhitespace(s[i])) i++;
            }

            if (i >= n) return false;

            bool neg = false;
            byte c = s[i];
            if (c == (byte)'-') { neg = true; i++; }
            else if (c == (byte)'+') { i++; }

            if (i >= n) return false;

            // Parse digits using negative accumulation to handle int.MinValue safely.
            // resultNeg stays <= 0.
            int resultNeg = 0;

            // At least one digit required
            byte d0 = s[i];
            if ((uint)(d0 - (byte)'0') > 9) return false;

            // overflow guards:
            // For negative accumulation:
            // before:resultNeg
            // next:resultNeg = resultNeg*10 - digit
            // must stay >= int.MinValue
            const int MinDiv10 = int.MinValue / 10; // -214748364
            const int MinMod10 = -(int.MinValue % 10); // 8 (because int.MinValue%10 == -8)

            while (i < n)
            {
                byte ch = s[i];
                int digit = ch - (byte)'0';
                if ((uint)digit > 9) break;

                if (resultNeg < MinDiv10) return false;
                resultNeg *= 10;

                // resultNeg - digit >= int.MinValue
                if (resultNeg < int.MinValue + digit) return false;

                resultNeg -= digit;
                i++;
            }

            if (allowTrailingWhitespace)
            {
                while (i < n && AsciiTables.IsWhitespace(s[i])) i++;
            }

            bytesConsumed = i;

            if (requireFullConsumption && i != n)
                return false;

            if (!neg)
            {
                // positive value = -resultNeg; must not exceed int.MaxValue
                if (resultNeg == int.MinValue) return false;
                value = -resultNeg;
            }
            else
            {
                value = resultNeg;
            }

            return true;
        }

        private static bool TryParseInt64Core(
        ReadOnlySpan<byte> s,
        out long value,
        out int bytesConsumed,
        bool allowLeadingWhitespace,
        bool allowTrailingWhitespace,
        bool requireFullConsumption)
        {
            value = 0;
            bytesConsumed = 0;

            int i = 0;
            int n = s.Length;

            if (allowLeadingWhitespace)
            {
                while (i < n && AsciiTables.IsWhitespace(s[i])) i++;
            }

            if (i >= n) return false;

            bool neg = false;
            byte c = s[i];
            if (c == (byte)'-') { neg = true; i++; }
            else if (c == (byte)'+') { i++; }

            if (i >= n) return false;

            long resultNeg = 0;

            byte d0 = s[i];
            if ((uint)(d0 - (byte)'0') > 9) return false;

            const long MinDiv10 = long.MinValue / 10; // -922337203685477580
                                                      // long.MinValue%10 == -8
            while (i < n)
            {
                byte ch = s[i];
                int digit = ch - (byte)'0';
                if ((uint)digit > 9) break;

                if (resultNeg < MinDiv10) return false;
                resultNeg *= 10;

                if (resultNeg < long.MinValue + digit) return false;
                resultNeg -= digit;
                i++;
            }

            if (allowTrailingWhitespace)
            {
                while (i < n && AsciiTables.IsWhitespace(s[i])) i++;
            }

            bytesConsumed = i;

            if (requireFullConsumption && i != n)
                return false;

            if (!neg)
            {
                if (resultNeg == long.MinValue) return false;
                value = -resultNeg;
            }
            else
            {
                value = resultNeg;
            }

            return true;
        }

        private static bool TryParseUInt32Core(
        ReadOnlySpan<byte> s,
        out uint value,
        out int bytesConsumed,
        bool allowLeadingWhitespace,
        bool allowTrailingWhitespace,
        bool requireFullConsumption)
        {
            value = 0;
            bytesConsumed = 0;

            int i = 0;
            int n = s.Length;

            if (allowLeadingWhitespace)
            {
                while (i < n && AsciiTables.IsWhitespace(s[i])) i++;
            }

            if (i >= n) return false;

            byte c = s[i];
            if (c == (byte)'+') i++;
            else if (c == (byte)'-') return false;

            if (i >= n) return false;

            uint result = 0;

            byte d0 = s[i];
            if ((uint)(d0 - (byte)'0') > 9) return false;

            // overflow guard:result*10 + digit <= uint.MaxValue
            const uint MaxDiv10 = uint.MaxValue / 10; // 429496729
            const uint MaxMod10 = uint.MaxValue % 10; // 5

            while (i < n)
            {
                byte ch = s[i];
                uint digit = (uint)(ch - (byte)'0');
                if (digit > 9) break;

                if (result > MaxDiv10) return false;
                result *= 10;

                if (result > uint.MaxValue - digit) return false;
                result += digit;

                i++;
            }

            if (allowTrailingWhitespace)
            {
                while (i < n && AsciiTables.IsWhitespace(s[i])) i++;
            }

            bytesConsumed = i;

            if (requireFullConsumption && i != n)
                return false;

            value = result;
            return true;
        }

        private static bool TryParseUInt64Core(
        ReadOnlySpan<byte> s,
        out ulong value,
        out int bytesConsumed,
        bool allowLeadingWhitespace,
        bool allowTrailingWhitespace,
        bool requireFullConsumption)
        {
            value = 0;
            bytesConsumed = 0;

            int i = 0;
            int n = s.Length;

            if (allowLeadingWhitespace)
            {
                while (i < n && AsciiTables.IsWhitespace(s[i])) i++;
            }

            if (i >= n) return false;

            byte c = s[i];
            if (c == (byte)'+') i++;
            else if (c == (byte)'-') return false;

            if (i >= n) return false;

            ulong result = 0;

            byte d0 = s[i];
            if ((uint)(d0 - (byte)'0') > 9) return false;

            const ulong MaxDiv10 = ulong.MaxValue / 10;
            // MaxMod10 not needed with "uint64 - digit" check

            while (i < n)
            {
                byte ch = s[i];
                ulong digit = (ulong)(ch - (byte)'0');
                if (digit > 9) break;

                if (result > MaxDiv10) return false;
                result *= 10;

                if (result > ulong.MaxValue - digit) return false;
                result += digit;

                i++;
            }

            if (allowTrailingWhitespace)
            {
                while (i < n && AsciiTables.IsWhitespace(s[i])) i++;
            }

            bytesConsumed = i;

            if (requireFullConsumption && i != n)
                return false;

            value = result;
            return true;
        }
    }
}
