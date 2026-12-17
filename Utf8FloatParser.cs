using System;
using System.Buffers.Text;

namespace SlidingRank.FastOps
{
    /// <summary>
    /// Полный парсер float/double из UTF-8 без аллокаций.
    /// Поддерживает:
    /// - leading/trailing ASCII whitespace (опционально)
    /// - знак +/-,
    /// - десятичную точку,
    /// - экспоненту e/E (например 1.23e-4),
    /// - NaN/Infinity (как у платформы).
    ///
    /// Реализация опирается на System.Buffers.Text.Utf8Parser (быстро и корректно).
    /// </summary>
    public static class Utf8FloatParser
    {
        // =========================
        // Full-span parse
        // =========================

        public static bool TryParseSingle(
        ReadOnlySpan<byte> s,
        out float value,
        bool allowLeadingWhitespace = true,
        bool allowTrailingWhitespace = true)
        {
            return TryParseSingleCore(s, out value, out _, allowLeadingWhitespace, allowTrailingWhitespace, requireFullConsumption: true);
        }

        public static bool TryParseDouble(
        ReadOnlySpan<byte> s,
        out double value,
        bool allowLeadingWhitespace = true,
        bool allowTrailingWhitespace = true)
        {
            return TryParseDoubleCore(s, out value, out _, allowLeadingWhitespace, allowTrailingWhitespace, requireFullConsumption: true);
        }

        // =========================
        // Prefix parse (stream/CSV friendly)
        // Returns bytesConsumed where parsing ended (after number,without trimming).
        // =========================

        public static bool TryParseSinglePrefix(
        ReadOnlySpan<byte> s,
        out float value,
        out int bytesConsumed,
        bool allowLeadingWhitespace = true)
        {
            return TryParseSingleCore(s, out value, out bytesConsumed, allowLeadingWhitespace, allowTrailingWhitespace: false, requireFullConsumption: false);
        }

        public static bool TryParseDoublePrefix(
        ReadOnlySpan<byte> s,
        out double value,
        out int bytesConsumed,
        bool allowLeadingWhitespace = true)
        {
            return TryParseDoubleCore(s, out value, out bytesConsumed, allowLeadingWhitespace, allowTrailingWhitespace: false, requireFullConsumption: false);
        }

        // =========================
        // Core
        // =========================

        private static bool TryParseSingleCore(
        ReadOnlySpan<byte> s,
        out float value,
        out int bytesConsumed,
        bool allowLeadingWhitespace,
        bool allowTrailingWhitespace,
        bool requireFullConsumption)
        {
            value = 0;
            bytesConsumed = 0;

            int i = 0;
            if (allowLeadingWhitespace)
                i = SkipAsciiWhitespace(s, i);

            if (i >= s.Length)
                return false;

            // Utf8Parser parses from start of span; so slice
            ReadOnlySpan<byte> slice = s.Slice(i);

            // 'G' = general; supports exponent,decimal,etc.
            if (!Utf8Parser.TryParse(slice, out float v, out int consumed, standardFormat: 'G'))
                return false;

            int end = i + consumed;

            if (allowTrailingWhitespace)
                end = SkipAsciiWhitespace(s, end);

            bytesConsumed = end;

            if (requireFullConsumption && end != s.Length)
                return false;

            value = v;
            return true;
        }

        private static bool TryParseDoubleCore(
        ReadOnlySpan<byte> s,
        out double value,
        out int bytesConsumed,
        bool allowLeadingWhitespace,
        bool allowTrailingWhitespace,
        bool requireFullConsumption)
        {
            value = 0;
            bytesConsumed = 0;

            int i = 0;
            if (allowLeadingWhitespace)
                i = SkipAsciiWhitespace(s, i);

            if (i >= s.Length)
                return false;

            ReadOnlySpan<byte> slice = s.Slice(i);

            if (!Utf8Parser.TryParse(slice, out double v, out int consumed, standardFormat: 'G'))
                return false;

            int end = i + consumed;

            if (allowTrailingWhitespace)
                end = SkipAsciiWhitespace(s, end);

            bytesConsumed = end;

            if (requireFullConsumption && end != s.Length)
                return false;

            value = v;
            return true;
        }

        // ASCII whitespace skip using your AsciiTables
        private static int SkipAsciiWhitespace(ReadOnlySpan<byte> s, int start)
        {
            int i = start;
            while (i < s.Length && AsciiTables.IsWhitespace(s[i])) i++;
            return i;
        }
    }
}
