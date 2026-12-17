using System;

namespace SlidingRank.FastOps
{
    /// <summary>
    /// Typed reading helpers for Utf8CsvField:
    /// - if field not quoted -> parse directly from slice
    /// - if quoted -> unescape into scratch buffer then parse
    /// No allocations.
    /// </summary>
    public static class Utf8CsvFieldReaders
    {
        public static bool TryGetBytes(
        Utf8CsvField field,
        ReadOnlySpan<byte> data,
        Span<byte> scratch,
        out ReadOnlySpan<byte> bytes,
        bool trimAsciiWhitespace = false)
        {
            bytes = default;

            ReadOnlySpan<byte> raw = field.Slice(data);

            if (!field.WasQuoted)
            {
                bytes = trimAsciiWhitespace ? TrimAscii(raw) : raw;
                return true;
            }

            // quoted -> unescape into scratch
            if (!field.TryCopyUnescaped(data, scratch, out int written))
                return false;

            ReadOnlySpan<byte> unescaped = scratch.Slice(0, written);
            bytes = trimAsciiWhitespace ? TrimAscii(unescaped) : unescaped;
            return true;
        }

        public static bool TryParseInt32(
        Utf8CsvField field,
        ReadOnlySpan<byte> data,
        Span<byte> scratch,
        out int value,
        bool trimAsciiWhitespace = false)
        {
            value = 0;
            if (!TryGetBytes(field, data, scratch, out var bytes, trimAsciiWhitespace)) return false;
            return Utf8NumberParser.TryParseInt32(bytes, out value, allowLeadingWhitespace: false, allowTrailingWhitespace: false);
        }

        public static bool TryParseInt64(
        Utf8CsvField field,
        ReadOnlySpan<byte> data,
        Span<byte> scratch,
        out long value,
        bool trimAsciiWhitespace = false)
        {
            value = 0;
            if (!TryGetBytes(field, data, scratch, out var bytes, trimAsciiWhitespace)) return false;
            return Utf8NumberParser.TryParseInt64(bytes, out value, allowLeadingWhitespace: false, allowTrailingWhitespace: false);
        }

        public static bool TryParseUInt32(
        Utf8CsvField field,
        ReadOnlySpan<byte> data,
        Span<byte> scratch,
        out uint value,
        bool trimAsciiWhitespace = false)
        {
            value = 0;
            if (!TryGetBytes(field, data, scratch, out var bytes, trimAsciiWhitespace)) return false;
            return Utf8NumberParser.TryParseUInt32(bytes, out value, allowLeadingWhitespace: false, allowTrailingWhitespace: false);
        }

        public static bool TryParseUInt64(
        Utf8CsvField field,
        ReadOnlySpan<byte> data,
        Span<byte> scratch,
        out ulong value,
        bool trimAsciiWhitespace = false)
        {
            value = 0;
            if (!TryGetBytes(field, data, scratch, out var bytes, trimAsciiWhitespace)) return false;
            return Utf8NumberParser.TryParseUInt64(bytes, out value, allowLeadingWhitespace: false, allowTrailingWhitespace: false);
        }

        public static bool TryParseSingle(
        Utf8CsvField field,
        ReadOnlySpan<byte> data,
        Span<byte> scratch,
        out float value,
        bool trimAsciiWhitespace = false)
        {
            value = 0;
            if (!TryGetBytes(field, data, scratch, out var bytes, trimAsciiWhitespace)) return false;
            return Utf8FloatParser.TryParseSingle(bytes, out value, allowLeadingWhitespace: false, allowTrailingWhitespace: false);
        }

        public static bool TryParseDouble(
        Utf8CsvField field,
        ReadOnlySpan<byte> data,
        Span<byte> scratch,
        out double value,
        bool trimAsciiWhitespace = false)
        {
            value = 0;
            if (!TryGetBytes(field, data, scratch, out var bytes, trimAsciiWhitespace)) return false;
            return Utf8FloatParser.TryParseDouble(bytes, out value, allowLeadingWhitespace: false, allowTrailingWhitespace: false);
        }

        public static bool TryParseBool(
        Utf8CsvField field,
        ReadOnlySpan<byte> data,
        Span<byte> scratch,
        out bool value,
        bool trimAsciiWhitespace = true)
        {
            value = false;
            if (!TryGetBytes(field, data, scratch, out var b, trimAsciiWhitespace)) return false;
            if (b.Length == 0) return false;

            if (b.Length == 1)
            {
                if (b[0] == (byte)'0') { value = false; return true; }
                if (b[0] == (byte)'1') { value = true; return true; }
            }

            if (EqualsAsciiIgnoreCase(b, "true"u8) || EqualsAsciiIgnoreCase(b, "yes"u8))
            { value = true; return true; }

            if (EqualsAsciiIgnoreCase(b, "false"u8) || EqualsAsciiIgnoreCase(b, "no"u8))
            { value = false; return true; }

            return false;
        }

        // ---------------- helpers ----------------

        private static ReadOnlySpan<byte> TrimAscii(ReadOnlySpan<byte> s)
        {
            int start = 0;
            int end = s.Length;

            while (start < end && AsciiTables.IsWhitespace(s[start])) start++;
            while (end > start && AsciiTables.IsWhitespace(s[end - 1])) end--;

            return s.Slice(start, end - start);
        }

        private static bool EqualsAsciiIgnoreCase(ReadOnlySpan<byte> a, ReadOnlySpan<byte> b)
        {
            if (a.Length != b.Length) return false;

            for (int i = 0; i < a.Length; i++)
            {
                byte ca = a[i];
                byte cb = b[i];

                if (ca >= (byte)'A' && ca <= (byte)'Z') ca = (byte)(ca + 32);
                if (cb >= (byte)'A' && cb <= (byte)'Z') cb = (byte)(cb + 32);

                if (ca != cb) return false;
            }
            return true;
        }
    }

}
