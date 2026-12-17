using System;

namespace SlidingRank.FastOps
{
    public readonly record struct Utf8CsvOptions(
    byte Delimiter,
    byte Quote,
    bool TrimAsciiWhitespace)
    {
        public static Utf8CsvOptions Default => new Utf8CsvOptions(
        Delimiter: (byte)',',
        Quote: (byte)'"',
        TrimAsciiWhitespace: false);
    }

    public readonly struct Utf8CsvField
    {
        public readonly int Start;
        public readonly int Length;
        public readonly bool WasQuoted;

        public Utf8CsvField(int start, int length, bool wasQuoted)
        {
            Start = start;
            Length = length;
            WasQuoted = wasQuoted;
        }

        public ReadOnlySpan<byte> Slice(ReadOnlySpan<byte> data) => data.Slice(Start, Length);

        /// <summary>
        /// Копирует поле в destination,раскрывая CSV-экранирование:
        /// - если WasQuoted:true,то "" -> "
        /// Возвращает false если destination мал.
        /// </summary>
        public bool TryCopyUnescaped(ReadOnlySpan<byte> data, Span<byte> destination, out int bytesWritten)
        {
            bytesWritten = 0;

            var s = Slice(data);

            if (!WasQuoted)
            {
                if (destination.Length < s.Length) return false;
                s.CopyTo(destination);
                bytesWritten = s.Length;
                return true;
            }

            // quoted:need to unescape "" -> "
            int j = 0;
            for (int i = 0; i < s.Length; i++)
            {
                byte b = s[i];
                if (b == (byte)'"' && i + 1 < s.Length && s[i + 1] == (byte)'"')
                {
                    // escaped quote
                    if (j >= destination.Length) return false;
                    destination[j++] = (byte)'"';
                    i++; // skip second quote
                    continue;
                }

                if (j >= destination.Length) return false;
                destination[j++] = b;
            }

            bytesWritten = j;
            return true;
        }
    }
}
