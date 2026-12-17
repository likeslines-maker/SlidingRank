using System;

namespace SlidingRank.FastOps
{
    /// <summary>
    /// Общий UTF-8 CSV парсер без аллокаций.
    /// Поддерживает quoted fields с "" escape и newline внутри кавычек.
    /// </summary>
    public static class Utf8CsvParser
    {
        /// <summary>
        /// Парсит одну запись (record) начиная с offset.
        /// Возвращает:
        /// - fieldCount:сколько полей заполнено в fields
        /// - bytesConsumed:сколько байт съедено до конца записи (включая \n или \r\n если есть)
        ///
        /// Возвращает false если:
        /// - fields span слишком мал
        /// - CSV синтаксис некорректен (например неожиданный символ после закрывающей кавычки)
        /// </summary>
        public static bool TryParseRecord(
        ReadOnlySpan<byte> data,
        int offset,
        Span<Utf8CsvField> fields,
        out int fieldCount,
        out int bytesConsumed,
        Utf8CsvOptions options = default)
        {
            if (options.Delimiter == 0) options = Utf8CsvOptions.Default;

            fieldCount = 0;
            bytesConsumed = 0;

            if ((uint)offset > (uint)data.Length) return false;
            int i = offset;
            int n = data.Length;

            byte delim = options.Delimiter;
            byte quote = options.Quote;

            // Empty buffer or reached end => no record
            if (i == n) return false;

            // record parsing state
            bool inQuotes = false;
            bool fieldWasQuoted = false;

            int fieldStart = i;
            int fieldEnd = -1; // when quoted,field ends at closing quote position (exclusive)

            // Local helpers (NO spans captured by lambdas; these are plain code paths)
            static bool IsWhite(byte b) => AsciiTables.IsWhitespace(b);

            while (true)
            {
                if (i >= n)
                {
                    // End of data => finalize last field and record
                    if (!FinalizeField(data, fields, options, offset, ref fieldCount, fieldStart, GetFieldEnd(i, fieldEnd, inQuotes), fieldWasQuoted))
                        return false;

                    bytesConsumed = i - offset;
                    return true;
                }

                byte b = data[i];

                if (inQuotes)
                {
                    if (b == quote)
                    {
                        // quote inside quoted field:either end-quote or escaped quote ""
                        if (i + 1 < n && data[i + 1] == quote)
                        {
                            // escaped quote -> keep both in slice,unescape later
                            i += 2;
                            continue;
                        }

                        // end of quoted field content
                        inQuotes = false;
                        fieldEnd = i; // exclusive end of content
                        i++; // consume closing quote

                        // after closing quote:allow optional ASCII whitespace until delimiter or record end
                        while (i < n)
                        {
                            byte t = data[i];
                            if (t == delim || t == (byte)'\n' || t == (byte)'\r')
                                break;
                            if (options.TrimAsciiWhitespace && IsWhite(t)) { i++; continue; }
                            // invalid char after closing quote
                            return false;
                        }

                        continue;
                    }

                    // regular char inside quotes
                    i++;
                    continue;
                }

                // not inQuotes:
                if (b == delim)
                {
                    if (!FinalizeField(data, fields, options, offset, ref fieldCount, fieldStart, GetFieldEnd(i, fieldEnd, inQuotes), fieldWasQuoted))
                        return false;

                    // next field starts after delimiter
                    i++;
                    fieldStart = i;
                    fieldEnd = -1;
                    fieldWasQuoted = false;
                    continue;
                }

                if (b == (byte)'\n' || b == (byte)'\r')
                {
                    if (!FinalizeField(data, fields, options, offset, ref fieldCount, fieldStart, GetFieldEnd(i, fieldEnd, inQuotes), fieldWasQuoted))
                        return false;

                    // consume record terminator
                    if (b == (byte)'\r' && i + 1 < n && data[i + 1] == (byte)'\n')
                        i += 2;
                    else
                        i += 1;

                    bytesConsumed = i - offset;
                    return true;
                }

                // start quoted field only if quote is first char of field (ignoring leading whitespace if TrimAsciiWhitespace)
                if (!fieldWasQuoted && fieldEnd < 0 && b == quote)
                {
                    // if trimming enabled,allow leading whitespace before opening quote
                    if (options.TrimAsciiWhitespace)
                    {
                        // ensure everything from fieldStart..i are whitespace
                        for (int t = fieldStart; t < i; t++)
                            if (!IsWhite(data[t])) goto NotAQuoteStart;
                    }
                    // quoted field begins
                    inQuotes = true;
                    fieldWasQuoted = true;
                    fieldStart = i + 1; // content start after quote
                    fieldEnd = -1;
                    i++;
                    continue;
                }

            NotAQuoteStart:
                i++;
            }

            // unreachable
        }

        private static int GetFieldEnd(int currentIndex, int quotedEnd, bool inQuotes)
        {
            // If still inQuotes and end-of-data,that's malformed CSV (unclosed quote).
            // We'll treat as failure via FinalizeField check.
            if (quotedEnd >= 0) return quotedEnd;
            return currentIndex;
        }

        private static bool FinalizeField(
        ReadOnlySpan<byte> data,
        Span<Utf8CsvField> fields,
        Utf8CsvOptions options,
        int recordOffset,
        ref int fieldCount,
        int start,
        int end,
        bool wasQuoted)
        {
            // If quoted but we never saw closing quote => invalid
            // (wasQuoted implies field started with quote,so end should be set on close)
            if (wasQuoted && end < start) return false;

            if (fieldCount >= fields.Length) return false;

            // Trim if requested AND not quoted (quoted content already delimited)
            if (options.TrimAsciiWhitespace && !wasQuoted)
            {
                while (start < end && AsciiTables.IsWhitespace(data[start])) start++;
                while (end > start && AsciiTables.IsWhitespace(data[end - 1])) end--;
            }

            // For quoted fields,content slice is [start..end) excluding quotes by construction.
            int len = end - start;
            if (len < 0) len = 0;

            fields[fieldCount++] = new Utf8CsvField(start, len, wasQuoted);
            return true;
        }
    }

    /// <summary>
    /// Enumerator over records in a UTF-8 CSV buffer.
    /// Reuses user-provided field buffer (no allocations per record).
    /// </summary>
    public ref struct RecordEnumerator
    {
        private readonly ReadOnlySpan<byte> _data;
        private readonly Utf8CsvOptions _opt;
        private readonly Span<Utf8CsvField> _fields;

        private int _offset;
        private int _fieldCount;

        public int FieldCount => _fieldCount;
        public ReadOnlySpan<Utf8CsvField> Fields => _fields.Slice(0, _fieldCount);

        public RecordEnumerator(ReadOnlySpan<byte> data, Span<Utf8CsvField> fieldBuffer, Utf8CsvOptions options = default)
        {
            _data = data;
            _fields = fieldBuffer;
            _opt = options.Delimiter == 0 ? Utf8CsvOptions.Default : options;
            _offset = 0;
            _fieldCount = 0;
        }

        public RecordEnumerator GetEnumerator() => this;

        public bool MoveNext()
        {
            _fieldCount = 0;

            // skip optional BOM (UTF-8 BOM) at very start
            if (_offset == 0 && _data.Length >= 3 && _data[0] == 0xEF && _data[1] == 0xBB && _data[2] == 0xBF)
                _offset = 3;

            if (_offset >= _data.Length) return false;

            if (!Utf8CsvParser.TryParseRecord(_data, _offset, _fields, out _fieldCount, out int consumed, _opt))
                return false;

            _offset += consumed;
            return true;
        }

    }
}

