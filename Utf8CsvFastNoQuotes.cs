using System;

namespace SlidingRank.FastOps
{
    /// <summary>
    /// Ultra-fast CSV parser for the common case:
    /// - UTF-8 bytes
    /// - delimiter-separated fields
    /// - NO quotes,NO escapes
    /// - NO newlines inside fields
    ///
    /// Это идеальный fast-path для датасетов типа HIGGS.
    /// </summary>
    public static class Utf8CsvFastNoQuotes
    {
        // ----------------------------
        // Record enumerator (by lines)
        // ----------------------------
        public ref struct RecordEnumerator
        {
            private readonly ReadOnlySpan<byte> _data;
            private int _offset;

            public ReadOnlySpan<byte> Current { get; private set; }

            public RecordEnumerator(ReadOnlySpan<byte> data)
            {
                _data = data;
                _offset = 0;
                Current = default;
            }

            public RecordEnumerator GetEnumerator() => this;

            public bool MoveNext()
            {
                // skip UTF-8 BOM
                if (_offset == 0 && _data.Length >= 3 && _data[0] == 0xEF && _data[1] == 0xBB && _data[2] == 0xBF)
                    _offset = 3;

                if (_offset >= _data.Length)
                    return false;

                int start = _offset;
                int i = start;

                // find \n or \r
                while (i < _data.Length)
                {
                    byte b = _data[i];
                    if (b == (byte)'\n' || b == (byte)'\r')
                        break;
                    i++;
                }

                int end = i; // line without newline chars
                Current = _data.Slice(start, end - start);

                // consume newline
                if (i < _data.Length)
                {
                    if (_data[i] == (byte)'\r' && i + 1 < _data.Length && _data[i + 1] == (byte)'\n')
                        _offset = i + 2;
                    else
                        _offset = i + 1;
                }
                else
                {
                    _offset = i;
                }

                return true;
            }
        }

        // ----------------------------
        // Field splitting
        // ----------------------------

        /// <summary>
        /// Splits a single CSV line into fields (no quotes).
        /// fields buffer receives start/len relative to 'line' (start at 0).
        /// Returns false if buffer too small.
        /// </summary>
        public static bool TryParseRow(
        ReadOnlySpan<byte> line,
        Span<Utf8CsvField> fields,
        out int fieldCount,
        byte delimiter = (byte)',',
        bool trimAsciiWhitespace = false)
        {
            fieldCount = 0;

            // allow empty line -> one empty field? often skip upstream
            int n = line.Length;
            int i = 0;
            int start = 0;

            while (true)
            {
                if (i >= n || line[i] == delimiter)
                {
                    int end = i;

                    if (trimAsciiWhitespace)
                    {
                        TrimAscii(line, ref start, ref end);
                    }

                    if ((uint)fieldCount >= (uint)fields.Length)
                        return false;

                    fields[fieldCount++] = new Utf8CsvField(start, end - start, wasQuoted: false);

                    // end of line
                    if (i >= n)
                        return true;

                    // next field
                    i++; // skip delimiter
                    start = i;
                    continue;
                }

                i++;
            }
        }

        /// <summary>
        /// Convenience:returns a field as bytes slice. index must be valid.
        /// </summary>
        public static ReadOnlySpan<byte> GetFieldBytes(
        ReadOnlySpan<byte> line,
        in Utf8CsvField field)
        {
            // field.Start/Length are relative to line
            return line.Slice(field.Start, field.Length);
        }

        // ----------------------------
        // Typed parsing helpers (no quotes)
        // ----------------------------

        /// <summary>
        /// Parses a row of floats into destination (up to destination.Length).
        /// Returns number written. Fails on parse error or field count mismatch if requireExactCount=true.
        /// </summary>
        public static bool TryParseRowSingles(
        ReadOnlySpan<byte> line,
        Span<float> destination,
        out int written,
        byte delimiter = (byte)',',
        bool trimAsciiWhitespace = false,
        bool requireExactCount = false)
        {
            written = 0;

            int n = line.Length;
            int i = 0;
            int start = 0;

            while (true)
            {
                if (i >= n || line[i] == delimiter)
                {
                    int end = i;

                    if (trimAsciiWhitespace)
                    {
                        int s = start, e = end;
                        TrimAscii(line, ref s, ref e);
                        start = s; end = e;
                    }

                    if (written >= destination.Length)
                        return false;

                    ReadOnlySpan<byte> field = line.Slice(start, end - start);

                    if (!Utf8FloatParser.TryParseSingle(field, out float v, allowLeadingWhitespace: false, allowTrailingWhitespace: false))
                        return false;

                    destination[written++] = v;

                    if (i >= n)
                    {
                        if (requireExactCount && written != destination.Length) return false;
                        return true;
                    }

                    i++; // skip delimiter
                    start = i;
                    continue;
                }

                i++;
            }
        }

        /// <summary>
        /// HIGGS-like helper:
        /// Parses:label(int 0/1) + featuresCount floats.
        /// Returns false if parse fails or counts mismatch.
        /// </summary>
        public static bool TryParseLabelAndFeaturesSingle(
        ReadOnlySpan<byte> line,
        int featuresCount,
        Span<float> features,
        out int label01,
        byte delimiter = (byte)',',
        bool trimAsciiWhitespace = false)
        {
            label01 = 0;
            if (featuresCount < 0) throw new ArgumentOutOfRangeException(nameof(featuresCount));
            if (features.Length < featuresCount) throw new ArgumentException("features buffer too small.");

            int n = line.Length;
            int i = 0;

            // ---- parse label field [0] ----
            int start0 = 0;
            while (i < n && line[i] != delimiter) i++;
            int end0 = i;

            if (trimAsciiWhitespace)
            {
                TrimAscii(line, ref start0, ref end0);
            }

            ReadOnlySpan<byte> labField = line.Slice(start0, end0 - start0);
            if (!Utf8NumberParser.TryParseInt32(labField, out int lab, allowLeadingWhitespace: false, allowTrailingWhitespace: false))
                return false;

            // normalize label to 0/1 if needed
            label01 = lab != 0 ? 1 : 0;

            // move past delimiter
            if (i >= n)
                return false; // no features present

            i++; // skip delimiter

            // ---- parse features fields ----
            int featIndex = 0;
            int start = i;

            while (true)
            {
                if (i >= n || line[i] == delimiter)
                {
                    int end = i;

                    if (trimAsciiWhitespace)
                    {
                        int s = start, e = end;
                        TrimAscii(line, ref s, ref e);
                        start = s; end = e;
                    }

                    if (featIndex >= featuresCount)
                    {
                        // we already filled required number of features;
                        // if there are extra fields => fail (strict)
                        return false;
                    }

                    ReadOnlySpan<byte> field = line.Slice(start, end - start);
                    if (!Utf8FloatParser.TryParseSingle(field, out float v, allowLeadingWhitespace: false, allowTrailingWhitespace: false))
                        return false;

                    features[featIndex++] = v;

                    if (i >= n)
                        break;

                    i++; // skip delimiter
                    start = i;
                    continue;
                }

                i++;
            }

            return featIndex == featuresCount;
        }

        // ----------------------------
        // Internal trim helper
        // ----------------------------
        private static void TrimAscii(ReadOnlySpan<byte> s, ref int start, ref int end)
        {
            while (start < end && AsciiTables.IsWhitespace(s[start])) start++;
            while (end > start && AsciiTables.IsWhitespace(s[end - 1])) end--;
        }
    }
}
