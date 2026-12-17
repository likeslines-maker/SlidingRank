using System;

namespace SlidingRank.FastOps
{
    /// <summary>
    /// Удобный reader для одной CSV-записи:
    /// держит data+fields и scratch буфер для quoted полей.
    /// </summary>
    public ref struct Utf8CsvRowReader
    {
        private readonly ReadOnlySpan<byte> _data;
        private readonly ReadOnlySpan<Utf8CsvField> _fields;
        private Span<byte> _scratch;

        public int FieldCount => _fields.Length;

        public Utf8CsvRowReader(
        ReadOnlySpan<byte> data,
        ReadOnlySpan<Utf8CsvField> fields,
        Span<byte> scratch)
        {
            _data = data;
            _fields = fields;
            _scratch = scratch;
        }

        public ReadOnlySpan<byte> GetRawFieldBytes(int index)
        {
            if ((uint)index >= (uint)_fields.Length) throw new ArgumentOutOfRangeException(nameof(index));
            return _fields[index].Slice(_data);
        }

        public bool TryGetFieldBytes(int index, out ReadOnlySpan<byte> bytes, bool trimAsciiWhitespace = false)
        {
            bytes = default;
            if ((uint)index >= (uint)_fields.Length) return false;

            Utf8CsvField f = _fields[index];

            if (f.WasQuoted && _scratch.Length < f.Length)
                return false;

            return Utf8CsvFieldReaders.TryGetBytes(f, _data, _scratch, out bytes, trimAsciiWhitespace);
        }


        public bool TryGetInt32(int index, out int value, bool trimAsciiWhitespace = false)
        {
            value = 0;
            if ((uint)index >= (uint)_fields.Length) return false;

            var f = _fields[index];
            if (f.WasQuoted && _scratch.Length < f.Length) return false;

            return Utf8CsvFieldReaders.TryParseInt32(f, _data, _scratch, out value, trimAsciiWhitespace);
        }

        public bool TryGetSingle(int index, out float value, bool trimAsciiWhitespace = false)
        {
            value = 0;
            if ((uint)index >= (uint)_fields.Length) return false;

            var f = _fields[index];
            if (f.WasQuoted && _scratch.Length < f.Length) return false;

            return Utf8CsvFieldReaders.TryParseSingle(f, _data, _scratch, out value, trimAsciiWhitespace);
        }

        public bool TryGetDouble(int index, out double value, bool trimAsciiWhitespace = false)
        {
            value = 0;
            if ((uint)index >= (uint)_fields.Length) return false;

            var f = _fields[index];
            if (f.WasQuoted && _scratch.Length < f.Length) return false;

            return Utf8CsvFieldReaders.TryParseDouble(f, _data, _scratch, out value, trimAsciiWhitespace);
        }

        public bool TryGetBool(int index, out bool value, bool trimAsciiWhitespace = true)
        {
            value = false;
            if ((uint)index >= (uint)_fields.Length) return false;

            var f = _fields[index];
            if (f.WasQuoted && _scratch.Length < f.Length) return false;

            return Utf8CsvFieldReaders.TryParseBool(f, _data, _scratch, out value, trimAsciiWhitespace);
        }
    }
}
