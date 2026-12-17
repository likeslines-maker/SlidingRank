using System;

namespace SlidingRank.FastOps
{
    /// <summary>
    /// Токенизация UTF-8 байтов по ASCII whitespace без аллокаций.
    /// Подходит для логов/HTTP/протоколов,где разделители ASCII.
    /// </summary>
    public static class Utf8Tokenizer
    {
        public static Utf8TokenEnumerator SplitWhitespaceAscii(ReadOnlySpan<byte> utf8, bool skipEmpty = true)
        => new Utf8TokenEnumerator(utf8, skipEmpty);

        public ref struct Utf8TokenEnumerator
        {
            private ReadOnlySpan<byte> _s;
            private int _i;
            private readonly bool _skipEmpty;

            public ReadOnlySpan<byte> Current { get; private set; }

            internal Utf8TokenEnumerator(ReadOnlySpan<byte> s, bool skipEmpty)
            {
                _s = s;
                _i = 0;
                _skipEmpty = skipEmpty;
                Current = default;
            }

            public Utf8TokenEnumerator GetEnumerator() => this;

            public bool MoveNext()
            {
                while (true)
                {
                    if (_i > _s.Length) return false;

                    int start = _i;

                    if (_skipEmpty)
                    {
                        while (start < _s.Length && IsWhite(_s[start])) start++;
                        if (start >= _s.Length) { _i = _s.Length + 1; return false; }
                    }

                    int end = start;
                    while (end < _s.Length && !IsWhite(_s[end])) end++;

                    Current = _s.Slice(start, end - start);
                    _i = end + 1;

                    if (!_skipEmpty || Current.Length > 0)
                        return true;
                }
            }

            private static bool IsWhite(byte b) => AsciiTables.IsWhitespace(b);
        }
    }
}
