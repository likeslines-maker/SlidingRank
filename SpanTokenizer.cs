using System;

namespace SlidingRank.FastOps
{
    /// <summary>
    /// Токенизация ReadOnlySpan<char> без аллокаций:возвращает токены как slices.
    /// Поддержка:split by separator char,split by ASCII whitespace.
    /// </summary>
    public static class SpanTokenizer
    {
        /// <summary>
        /// Enumerates tokens split by a single separator char.
        /// Empty tokens can be kept or skipped.
        /// </summary>
        public static TokenEnumerator Split(ReadOnlySpan<char> s, char separator, bool skipEmpty = true)
        => new TokenEnumerator(s, separator, byWhitespace: false, skipEmpty: skipEmpty);

        /// <summary>
        /// Enumerates tokens split by ASCII whitespace (space/tab/cr/lf/vt/ff).
        /// </summary>
        public static TokenEnumerator SplitWhitespaceAscii(ReadOnlySpan<char> s, bool skipEmpty = true)
        => new TokenEnumerator(s, separator: '\0', byWhitespace: true, skipEmpty: skipEmpty);

        public ref struct TokenEnumerator
        {
            private ReadOnlySpan<char> _s;
            private int _i;
            private readonly char _sep;
            private readonly bool _byWhitespace;
            private readonly bool _skipEmpty;

            public ReadOnlySpan<char> Current { get; private set; }

            internal TokenEnumerator(ReadOnlySpan<char> s, char separator, bool byWhitespace, bool skipEmpty)
            {
                _s = s;
                _i = 0;
                _sep = separator;
                _byWhitespace = byWhitespace;
                _skipEmpty = skipEmpty;
                Current = default;
            }

            public TokenEnumerator GetEnumerator() => this;

            public bool MoveNext()
            {
                while (true)
                {
                    if (_i > _s.Length) return false;

                    int start = _i;
                    int end;

                    if (_byWhitespace)
                    {
                        // skip leading whitespace if requested
                        if (_skipEmpty)
                        {
                            while (start < _s.Length && IsWhite(_s[start])) start++;
                            if (start >= _s.Length) { _i = _s.Length + 1; return false; }
                        }
                        end = start;
                        while (end < _s.Length && !IsWhite(_s[end])) end++;

                        Current = _s.Slice(start, end - start);
                        _i = end + 1;

                        if (!_skipEmpty || Current.Length > 0)
                            return true;

                        continue;
                    }
                    else
                    {
                        // separator mode
                        end = start;
                        while (end < _s.Length && _s[end] != _sep) end++;

                        Current = _s.Slice(start, end - start);
                        _i = end + 1;

                        if (_skipEmpty && Current.Length == 0)
                            continue;

                        return true;
                    }
                }
            }

            private static bool IsWhite(char c) => c <= 0x7F && AsciiTables.IsWhitespace((byte)c);
        }
    }
}
