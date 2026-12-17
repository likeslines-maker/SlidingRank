using System;
using System.Buffers;
using System.IO;

namespace SlidingRank.FastOps
{
    /// <summary>
    /// Потоковое чтение UTF-8 строк из Stream без аллокаций на строку.
    /// Возвращаемый ReadOnlySpan<byte> действителен только до следующего ReadLine().
    /// Поддержка \n и \r\n,обрезает trailing \r.
    /// </summary>
    public sealed class Utf8LineReader : IDisposable
    {
        private readonly Stream _stream;
        private readonly byte[] _buf;
        private int _pos;
        private int _len;

        // scratch for lines spanning buffers
        private byte[]? _scratch;
        private int _scratchLen;

        private bool _eof;

        public int BufferSize => _buf.Length;

        /// <summary>Если строка превышает этот лимит,ReadLine вернёт false.</summary>
        public int MaxLineBytes { get; }

        public Utf8LineReader(Stream stream, int bufferSize = 64  *1024, int maxLineBytes = 4 * 1024 * 1024)
        {
            _stream = stream ?? throw new ArgumentNullException(nameof(stream));
            if (!stream.CanRead) throw new ArgumentException("Stream must be readable.", nameof(stream));
            if (bufferSize <= 256) throw new ArgumentOutOfRangeException(nameof(bufferSize));
            if (maxLineBytes <= 0) throw new ArgumentOutOfRangeException(nameof(maxLineBytes));

            _buf = ArrayPool<byte>.Shared.Rent(bufferSize);
            _pos = 0;
            _len = 0;
            _scratch = null;
            _scratchLen = 0;
            _eof = false;

            MaxLineBytes = maxLineBytes;
        }

        /// <summary>
        /// Reads next line (without newline). Returns false on EOF or error.
        /// line is valid until the next call.
        /// </summary>
        public bool ReadLine(out ReadOnlySpan<byte> line)
        {
            line = default;

            if (_eof && _pos >= _len)
                return false;

            // fast path:try find newline in current buffer without copying
            while (true)
            {
                // ensure we have data
                if (_pos >= _len)
                {
                    if (!FillBuffer())
                    {
                        // EOF:if we have scratch pending,return it as last line
                        if (_scratchLen > 0)
                        {
                            line = GetScratchLineAndReset();
                            return true;
                        }
                        return false;
                    }
                }

                int nl = IndexOfNewline(_buf, _pos, _len);
                if (nl >= 0)
                {
                    // we found end-of-line in buffer
                    int start = _pos;
                    int end = nl; // points at \n or \r

                    // consume newline sequence
                    if (_buf[nl] == (byte)'\r')
                    {
                        // \r\n ?
                        if (nl + 1 < _len && _buf[nl + 1] == (byte)'\n')
                            _pos = nl + 2;
                        else
                            _pos = nl + 1;
                    }
                    else
                    {
                        // \n
                        _pos = nl + 1;
                    }

                    // if we were accumulating into scratch,append this segment then return scratch
                    if (_scratchLen > 0)
                    {
                        AppendToScratch(_buf.AsSpan(start, end - start));
                        line = GetScratchLineAndReset();
                        return true;
                    }

                    // otherwise return slice directly (trim trailing \r just in case)
                    int length = end - start;
                    if (length > 0 && _buf[end - 1] == (byte)'\r') length--;

                    line = new ReadOnlySpan<byte>(_buf, start, length);
                    return true;
                }
                else
                {
                    // no newline in current buffer:accumulate remainder into scratch and fill more
                    AppendToScratch(_buf.AsSpan(_pos, _len - _pos));
                    _pos = _len;

                    if (_scratchLen > MaxLineBytes)
                        return false; // line too long
                }
            }
        }

        private bool FillBuffer()
        {
            if (_eof) return false;

            _pos = 0;
            _len = 0;

            int read = _stream.Read(_buf, 0, _buf.Length);
            if (read <= 0)
            {
                _eof = true;
                return false;
            }

            _len = read;
            return true;
        }

        private static int IndexOfNewline(byte[] buf, int start, int end)
        {
            for (int i = start; i < end; i++)
            {
                byte b = buf[i];
                if (b == (byte)'\n' || b == (byte)'\r')
                    return i;
            }
            return -1;
        }

        private void AppendToScratch(ReadOnlySpan<byte> segment)
        {
            if (segment.Length == 0) return;

            EnsureScratchCapacity(_scratchLen + segment.Length);
            segment.CopyTo(_scratch!.AsSpan(_scratchLen));
            _scratchLen += segment.Length;
        }

        private void EnsureScratchCapacity(int needed)
        {
            if (needed <= 0) return;

            if (_scratch == null)
            {
                int cap = Math.Max(256, NextPow2(needed));
                _scratch = ArrayPool<byte>.Shared.Rent(cap);
                return;
            }

            if (_scratch.Length >= needed) return;

            // grow
            int newCap = NextPow2(needed);
            byte[] newArr = ArrayPool<byte>.Shared.Rent(newCap);
            _scratch.AsSpan(0, _scratchLen).CopyTo(newArr);
            ArrayPool<byte>.Shared.Return(_scratch);
            _scratch = newArr;
        }

        private ReadOnlySpan<byte> GetScratchLineAndReset()
        {
            // trim trailing \r if present
            int len = _scratchLen;
            if (len > 0 && _scratch![len - 1] == (byte)'\r') len--;

            var span = new ReadOnlySpan<byte>(_scratch!, 0, len);
            _scratchLen = 0;
            return span;
        }

        private static int NextPow2(int x)
        {
            uint v = (uint)x;
            v--;
            v |= v >> 1;
            v |= v >> 2;
            v |= v >> 4;
            v |= v >> 8;
            v |= v >> 16;
            v++;
            return (int)v;
        }

        public void Dispose()
        {
            ArrayPool<byte>.Shared.Return(_buf);

            if (_scratch != null)
            {
                ArrayPool<byte>.Shared.Return(_scratch);
                _scratch = null;
                _scratchLen = 0;
            }
        }
    }
}
