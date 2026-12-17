using System;
using System.Buffers;
using System.IO;
using System.IO.Compression;

namespace SlidingRank.FastOps
{
    public sealed class HiggsFastBatchLoaderOptions
    {
        public int FeatureCount { get; init; } = 28;
        public byte Delimiter { get; init; } = (byte)',';
        public bool TrimAsciiWhitespace { get; init; } = false;

        /// <summary>Пропустить первую строку (если это header). Для HIGGS обычно false.</summary>
        public bool SkipFirstLine { get; init; } = false;

        public int BufferSizeBytes { get; init; } = 128 * 1024;
        public int MaxLineBytes { get; init; } = 1  *1024 * 1024;

 /// <summary>Если true — буферы берём из ArrayPool и возвращаем в Dispose().</summary>
 public bool UseArrayPool { get; init; } = true;

        /// <summary>
        /// Если true — любое несовпадение формата/ошибка парсинга будет исключением.
        /// Если false — плохие строки пропускаются.
        /// </summary>
        public bool ThrowOnBadRow { get; init; } = false;
    }

    /// <summary>
    /// Batch данных:плоские фичи (Rows*FeatureCount) + метки 0/1.
    /// </summary>
    public sealed class HiggsBatch : IDisposable
    {
        public int Rows { get; internal set; }
        public int FeatureCount { get; }
        public float[] FeaturesFlat { get; }
        public byte[] Labels01 { get; }

        private readonly bool _pooled;

        internal HiggsBatch(int rowsCapacity, int featureCount, float[] featuresFlat, byte[] labels01, bool pooled)
        {
            Rows = 0;
            FeatureCount = featureCount;
            FeaturesFlat = featuresFlat;
            Labels01 = labels01;
            _pooled = pooled;
        }

        /// <summary>Span фич для строки i.</summary>
        public Span<float> RowFeatures(int i)
        {
            if ((uint)i >= (uint)Rows) throw new ArgumentOutOfRangeException(nameof(i));
            return FeaturesFlat.AsSpan(i * FeatureCount, FeatureCount);
        }

        public void Dispose()
        {
            if (!_pooled) return;

            ArrayPool<float>.Shared.Return(FeaturesFlat, clearArray: false);
            ArrayPool<byte>.Shared.Return(Labels01, clearArray: false);
        }
    }

    public static class HiggsFastBatchLoader
    {
        /// <summary>
        /// Загружает до maxRows строк из Stream (CSV без кавычек).
        /// Возвращает batch с фактическим Rows.
        /// </summary>
        public static HiggsBatch LoadFromStream(
        Stream stream,
        int maxRows,
        HiggsFastBatchLoaderOptions? options = null)
        {
            if (stream == null) throw new ArgumentNullException(nameof(stream));
            if (maxRows <= 0) throw new ArgumentOutOfRangeException(nameof(maxRows));

            options ??= new HiggsFastBatchLoaderOptions();
            if (options.FeatureCount <= 0) throw new ArgumentOutOfRangeException(nameof(options.FeatureCount));

            int F = options.FeatureCount;

            // allocate output
            float[] features = options.UseArrayPool
            ? ArrayPool<float>.Shared.Rent(maxRows * F)
            : new float[maxRows * F];

            byte[] labels = options.UseArrayPool
            ? ArrayPool<byte>.Shared.Rent(maxRows)
            : new byte[maxRows];

            var batch = new HiggsBatch(maxRows, F, features, labels, pooled: options.UseArrayPool);

            using var lr = new Utf8LineReader(stream, options.BufferSizeBytes, options.MaxLineBytes);

            int rows = 0;
            int bad = 0;

            // optional skip first line
            if (options.SkipFirstLine)
            {
                lr.ReadLine(out _);
            }

            while (rows < maxRows && lr.ReadLine(out var line))
            {
                if (line.Length == 0) continue;

                var dst = features.AsSpan(rows * F, F);

                if (Utf8CsvFastNoQuotes.TryParseLabelAndFeaturesSingle(
                line,
                featuresCount: F,
                features: dst,
                out int label01,
                delimiter: options.Delimiter,
                trimAsciiWhitespace: options.TrimAsciiWhitespace))
                {
                    labels[rows] = (byte)label01;
                    rows++;
                }
                else
                {
                    bad++;
                    if (options.ThrowOnBadRow)
                    {
                        batch.Rows = rows;
                        throw new FormatException($"Bad CSV row at batch row={rows},badCount={bad}. Line (first 64 bytes):{Preview(line)}");
                    }
                    // else skip
                }
            }

            batch.Rows = rows;
            return batch;

            static string Preview(ReadOnlySpan<byte> line)
            {
                int take = Math.Min(64, line.Length);
                // safe debug-only; allocates string
                return System.Text.Encoding.UTF8.GetString(line.Slice(0, take));
            }
        }

        /// <summary>
        /// Удобно:загрузка из .csv файла.
        /// </summary>
        public static HiggsBatch LoadFromCsvFile(
        string path,
        int maxRows,
        HiggsFastBatchLoaderOptions? options = null)
        {
            using var fs = File.OpenRead(path);
            return LoadFromStream(fs, maxRows, options);
        }

        /// <summary>
        /// Удобно:загрузка из .gz (читает и распаковывает потоково).
        /// </summary>
        public static HiggsBatch LoadFromGZipFile(
        string path,
        int maxRows,
        HiggsFastBatchLoaderOptions? options = null)
        {
            using var fs = File.OpenRead(path);
            using var gz = new GZipStream(fs, CompressionMode.Decompress, leaveOpen: false);
            return LoadFromStream(gz, maxRows, options);
        }
    }
}
