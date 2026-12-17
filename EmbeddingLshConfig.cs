using System;
using System.Reflection;

namespace SlidingRank.FastOps
{
    /// <summary>
    /// Конфиг для Random Hyperplane LSH (cosine/dot).
    /// </summary>
    [Obfuscation(Exclude = true, Feature = "all")]
    public readonly record struct EmbeddingLshConfig(
    int Bands,
    int BitsPerBand,
    int MaxCandidates,
    int Seed)
    {
        public int TotalBits => Bands * BitsPerBand;

        public void Validate()
        {
            if (Bands <= 0) throw new ArgumentOutOfRangeException(nameof(Bands));
            if (BitsPerBand <= 0 || BitsPerBand > 16) // ключ бэнда помещаем в ushort/uint
                throw new ArgumentOutOfRangeException(nameof(BitsPerBand), "BitsPerBand should be 1..16 for this implementation.");
            if (MaxCandidates <= 0) throw new ArgumentOutOfRangeException(nameof(MaxCandidates));
        }
    }
}
