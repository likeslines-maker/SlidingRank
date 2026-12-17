namespace SlidingRank.Core
{
    public interface IRankDecomposer<T> where T : notnull
    {
        IEnumerable<RankBlock> Decompose(T value);
        T Compose(IEnumerable<RankBlock> blocks);
        int GetBase();
    }

    public readonly struct RankBlock : IEquatable<RankBlock>
    {
        public int Rank { get; }
        public int Value { get; }

        public RankBlock(int rank, int value)
        {
            Rank = rank;
            Value = value;
        }

        public override string ToString() => $"[Rank={Rank}, Value={Value}]";

        public bool Equals(RankBlock other)
        {
            return Rank == other.Rank && Value == other.Value;
        }

        public override int GetHashCode()
        {
            return HashCode.Combine(Rank, Value);
        }

        public override bool Equals(object obj)
        {
            return obj is RankBlock other && Equals(other);
        }

        public static bool operator ==(RankBlock left, RankBlock right)
        {
            return left.Equals(right);
        }

        public static bool operator !=(RankBlock left, RankBlock right)
        {
            return !left.Equals(right);
        }
    }
}