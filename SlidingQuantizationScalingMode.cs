using System;
using System.Collections.Generic;
using System.Linq;
using System.Text;
using System.Threading.Tasks;

namespace SlidingRank.ML
{
    public enum SlidingQuantizationScalingMode
    {
        /// <summary>Классика:Min/Max по данным.</summary>
        MinMax = 0,

        /// <summary>
        /// Робастный режим:границы квантования берутся как mean ± Z*std
        /// (и дополнительно клипуются внутрь наблюдённых min/max).
        /// </summary>
        MeanStdClip = 1
    }
}

