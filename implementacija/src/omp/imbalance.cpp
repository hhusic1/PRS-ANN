#include "ivf_index.hpp"

#include <stdexcept>

namespace ann
{
    double imbalance_factor(const IvfLists& lists)
    {
        if (lists.n == 0 || lists.offset.size() < 2)
            throw std::invalid_argument("imbalance_factor: indeks je prazan");
        double sum_sq = 0.0;
        for (std::size_t c = 0; c + 1 < lists.offset.size(); ++c)
        {
            const auto size = static_cast<double>(lists.offset[c + 1] - lists.offset[c]);
            sum_sq += size * size;
        }
        const auto n = static_cast<double>(lists.n);
        return static_cast<double>(lists.offset.size() - 1) * sum_sq / (n * n);
    }
}
