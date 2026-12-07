#include "omp_config.hpp"

#include <charconv>
#include <omp.h>
#include <stdexcept>
#include <string>

namespace ann
{
    Schedule parse_schedule(std::string_view name)
    {
        if (name == "static")
            return Schedule::Static;
        if (name == "dynamic")
            return Schedule::Dynamic;
        if (name == "guided")
            return Schedule::Guided;
        throw std::invalid_argument("nepoznato rasporedjivanje '" + std::string(name) + "' (static, dynamic, guided)");
    }

    const char* schedule_name(Schedule s)
    {
        switch (s)
        {
        case Schedule::Static:
            return "static";
        case Schedule::Dynamic:
            return "dynamic";
        case Schedule::Guided:
            return "guided";
        }
        return "?";
    }

    void apply_omp(const OmpConfig& c)
    {
        if (c.threads > 0)
            omp_set_num_threads(c.threads);
        const omp_sched_t kind = c.schedule == Schedule::Dynamic  ? omp_sched_dynamic
                                 : c.schedule == Schedule::Guided ? omp_sched_guided
                                                                  : omp_sched_static;
        omp_set_schedule(kind, c.chunk);
    }

    namespace
    {
        int parse_positive(std::string_view s, std::string_view whole)
        {
            int value = 0;
            const auto [end, err] = std::from_chars(s.data(), s.data() + s.size(), value);
            if (err != std::errc{} || end != s.data() + s.size() || value < 1)
                throw std::invalid_argument("neispravna lista niti '" + std::string(whole) + "'");
            return value;
        }
    }

    std::vector<int> parse_thread_list(std::string_view s)
    {
        std::vector<int> out;
        std::size_t start = 0;
        while (start <= s.size())
        {
            const std::size_t comma = s.find(',', start);
            const std::string_view part = s.substr(start, comma == std::string_view::npos ? s.npos : comma - start);
            const std::size_t dash = part.find('-');
            if (dash == std::string_view::npos)
                out.push_back(parse_positive(part, s));
            else
            {
                const int from = parse_positive(part.substr(0, dash), s);
                const int to = parse_positive(part.substr(dash + 1), s);
                if (to < from)
                    throw std::invalid_argument("neispravna lista niti '" + std::string(s) + "' (opseg unazad)");
                for (int t = from; t <= to; ++t)
                    out.push_back(t);
            }
            if (comma == std::string_view::npos)
                break;
            start = comma + 1;
        }
        return out;
    }
}
