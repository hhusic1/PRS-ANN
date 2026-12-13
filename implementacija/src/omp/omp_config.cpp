#include "omp_config.hpp"

#include <algorithm>
#include <charconv>
#include <omp.h>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#if !defined(_WIN32_WINNT) || _WIN32_WINNT < 0x0A00
#undef _WIN32_WINNT
#define _WIN32_WINNT 0x0A00 // GetSystemCpuSetInformation (Windows 10)
#endif
#include <windows.h>
#endif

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

    OmpConfig parse_omp_spec(std::string_view spec)
    {
        auto positive = [spec](std::string_view s)
        {
            int value = 0;
            const auto [end, err] = std::from_chars(s.data(), s.data() + s.size(), value);
            if (s.empty() || err != std::errc{} || end != s.data() + s.size() || value < 1)
                throw std::invalid_argument("neispravan raspored '" + std::string(spec) +
                                            "' (komad i broj blokova moraju biti cijeli brojevi >= 1)");
            return value;
        };
        OmpConfig c;
        const std::size_t slash = spec.find('/');
        const std::string_view head = spec.substr(0, slash);
        const std::size_t colon = head.find(':');
        c.schedule = parse_schedule(head.substr(0, colon));
        if (colon != std::string_view::npos)
            c.chunk = positive(head.substr(colon + 1));
        if (slash != std::string_view::npos)
            c.blocks_per_thread = positive(spec.substr(slash + 1));
        return c;
    }

    namespace
    {
        // Za svaki logički procesor (grupa * 64 + broj): 1 ako je niže klase
        // efikasnosti od najjače (E-jezgro na Alder Lake), inače 0.
        const std::vector<unsigned char>& efficiency_table()
        {
            static const std::vector<unsigned char> table = []
            {
                std::vector<unsigned char> e;
#ifdef _WIN32
                ULONG len = 0;
                GetSystemCpuSetInformation(nullptr, 0, &len, GetCurrentProcess(), 0);
                std::vector<char> buf(len);
                if (len == 0 || !GetSystemCpuSetInformation(reinterpret_cast<PSYSTEM_CPU_SET_INFORMATION>(buf.data()),
                                                            len, &len, GetCurrentProcess(), 0))
                    return e;
                std::vector<std::pair<std::size_t, BYTE>> cls;
                BYTE top = 0;
                for (ULONG off = 0; off < len;)
                {
                    const auto* info = reinterpret_cast<const SYSTEM_CPU_SET_INFORMATION*>(buf.data() + off);
                    if (info->Type == CpuSetInformation)
                    {
                        cls.emplace_back(info->CpuSet.Group * 64u + info->CpuSet.LogicalProcessorIndex,
                                         info->CpuSet.EfficiencyClass);
                        top = std::max(top, info->CpuSet.EfficiencyClass);
                    }
                    off += info->Size;
                }
                for (const auto& [i, c] : cls)
                {
                    if (e.size() <= i)
                        e.resize(i + 1, 0);
                    e[i] = c < top ? 1 : 0;
                }
#endif
                return e;
            }();
            return table;
        }
    }

    bool on_efficiency_core()
    {
#ifdef _WIN32
        const std::vector<unsigned char>& t = efficiency_table();
        PROCESSOR_NUMBER p;
        GetCurrentProcessorNumberEx(&p);
        const std::size_t i = p.Group * 64u + p.Number;
        return i < t.size() && t[i] != 0;
#else
        return false;
#endif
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
