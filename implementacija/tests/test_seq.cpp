// Mali testovi za slučajeve koje pravi podaci (SIFT) ne pokrivaju.
// Pokretanje: build/Release/ann_tests  (ili `ctest --test-dir build/Release`)
//
// Bez test-frameworka, da nema dodatnih zavisnosti: svaki test vraća true/false.

#include "bruteforce.hpp"
#include "eval.hpp"
#include "ivf_index.hpp"
#include "ivf_io.hpp"
#include "ivf_u8.hpp"
#include "kmeans.hpp"
#include "topk.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>

namespace
{
    int failures = 0;

    void expect(bool condition, const char* what)
    {
        std::printf("  [%s] %s\n", condition ? " OK " : "FAIL", what);
        if (!condition)
            ++failures;
    }

    // K-means sa duplikatima: 90 identičnih tačaka (nule) + 20 različitih.
    // Inicijalizacija će skoro sigurno izabrati više nula -> identični
    // centroidi -> svi osim prvog (manji indeks pobjeđuje pri jednakoj
    // udaljenosti) ostaju PRAZNI. Kod za prazne klastere mora ih premjestiti
    // na najdalje tačke, tako da na kraju nema praznih (15 klastera, a 21
    // različita vektora, pa je to moguće).
    void test_kmeans_empty_clusters()
    {
        std::puts("k-means: prazni klasteri (duplikati)");
        constexpr std::size_t n = 110, d = 8, nlist = 15;
        ann::FloatMatrix data;
        data.n = n;
        data.d = d;
        data.values = simd::AlignedFloats(n * d);
        std::memset(data.values.data(), 0, n * d * sizeof(float));
        for (std::size_t i = 90; i < n; ++i)
            for (std::size_t j = 0; j < d; ++j)
                data.values.data()[i * d + j] = static_cast<float>((i - 89) * 10 + j);

        ann::KMeansParams params;
        params.nlist = nlist;
        params.iterations = 10;
        const ann::KMeansResult km = ann::kmeans_train_seq(data, params);

        std::size_t relocated = 0;
        for (const std::size_t r : km.relocated)
            relocated += r;
        std::printf("  (premjesteno praznih klastera ukupno: %zu)\n", relocated);

        expect(relocated > 0, "test zaista pravi prazne klastere");
        expect(std::count(km.final_sizes.begin(), km.final_sizes.end(), std::size_t{ 0 }) == 0,
               "na kraju nema praznih klastera");

        bool finite = true;
        for (std::size_t i = 0; i < nlist * d; ++i)
            finite = finite && std::isfinite(km.centroids.values.data()[i]);
        expect(finite, "centroidi nemaju NaN/inf (nema dijeljenja nulom)");

        bool monotone = true;
        for (std::size_t i = 1; i < km.objective.size(); ++i)
            monotone = monotone && km.objective[i] <= km.objective[i - 1];
        expect(monotone, "ciljna funkcija ne raste");
    }

    void test_kmeans_init()
    {
        std::puts("k-means: inicijalizacija");
        const auto a = ann::kmeans_init_indices(1000, 100, 42);
        const auto b = ann::kmeans_init_indices(1000, 100, 42);
        const auto c = ann::kmeans_init_indices(1000, 100, 43);
        auto sorted = a;
        std::sort(sorted.begin(), sorted.end());
        expect(a == b, "isti seed -> isti indeksi");
        expect(a != c, "drugi seed -> drugi indeksi");
        expect(std::adjacent_find(sorted.begin(), sorted.end()) == sorted.end(), "indeksi su razliciti");
        expect(sorted.back() < 1000, "indeksi su u opsegu");
    }

    ann::FloatMatrix random_matrix(std::size_t n, std::size_t d, std::uint64_t seed)
    {
        ann::FloatMatrix m;
        m.n = n;
        m.d = d;
        m.values = simd::AlignedFloats(n * d);
        for (std::size_t i = 0; i < n * d; ++i)
        {
            seed = seed * 6364136223846793005ULL + 1442695040888963407ULL;
            m.values.data()[i] = static_cast<float>((seed >> 40) % 256); // cijeli 0..255, kao SIFT
        }
        return m;
    }

    // Provjera listi mora PROĆI za ispravan indeks i PASTI kad se struktura
    // namjerno pokvari (inače provjera ništa ne dokazuje).
    void test_ivf_lists_check()
    {
        std::puts("IVF: provjera listi hvata greske");
        const ann::FloatMatrix base = random_matrix(500, 16, 7);
        ann::KMeansParams km;
        km.iterations = 5;
        ann::IvfFlatSeq index(ann::l2_scalar, km);
        index.train(base, 8);
        index.add(base);
        expect(ann::check_ivf_lists(index.lists(), base, ann::l2_scalar).passed(), "ispravan indeks prolazi");

        // Kopija listi koja se može kvariti.
        auto copy_lists = [&]()
        {
            ann::IvfLists l;
            const ann::IvfLists& s = index.lists();
            l.centroids.n = s.centroids.n;
            l.centroids.d = s.centroids.d;
            l.centroids.values = simd::AlignedFloats(s.centroids.n * s.centroids.d);
            std::memcpy(l.centroids.values.data(), s.centroids.values.data(), s.centroids.n * s.centroids.d * sizeof(float));
            l.offset = s.offset;
            l.list_data = simd::AlignedFloats(s.n * s.d());
            std::memcpy(l.list_data.data(), s.list_data.data(), s.n * s.d() * sizeof(float));
            l.list_ids = s.list_ids;
            l.n = s.n;
            return l;
        };

        {
            ann::IvfLists l = copy_lists();
            l.offset.back() -= 1;
            expect(!ann::check_ivf_lists(l, base, ann::l2_scalar).offset_ok, "pogresan offset[nlist] se otkriva");
        }
        {
            ann::IvfLists l = copy_lists();
            l.list_ids[3] = l.list_ids[4];
            expect(!ann::check_ivf_lists(l, base, ann::l2_scalar).ids_permutation, "duplikat ID-a se otkriva");
        }
        {
            ann::IvfLists l = copy_lists();
            l.list_data.data()[5] += 1.0f;
            expect(!ann::check_ivf_lists(l, base, ann::l2_scalar).data_ok, "izmijenjen vektor se otkriva");
        }
        {
            // Zamjena prvog vektora iz liste 0 i prvog iz liste 1 (podaci i ID
            // zajedno): struktura je konzistentna, ali vektori su u pogrešnim listama.
            ann::IvfLists l = copy_lists();
            const std::size_t d = l.d();
            const std::size_t a = l.offset[0], b = l.offset[1];
            for (std::size_t j = 0; j < d; ++j)
                std::swap(l.list_data.data()[a * d + j], l.list_data.data()[b * d + j]);
            std::swap(l.list_ids[a], l.list_ids[b]);
            expect(!ann::check_ivf_lists(l, base, ann::l2_scalar).nearest_ok, "vektor u pogresnoj listi se otkriva");
        }
    }

    // Pretraga: nprobe == nlist mora biti identična brute-force-u (podaci su
    // cijeli brojevi 0..255, pa ima mnogo jednakih udaljenosti i tie-break se
    // zaista testira). nprobe = 1 skenira tačno jednu listu.
    void test_ivf_search()
    {
        std::puts("IVF: pretraga");
        const ann::FloatMatrix base = random_matrix(600, 4, 11); // d = 4: mnogo jednakih udaljenosti
        const ann::FloatMatrix queries = random_matrix(50, 4, 12);
        ann::KMeansParams km;
        km.iterations = 5;
        ann::IvfFlatSeq index(ann::l2_scalar, km);
        index.train(base, 10);
        index.add(base);

        const std::size_t k = 20;
        std::size_t scanned = 0;
        const ann::SearchResult full = index.search(queries, k, 10, &scanned);
        const ann::SearchResult bf = ann::bruteforce_knn(base, queries, k, ann::l2_scalar);
        expect(full.ids == bf.ids && full.distances == bf.distances, "nprobe == nlist: identicno brute-force-u");
        expect(scanned == queries.n * base.n, "nprobe == nlist: skenirana cijela baza za svaki upit");

        const ann::SearchResult over = index.search(queries, k, 1000, nullptr);
        expect(over.ids == full.ids, "nprobe > nlist se svodi na nlist");

        bool ties = false;
        for (std::size_t i = 1; i < bf.distances.size(); ++i)
            ties = ties || (i % k != 0 && bf.distances[i] == bf.distances[i - 1]);
        expect(ties, "test zaista sadrzi jednake udaljenosti");

        // nprobe = 1: broj skeniranih = zbir dužina listi najbližeg centroida.
        const ann::IvfLists& L = index.lists();
        std::size_t expected = 0;
        std::vector<ann::Neighbor> probes;
        for (std::size_t q = 0; q < queries.n; ++q)
        {
            ann::select_probes(queries.row(q), L.centroids, ann::l2_scalar, 1, probes);
            expected += L.list_size(static_cast<std::size_t>(probes[0].id));
        }
        index.search(queries, k, 1, &scanned);
        expect(scanned == expected, "nprobe = 1: skenira se samo najbliza lista");

        // Više kandidata nego u listi: k = 600 > dužina bilo koje liste.
        const ann::SearchResult padded = index.search(queries, 600, 1, nullptr);
        bool pad_ok = true;
        for (std::size_t q = 0; q < queries.n; ++q)
        {
            const std::int32_t* ids = padded.ids.data() + q * 600;
            pad_ok = pad_ok && ids[0] >= 0 && ids[599] == -1;
        }
        expect(pad_ok, "manje kandidata od k: ostatak je -1");
    }

    // Čuvanje indeksa na disk (za mjerenja na identičnom indeksu): učitan
    // indeks mora biti bit-identičan originalu i davati iste rezultate, a
    // pokvaren, skraćen ili tuđi fajl mora se odbiti.
    void test_ivf_io()
    {
        std::puts("IVF: cuvanje i ucitavanje indeksa");
        const ann::FloatMatrix base = random_matrix(600, 4, 11);
        const ann::FloatMatrix queries = random_matrix(50, 4, 12);
        ann::KMeansParams km;
        km.iterations = 5;
        ann::IvfFlatSeq index(ann::l2_scalar, km);
        index.train(base, 10);
        index.add(base);

        const std::filesystem::path path = std::filesystem::temp_directory_path() / "prs_ann_test_ivf.bin";
        ann::save_ivf_lists(index.lists(), path);
        ann::IvfFlatSeq loaded(ann::l2_scalar);
        loaded.set_lists(ann::load_ivf_lists(path));

        const ann::IvfLists& a = index.lists();
        const ann::IvfLists& b = loaded.lists();
        auto same = [](const simd::AlignedFloats& x, const simd::AlignedFloats& y)
        {
            return x.size() == y.size() && std::memcmp(x.data(), y.data(), x.size() * sizeof(float)) == 0;
        };
        expect(b.centroids.n == a.centroids.n && b.centroids.d == a.centroids.d &&
                   same(a.centroids.values, b.centroids.values),
               "centroidi identicni");
        expect(b.offset == a.offset && b.n == a.n, "offset i n identicni");
        expect(same(a.list_data, b.list_data) && b.list_ids == a.list_ids, "liste identicne");
        const ann::SearchResult r1 = index.search(queries, 20, 3);
        const ann::SearchResult r2 = loaded.search(queries, 20, 3);
        expect(r1.ids == r2.ids && r1.distances == r2.distances, "pretraga sa ucitanim indeksom identicna");

        expect(ann::ivf_lists_match(b, 10, 4, 600), "indeks odgovara svom nlist, d i n");
        expect(!ann::ivf_lists_match(b, 11, 4, 600) && !ann::ivf_lists_match(b, 10, 8, 600) &&
                   !ann::ivf_lists_match(b, 10, 4, 601),
               "indeks za drugi nlist, d ili n se prepoznaje");
        const ann::FloatMatrix other = random_matrix(600, 4, 99); // isti n i d, drugi vektori
        expect(ann::ivf_lists_match_base(b, base), "indeks odgovara svojoj bazi (ID-evi i vektori)");
        expect(!ann::ivf_lists_match_base(b, other), "indeks za drugi skup istih dimenzija se prepoznaje");

        auto load_throws = [&]()
        {
            try
            {
                ann::load_ivf_lists(path);
                return false;
            }
            catch (const std::runtime_error&)
            {
                return true;
            }
        };
        {
            std::fstream f(path, std::ios::in | std::ios::out | std::ios::binary);
            f.seekp(0);
            f.put('X');
        }
        expect(load_throws(), "pogresan magicni niz se odbija");

        ann::save_ivf_lists(index.lists(), path);
        ann::IvfLists broken = ann::load_ivf_lists(path);
        std::filesystem::resize_file(path, std::filesystem::file_size(path) - 4);
        expect(load_throws(), "skracen fajl se odbija");
        std::filesystem::remove(path);

        bool rejected = false;
        try
        {
            broken.offset.back() -= 1;
            ann::IvfFlatSeq other(ann::l2_scalar);
            other.set_lists(std::move(broken));
        }
        catch (const std::invalid_argument&)
        {
            rejected = true;
        }
        expect(rejected, "set_lists odbija nekonzistentne liste");
    }

    // Registar udaljenosti: ivf-bench bira funkciju po imenu, pa poznato ime
    // mora dati pravu funkciju, a nepoznato nullptr (ne neku podrazumijevanu).
    void test_distance_registry()
    {
        std::puts("udaljenosti: registar po imenu");
        const ann::DistanceVariant* scalar = ann::find_distance("scalar");
        expect(scalar != nullptr && scalar->fn == ann::l2_scalar && !scalar->needs_avx2_fma,
               "\"scalar\" je l2_scalar, bez AVX2");
        expect(ann::find_distance("nepostoji") == nullptr, "nepoznato ime daje nullptr");
        expect(!ann::distance_variants().empty() && std::string(ann::distance_variants().front().name) == "scalar",
               "spisak varijanti pocinje skalarnom referencom");
    }

    // Optimizovane udaljenosti (docs/vtune/) moraju dati isti rezultat kao
    // skalarna referenca. Za cijele brojeve 0..255 (kao SIFT) su sve međusume
    // tačne u floatu (zbir < 2^24), pa rezultat mora biti BIT-IDENTIČAN bez
    // obzira na redoslijed sabiranja i FMA. Za necijele vrijednosti dozvoljena
    // je relativna greška zaokruživanja. Dimenzije koje nisu višekratnik 8 ili
    // 32 provjeravaju ostatak petlje.
    void test_distance_variants()
    {
        std::puts("udaljenosti: optimizovane varijante == skalarna referenca");
        const bool avx = ann::cpu_has_avx2_fma();
        if (!avx)
            std::puts("  (procesor nema AVX2/FMA: AVX2 varijante se preskacu)");
        // AVX2 varijante postoje samo na x86 (na Apple M / ARM nisu u registru).
        std::vector<const char*> names = { "scalar4", "scalar8", "scalar16", "auto", "omp" };
#if defined(__x86_64__) || defined(__i386__)
        names.push_back("avx2");
        names.push_back("avx2x4");
        names.push_back("avx2x8");
        names.push_back("avx2x16");
#endif
        for (const char* name : names)
        {
            const ann::DistanceVariant* v = ann::find_distance(name);
            expect(v != nullptr, (std::string(name) + " postoji u registru").c_str());
            if (v == nullptr || (v->needs_avx2_fma && !avx))
                continue;
            bool exact = true, close = true;
            // 63..65, 127..129 i 255..257: ostatak petlje kod koraka od 64 i 128 (x8, x16).
            // Zbir za d = 257 je još uvijek < 2^24 (257 * 255^2), pa ostaje tačan.
            for (const std::size_t d : { 1, 7, 8, 31, 32, 33, 63, 64, 65, 127, 128, 129, 130, 255, 256, 257 })
            {
                const ann::FloatMatrix ints = random_matrix(2, d, 100 + d);
                exact = exact && v->fn(ints.row(0), ints.row(1), d) == ann::l2_scalar(ints.row(0), ints.row(1), d);

                std::vector<float> a(d), b(d);
                for (std::size_t j = 0; j < d; ++j)
                {
                    a[j] = ints.row(0)[j] / 7.0f + 0.1f;
                    b[j] = ints.row(1)[j] / 7.0f;
                }
                const float ref = ann::l2_scalar(a.data(), b.data(), d);
                const float got = v->fn(a.data(), b.data(), d);
                close = close && std::fabs(got - ref) <= 1e-5f * std::max(1.0f, std::fabs(ref));
            }
            expect(exact, (std::string(name) + ": cijeli brojevi identicno skalarnoj (d = 1..257)").c_str());
            expect(close, (std::string(name) + ": necijeli brojevi, relativna greska < 1e-5").c_str());
        }
    }

    // uint8 skladište (docs/vtune/izvjestaj.md, sekcija 8a): SIFT vrijednosti
    // su cijeli brojevi 0..255, pa se čuvaju u 1 bajt bez gubitka. Sve ostalo
    // mora biti odbijeno, inače bi pretraga tiho dala drugačije rezultate.
    void test_u8_conversion()
    {
        std::puts("uint8: pretvaranje bez gubitka");
        const float ok[] = { 0.0f, 1.0f, 128.0f, 255.0f };
        std::uint8_t out[4] = {};
        expect(ann::to_u8_exact(ok, 4, out) && out[0] == 0 && out[1] == 1 && out[2] == 128 && out[3] == 255,
               "cijeli brojevi 0..255 se pretvaraju tacno");
        bool all_rejected = true;
        for (const float bad : { 0.5f, -1.0f, 256.0f, std::nanf("") })
        {
            std::uint8_t o = 0;
            all_rejected = all_rejected && !ann::to_u8_exact(&bad, 1, &o);
        }
        expect(all_rejected, "0.5, -1, 256 i NaN se odbijaju");
    }

    // uint8 udaljenosti moraju biti tačno jednake float referenci (cijeli
    // brojevi, zbir < 2^24). Dimenzije pogađaju korak od 16 i 64 elementa i
    // ostatak petlje; najveća razlika (0 naspram 255) provjerava prekoračenje.
    void test_u8_distances()
    {
        std::puts("uint8: udaljenosti == skalarna referenca");
        const bool avx = ann::cpu_has_avx2_fma();
        std::vector<const char*> names = { "u8" };
#if defined(__x86_64__) || defined(__i386__)
        names.push_back("u8avx2");
#endif
        for (const char* name : names)
        {
            const ann::U8DistanceVariant* v = ann::find_u8_distance(name);
            expect(v != nullptr, (std::string(name) + " postoji u registru").c_str());
            if (v == nullptr || (v->needs_avx2 && !avx))
                continue;
            bool exact = true;
            for (const std::size_t d : { 1, 7, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 130, 255, 256, 257 })
            {
                const ann::FloatMatrix ints = random_matrix(2, d, 300 + d);
                std::vector<std::uint8_t> a(d), b(d);
                exact = exact && ann::to_u8_exact(ints.row(0), d, a.data()) && ann::to_u8_exact(ints.row(1), d, b.data());
                exact = exact && static_cast<float>(v->fn(a.data(), b.data(), d)) ==
                                     ann::l2_scalar(ints.row(0), ints.row(1), d);
            }
            expect(exact, (std::string(name) + ": identicno skalarnoj (d = 1..257)").c_str());
            const std::vector<std::uint8_t> zero(257, 0), full(257, 255);
            expect(v->fn(zero.data(), full.data(), 257) == 257u * 255u * 255u,
                   (std::string(name) + ": najveca udaljenost (0 naspram 255) bez prekoracenja").c_str());
        }
    }

    // TopK prag (za filtriranje prije heapa): full() kad ima k kandidata,
    // worst() je najlošiji od njih (vrh heapa).
    void test_topk_threshold()
    {
        std::puts("top-k: prag (full, worst)");
        ann::TopK heap(3);
        heap.push(5.0f, 1);
        heap.push(2.0f, 2);
        const bool not_full = !heap.full();
        heap.push(9.0f, 3);
        const bool full_9 = heap.full() && heap.worst() == 9.0f;
        heap.push(4.0f, 4); // izbacuje 9
        expect(not_full && full_9 && heap.full() && heap.worst() == 5.0f, "full() i worst() prate najlosijeg od k");
    }

    // Blok-jezgro: udaljenosti jednog upita (int16) do `count` uzastopnih
    // vektora. Mora se slagati sa pojedinačnim udaljenostima za svaki count
    // (i ostatak kod obrade po 4 vektora) i svaki d (i ostatak kod koraka 16),
    // i ne smije pisati izvan out[0..count).
    void test_u8_batch_kernels()
    {
        std::puts("uint8: blok-jezgro == pojedinacne udaljenosti");
        std::vector<std::pair<const char*, ann::U8BatchFn>> fns = { { "scalar", ann::l2_u8_batch_scalar } };
#if defined(__x86_64__) || defined(__i386__)
        if (ann::cpu_has_avx2_fma())
            fns.push_back({ "avx2", ann::l2_u8_batch_avx2 });
#endif
        for (const auto& [name, fn] : fns)
        {
            bool ok = true;
            for (const std::size_t d : { 1, 15, 16, 17, 64, 128, 130, 257 })
                for (const std::size_t count : { 0, 1, 3, 4, 5, 8, 13 })
                {
                    const ann::FloatMatrix m = random_matrix(count + 1, d, 500 + d * 31 + count);
                    std::vector<std::uint8_t> u((count + 1) * d);
                    ok = ok && ann::to_u8_exact(m.values.data(), u.size(), u.data());
                    std::vector<std::int16_t> q(u.begin(), u.begin() + static_cast<std::ptrdiff_t>(d));
                    std::vector<std::uint32_t> out(count + 1, 0xFFFFFFFFu);
                    fn(q.data(), u.data() + d, count, d, out.data());
                    for (std::size_t j = 0; j < count; ++j)
                        ok = ok && out[j] == ann::l2_u8_scalar(u.data(), u.data() + (j + 1) * d, d);
                    ok = ok && out[count] == 0xFFFFFFFFu;
                }
            const std::vector<std::int16_t> zero(257, 0);
            const std::vector<std::uint8_t> full(257 * 5, 255);
            std::vector<std::uint32_t> big(5, 0);
            fn(zero.data(), full.data(), 5, 257, big.data());
            ok = ok && std::all_of(big.begin(), big.end(), [](std::uint32_t x) { return x == 257u * 255u * 255u; });
            expect(ok, (std::string(name) + ": d = 1..257, count = 0..13, najveca udaljenost, bez pisanja van").c_str());
        }
    }

    // uint8 pretraga mora dati iste ID-eve, udaljenosti i broj skeniranih
    // vektora kao float pretraga, i odbiti indeks ili upit koji nije cijeli
    // broj 0..255.
    void test_ivf_u8_search()
    {
        std::puts("IVF uint8: pretraga identicna float pretrazi");
        const ann::FloatMatrix base = random_matrix(600, 32, 21);
        const ann::FloatMatrix queries = random_matrix(40, 32, 22);
        ann::KMeansParams km;
        km.iterations = 5;
        ann::IvfFlatSeq index(ann::l2_scalar, km);
        index.train(base, 10);
        index.add(base);

        const std::size_t k = 10;
        expect(!ann::u8_distance_variants().empty(), "postoji bar jedna uint8 varijanta");
#if defined(__x86_64__) || defined(__i386__)
        expect(ann::find_u8_distance("u8avx2b") != nullptr && ann::find_u8_distance("u8avx2bq") != nullptr,
               "blok varijante u8avx2b i u8avx2bq postoje u registru");
#endif
        for (const ann::U8DistanceVariant& v : ann::u8_distance_variants())
        {
            if (v.needs_avx2 && !ann::cpu_has_avx2_fma())
                continue;
            const ann::IvfFlatU8 u8 = ann::make_ivf_u8(index.lists(), v);
            // (k, nprobe): obično; manje kandidata od k (dopuna -1); nprobe > nlist.
            bool same = true;
            for (const auto& [kk, np] : { std::pair<std::size_t, std::size_t>{ k, 3 }, { 100, 1 }, { k, 1000 } })
            {
                std::size_t scanned_f = 0, scanned_u = 0;
                const ann::SearchResult ref = index.search(queries, kk, np, &scanned_f);
                const ann::SearchResult got = u8.search(queries, kk, np, &scanned_u);
                same = same && got.ids == ref.ids && got.distances == ref.distances && scanned_u == scanned_f;
            }
            expect(same, (std::string(v.name) + ": isti ID-evi, udaljenosti i broj skeniranih (3 slucaja)").c_str());

            ann::FloatMatrix bad_query = random_matrix(1, 32, 24);
            bad_query.values.data()[0] = 1.5f;
            bool threw = false;
            try
            {
                u8.search(bad_query, k, 3);
            }
            catch (const std::invalid_argument&)
            {
                threw = true;
            }
            expect(threw, (std::string(v.name) + ": upit koji nije cijeli broj 0..255 se odbija").c_str());
        }

        ann::FloatMatrix frac = random_matrix(100, 4, 23);
        frac.values.data()[5] = 0.5f;
        ann::IvfFlatSeq fi(ann::l2_scalar, km);
        fi.train(frac, 4);
        fi.add(frac);
        bool threw = false;
        try
        {
            const ann::IvfFlatU8 bad(fi.lists(), ann::l2_u8_scalar);
        }
        catch (const std::invalid_argument&)
        {
            threw = true;
        }
        expect(threw, "indeks sa vrijednoscu koja nije cijeli broj 0..255 se odbija");
    }

    void test_topk_ties()
    {
        std::puts("top-k: jednake udaljenosti i manje od k kandidata");
        ann::TopK heap(3);
        // Ubacujemo obrnutim redom ID-eva: pri jednakoj udaljenosti mora
        // pobijediti manji ID, bez obzira na redoslijed ubacivanja.
        for (const int id : { 9, 7, 5, 3, 1 })
            heap.push(4.0f, id);
        heap.push(1.0f, 8);
        std::int32_t ids[3];
        float dists[3];
        heap.write_sorted(ids, dists);
        expect(ids[0] == 8 && ids[1] == 1 && ids[2] == 3, "redoslijed 8, 1, 3");
        expect(dists[0] == 1.0f && dists[1] == 4.0f && dists[2] == 4.0f, "udaljenosti rastu");

        heap.push(2.0f, 5);
        heap.write_sorted(ids, dists);
        expect(ids[0] == 5 && ids[1] == -1 && ids[2] == -1, "nedostajuci su -1");
        expect(std::isinf(dists[1]) && std::isinf(dists[2]), "nedostajuci imaju +inf");
    }
}

int main()
{
    test_kmeans_init();
    test_kmeans_empty_clusters();
    test_topk_ties();
    test_ivf_lists_check();
    test_ivf_search();
    test_ivf_io();
    test_distance_registry();
    test_distance_variants();
    test_u8_conversion();
    test_u8_distances();
    test_topk_threshold();
    test_u8_batch_kernels();
    test_ivf_u8_search();
    std::printf("\n%s (%d gresaka)\n", failures == 0 ? "SVI TESTOVI PROSLI" : "NEKI TESTOVI NISU PROSLI", failures);
    return failures == 0 ? 0 : 1;
}
