cmake_minimum_required(VERSION 3.20)
project(PRS_ANN VERSION 0.1 LANGUAGES CXX)

# ---------------------------------------------------------------------------
# Osnovna podešavanja
# ---------------------------------------------------------------------------
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(MSVC)
  # MSVC podržava samo OpenMP 2.0 (nema `omp simd reduction`), vidi CLAUDE.md.
  message(FATAL_ERROR "MSVC nije podržan. Koristiti GCC iz MSYS2 UCRT64 (ili clang).")
endif()

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Debug ili Release" FORCE)
endif()

# Debug: bez optimizacije, sa simbolima. Release: sva mjerenja.
# RelWithDebInfo: isti kod kao Release, plus simboli (-g) za VTune
# (docs/vtune/); -g ne mijenja generisani kod, samo dodaje debug informacije.
set(CMAKE_CXX_FLAGS_DEBUG "-O0 -g")
set(CMAKE_CXX_FLAGS_RELEASE "-O3 -DNDEBUG")
set(CMAKE_CXX_FLAGS_RELWITHDEBINFO "-O3 -DNDEBUG -g")

# -march=native je x86 zastavica; na ARM-u (npr. Apple M-čipovi) ekvivalent je
# -mcpu=native. Zato se bira prema arhitekturi, da projekat radi i na Macu.
string(TOLOWER "${CMAKE_SYSTEM_PROCESSOR}" ANN_CPU)
if(ANN_CPU MATCHES "^(x86_64|amd64|x64|i[3-6]86)$")
  set(ANN_IS_X86 ON)
  set(ANN_NATIVE_FLAG -march=native)
elseif(ANN_CPU MATCHES "^(arm64|aarch64)$")
  set(ANN_IS_X86 OFF)
  set(ANN_NATIVE_FLAG -mcpu=native)
else()
  set(ANN_IS_X86 OFF)
  set(ANN_NATIVE_FLAG "")
endif()

# MinGW (MSYS2) na Windowsu: statičko linkovanje runtime biblioteka
# (libstdc++, libgcc, winpthread, kasnije libgomp). Inače program pri
# pokretanju traži libstdc++-6.dll po PATH-u i može učitati tuđu, stariju
# verziju (npr. iz QEMU-a ili Git-a) -> pada bez ispisa sa 0xC0000139
# ("entry point not found"). Statički .exe radi nezavisno od PATH-a.
if(MINGW)
  add_link_options(-static)
endif()

# ---------------------------------------------------------------------------
# Biblioteka sa svim verzijama (dijele je program i kasnije testovi/mjerenja)
# ---------------------------------------------------------------------------
add_library(ann_core STATIC
  src/common/bench.cpp
  src/common/dataset.cpp
  src/common/eval.cpp
  src/common/ivf_io.cpp
  src/distance/l2_scalar.cpp
  src/distance/l2_unrolled.cpp
  src/distance/l2_auto.cpp
  src/distance/l2_omp.cpp
  src/distance/l2_avx2.cpp
  src/distance/l2_u8.cpp
  src/distance/registry.cpp
  src/seq/bruteforce_seq.cpp
  src/seq/kmeans_seq.cpp
  src/seq/ivf_seq.cpp
  src/seq/ivf_u8.cpp
  # OpenMP faza (docs/openmp/)
  src/omp/omp_config.cpp
  src/omp/kmeans_omp.cpp
  src/omp/ivf_omp.cpp
  src/omp/imbalance.cpp
  src/omp/ivf_u8_omp.cpp
  src/omp/commands.cpp
)
target_include_directories(ann_core PUBLIC include)

# OpenMP (GCC: libgomp; macOS: libomp, vidi README). PUBLIC: i program i testovi
# se linkuju sa OpenMP bibliotekom, jer je ann_core koristi.
#
# macOS: Apple clang nema OpenMP, a libomp iz Homebrew-a nije u standardnim
# putanjama (keg-only), pa FindOpenMP-u treba njegov prefiks. Ako OpenMP_ROOT
# nije zadat, uzima se `brew --prefix libomp`. Ručno: -DOpenMP_ROOT=<putanja>.
# Nije provjereno na Macu (vidi README, sekcija OpenMP).
if(APPLE AND NOT OpenMP_ROOT AND NOT DEFINED ENV{OpenMP_ROOT})
  find_program(ANN_BREW brew)
  if(ANN_BREW)
    execute_process(COMMAND "${ANN_BREW}" --prefix libomp
                    OUTPUT_VARIABLE ANN_LIBOMP_PREFIX OUTPUT_STRIP_TRAILING_WHITESPACE
                    RESULT_VARIABLE ANN_BREW_RC ERROR_QUIET)
    if(ANN_BREW_RC EQUAL 0 AND EXISTS "${ANN_LIBOMP_PREFIX}/include/omp.h")
      set(OpenMP_ROOT "${ANN_LIBOMP_PREFIX}")
      message(STATUS "OpenMP: libomp iz Homebrew-a (${OpenMP_ROOT})")
    endif()
  endif()
endif()
find_package(OpenMP REQUIRED)
target_link_libraries(ann_core PUBLIC OpenMP::OpenMP_CXX)
target_compile_options(ann_core PUBLIC
  -Wall -Wextra -Wpedantic
  # Zabrana spajanja a*b + c u FMA kod skalarnog koda. Apple clang to radi po
  # defaultu, GCC na x86 bez -mfma ne može, pa bi se udaljenosti razlikovale u
  # zadnjim bitima između računara. Sekvencijalna verzija je referenca i mora
  # davati iste rezultate svuda. (AVX2 intrinsici _mm256_fmadd_ps nisu
  # pogođeni: to je eksplicitna FMA instrukcija, ne spajanje kompajlera.)
  -ffp-contract=off
  $<$<CONFIG:Release,RelWithDebInfo>:${ANN_NATIVE_FLAG}>
)

# Skalarna referenca mora ostati skalarna, i u Release buildu (kao u Lab 1).
# Isto i skalarna verzija sa 4 akumulatora (VTune eksperiment, docs/vtune/).
if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
  set_source_files_properties(src/distance/l2_scalar.cpp src/distance/l2_unrolled.cpp src/distance/l2_u8.cpp
    PROPERTIES COMPILE_OPTIONS "-fno-tree-vectorize")
elseif(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  set_source_files_properties(src/distance/l2_scalar.cpp src/distance/l2_unrolled.cpp src/distance/l2_u8.cpp
    PROPERTIES COMPILE_OPTIONS "-fno-vectorize;-fno-slp-vectorize")
endif()

# omp simd verzija: samo simd direktive, bez OpenMP runtime-a (GCC i clang).
set_source_files_properties(src/distance/l2_omp.cpp PROPERTIES COMPILE_OPTIONS "-fopenmp-simd")

# AVX2 + FMA intrinsici samo na x86 (na ARM-u je sadržaj fajla isključen #if-om).
if(ANN_IS_X86)
  set_source_files_properties(src/distance/l2_avx2.cpp
    PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma")
endif()

# ---------------------------------------------------------------------------
# Program
# ---------------------------------------------------------------------------
add_executable(prs_ann src/main.cpp)
target_link_libraries(prs_ann PRIVATE ann_core)

# Testovi za granične slučajeve (prazni klasteri, jednake udaljenosti).
enable_testing()
add_executable(ann_tests tests/test_seq.cpp)
target_link_libraries(ann_tests PRIVATE ann_core)
add_test(NAME ann_tests COMMAND ann_tests)

# Testovi OpenMP verzija: paralelni rezultat mora biti isti kao sekvencijalni.
add_executable(ann_omp_tests tests/test_omp.cpp)
target_link_libraries(ann_omp_tests PRIVATE ann_core)
add_test(NAME ann_omp_tests COMMAND ann_omp_tests)
