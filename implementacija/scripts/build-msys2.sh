#!/usr/bin/env bash
# Direktan build bez CMake-a (MSYS2 UCRT64 GCC), iste zastavice kao CMakeLists.txt
# u RelWithDebInfo: -O3 -DNDEBUG -g -march=native, plus zastavice po fajlu.
# Koristi se na računaru bez CMake-a (mjerenja u docs/vtune/ i docs/openmp/).
#
# Upotreba (iz korijena repoa):
#   bash implementacija/scripts/build-msys2.sh implementacija build/provjera
# Pravi <izlaz>/prs_ann.exe, <izlaz>/ann_tests.exe i <izlaz>/ann_omp_tests.exe.
set -u
export PATH="/c/msys64/ucrt64/bin:$PATH"
cd "$1" || exit 1
OUT="$2"
mkdir -p "$OUT/obj"
COMMON="-std=c++20 -O3 -DNDEBUG -g -march=native -ffp-contract=off -Wall -Wextra -Wpedantic -Iinclude"

extra() {
  case "$1" in
    src/distance/l2_scalar.cpp|src/distance/l2_unrolled.cpp|src/distance/l2_u8.cpp) echo "-fno-tree-vectorize" ;;
    src/distance/l2_avx2.cpp) echo "-mavx2 -mfma" ;;
    src/distance/l2_omp.cpp) echo "-fopenmp-simd" ;;
    src/omp/*|src/main.cpp|tests/test_omp.cpp) echo "-fopenmp" ;;
    *) echo "" ;;
  esac
}

LIB=()
FILES=(src/common/*.cpp src/distance/*.cpp src/seq/*.cpp src/omp/*.cpp src/main.cpp tests/test_seq.cpp tests/test_omp.cpp)
rm -f "$OUT"/obj/*.fail
for f in "${FILES[@]}"; do
  [ -e "$f" ] || continue
  o="$OUT/obj/$(echo "${f%.cpp}" | tr '/' '_').o"
  ( g++ $COMMON $(extra "$f") -c "$f" -o "$o" 2> "$o.log" || echo "$f" > "$o.fail" ) &
  case "$f" in src/main.cpp|tests/*) ;; *) LIB+=("$o") ;; esac
done
wait

fail=0
for x in "$OUT"/obj/*.fail; do
  [ -e "$x" ] || continue
  echo "BUILD: greska u $(cat "$x")"; cat "${x%.fail}.log"; rm -f "$x"; fail=1
done
[ $fail = 0 ] || exit 1
for l in "$OUT"/obj/*.log; do grep -H "warning" "$l"; done

link() { g++ -static -fopenmp -g "$@" || { echo "BUILD: linkovanje NIJE USPJELO ($*)"; exit 1; }; }
link "$OUT/obj/src_main.o" "${LIB[@]}" -o "$OUT/prs_ann.exe"
link "$OUT/obj/tests_test_seq.o" "${LIB[@]}" -o "$OUT/ann_tests.exe"
link "$OUT/obj/tests_test_omp.o" "${LIB[@]}" -o "$OUT/ann_omp_tests.exe"
echo "BUILD: OK"
