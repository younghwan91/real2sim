#!/usr/bin/env bash
# library.sh VERSION COMMIT ARCHIVE: builds the engine library with our two laws and lays it over the one of the wheel. Runs once,
# while the image of image.py is made, in the folder with the patches and the programs that check them.
set -euo pipefail
version=$1 commit=$2 archive=$3 ours=$PWD
source=/tmp/superdex objects=/tmp/build library=libmochi_physics.so
mochi=$source/superdex_physics/libraries/mochi
compiler="git clang-19 libstdc++-13-dev patch binutils"

# Packages from the archive as it was on that day
export DEBIAN_FRONTEND=noninteractive
apt-get update -q > /dev/null
apt-get install -qy --no-install-recommends ca-certificates > /dev/null
apt-get update -q --snapshot "$archive" > /dev/null
apt-get install -qy --no-install-recommends --snapshot "$archive" $compiler > /dev/null
clang-19 --version | head -1
python -m venv /tmp/tools
/tmp/tools/bin/pip install -q --disable-pip-version-check cmake==4.2.1 ninja==1.13.0

# Sources of the release, without its viewers and assets
git clone -q --filter=blob:none --no-checkout --depth 1 --branch "v$version" https://github.com/facebookresearch/project_superdex $source
git -C $source sparse-checkout set --no-cone '/superdex_physics/libraries/*' '!/superdex_physics/libraries/imguios' \
  '!/superdex_physics/libraries/mochi/third_party/filament'
git -C $source checkout -q
test "$(git -C $source rev-parse HEAD)" = "$commit"
cat filling.patch woven.patch | patch -p1 -d $source
for law in filling woven; do
  echo "add_executable(${law}_check $ours/${law}_check.cpp)"
  echo "target_link_libraries(${law}_check PRIVATE mochi_core)"
  echo "mochi_set_compiler_options(${law}_check)"
done > $mochi/cmake/execs.local.cmake

options=(-DCMAKE_BUILD_TYPE=Release -DCMAKE_C_COMPILER=clang-19 -DCMAKE_CXX_COMPILER=clang++-19 '-DCMAKE_BUILD_RPATH=$ORIGIN')
options+=(-DMOCHI_BUILD_SHARED=ON "-DMOCHI_SIMPLE_REFLECTION_SOURCE_DIR=$source/superdex_physics/libraries/simple_reflection")
for part in USE_PYBIND BUILD_DEBUGGER BUILD_RENDERER BUILD_MESH_LIB BUILD_MESH_CLI BUILD_TESTS; do options+=("-DMOCHI_$part=OFF"); done
/tmp/tools/bin/cmake -S $mochi -B $objects -G Ninja -DCMAKE_MAKE_PROGRAM=/tmp/tools/bin/ninja "${options[@]}" > /tmp/configure.log || { tail -30 /tmp/configure.log; exit 1; }
echo "$(nproc) cores, $(date +%T)"
/tmp/tools/bin/ninja -C $objects filling_check woven_check mochi_physics > /tmp/build.log || { grep -A 6 "error:" /tmp/build.log | head -60; exit 1; }
echo "built $(date +%T)"

cp "$(find $objects -type f -name filling_check)" "$(find $objects -type f -name woven_check)" .
place=$(python -c 'import superdex.physics as s, pathlib; print(pathlib.Path(s.__file__).parent)')/_native
cp "$(find $objects -type f -name $library)" "$place/$library"
strip --strip-unneeded "$place/$library"
sha256sum "$place/$library"

apt-get purge -qy $compiler > /dev/null
apt-get autoremove -qy > /dev/null
apt-get clean
rm -rf $source $objects /tmp/tools /tmp/configure.log /tmp/build.log /var/lib/apt/lists/*
python -c 'import superdex.physics'
