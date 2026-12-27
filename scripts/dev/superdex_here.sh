#!/usr/bin/env bash
# superdex_here.sh KEEP COMMAND...: SuperDex with our two laws in a bare Ubuntu, as src/real2sim/engines/superdex/image.py has it in its
# container, and COMMAND in there. Run by .github/workflows/engine.yml inside of the image `BASE` of that file, as root, from the project's
# folder. KEEP holds the library between runs: an empty folder has it built, which takes some minutes.
set -euo pipefail
keep=$1 here=$PWD ours=/opt/real2sim-superdex
shift
say() { python -c "
import re, sys
text = open('src/real2sim/engines/superdex/image.py').read()
names = dict(re.findall(r'^([A-Z0-9]+) = \"([^\"]+)\"', text, re.M))
names |= dict(zip(('VERSION', 'COMMIT'), re.search(r'^VERSION, COMMIT = \"([^\"]+)\", \"([^\"]+)\"', text, re.M).groups()))
names['PACKAGES'] = ' '.join(re.findall(r'\"([^\"]+)\"', re.search(r'^PACKAGES = \((.*)\)', text, re.M)[1])).replace('{VERSION}', names['VERSION'])
print(names[sys.argv[1]])" "$1"; }

# Nothing is installed before the library is built but what the container has then: a newer package could change the file
uv venv -q --seed --managed-python --python 3.12 /opt/python  # a whole one, not that of Ubuntu
export PATH=/opt/python/bin:$PATH
version=$(say VERSION) commit=$(say COMMIT) archive=$(say ARCHIVE) wanted=$(say CODE) packages=$(say PACKAGES)
pip install -q --disable-pip-version-check $packages
native=$(python -c "import superdex.physics as s; print(s.__path__[0])")/_native library=libmochi_physics.so

mkdir -p $ours
cp src/real2sim/engines/superdex/{library.sh,{filling,woven}.{patch,py},{filling,woven}_check.cpp} $ours
if [ -f "$keep/$library" ]; then
  cp "$keep/$library" "$native/$library"
  cp "$keep"/{filling,woven}_check $ours
else
  (cd $ours && bash library.sh "$version" "$commit" "$archive")
  cp "$native/$library" $ours/{filling,woven}_check "$keep"
  cp -r "$native/../../../superdex_physics-$version.dist-info/licenses" "$keep/licences-of-the-wheel" || true
  cp "$here/LICENSE" "$keep/LICENSE-of-the-two-patches"
fi
for law in filling woven; do
  (cd $ours && LD_LIBRARY_PATH=$native python -c "import $law; print(('$law', $law.check(['./${law}_check'])))")
done
found=$(python src/real2sim/engines/superdex/machine_code.py "$native/$library")
if [ "$found" = "$wanted" ]; then echo "its machine code is that of image.py, byte for byte"; else echo "another machine code than that of image.py: $found"; fi

export DEBIAN_FRONTEND=noninteractive
apt-get update -q > /dev/null
apt-get install -qy --no-install-recommends ffmpeg libegl1 libgl1 libgles2 libglib2.0-0t64 > /dev/null
pip install -q --disable-pip-version-check pytest pytest-xdist opencv-python-headless==5.1.0.95
cd "$here"
exec env PYTHONPATH=src PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 "$@"
