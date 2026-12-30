#!/bin/sh
# GitHub's runners ask Azure's mirror of Ubuntu first, and on some days that gives 70 kB/s: the packages alone then take all the time that a job has.
# It has five seconds to show that it is faster than 1 MB/s. If it is not, the archive itself is asked.
. /etc/os-release
curl -sf -o /dev/null --speed-time 5 --speed-limit 1000000 \
    "http://azure.archive.ubuntu.com/ubuntu/dists/$VERSION_CODENAME/universe/binary-amd64/Packages.gz" && exit
echo "Azure's mirror is slow today"
sudo sed -i /azure/d /etc/apt/apt-mirrors.txt
