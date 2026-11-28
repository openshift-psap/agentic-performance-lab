set -eu
tmp=/tmp/aharush-openssh-client
mkdir -p "$tmp/lists/partial" "$tmp/cache/archives/partial" "$tmp/pkg" "$tmp/root"
timeout 120s apt-get -o Dir::State::lists="$tmp/lists" -o Dir::Cache="$tmp/cache" -o APT::Get::List-Cleanup=0 update
(cd "$tmp/pkg" && timeout 60s apt-get -o Dir::State::lists="$tmp/lists" -o Dir::Cache="$tmp/cache" download 'openssh-client=1:9.2p1-2+deb12u10')
pkg=$(find "$tmp/pkg" -maxdepth 1 -type f -name 'openssh-client_*.deb' -print -quit)
test -n "$pkg"
printf '%s  %s\n' '42c250b8b9110382488c53c066a960bc564ddac2cb9e449f47b6cdbb5fc1cb60' "$pkg" | sha256sum -c -
dpkg-deb -x "$pkg" "$tmp/root"
cp "$tmp/root/usr/bin/ssh" /opt/openshell/bin/ssh
chmod 755 /opt/openshell/bin/ssh
/opt/openshell/bin/ssh -V
