#!/usr/bin/env bash
# Stage the user units only; the cutover coordinator owns activation.
set -euo pipefail
umask 077

fail() { printf '%s\n' "$*" >&2; exit 1; }

[[ $# == 1 && $1 == --stage ]] || fail 'Usage: deploy/install-user-availability.sh --stage'
repo="$HOME/KiCraft"
[[ $(pwd -P) == "$repo" && $(realpath -e -- "${BASH_SOURCE[0]}") == "$repo/deploy/install-user-availability.sh" ]] \
    || fail "Run the installer from the serving checkout at $repo"
[[ $(loginctl show-user "$(id -u)" --property=Linger --value) == yes ]] \
    || fail 'User lingering must be enabled before staging KiCraft services'

config_home="${XDG_CONFIG_HOME:-$HOME/.config}"
[[ $config_home == /* ]] || fail 'XDG_CONFIG_HOME must be an absolute path'
unit_dir="$config_home/systemd/user"
units=(kicraft-web.service kicraft-build-worker.service kicraft-watchdog.service kicraft-watchdog.timer)

# Check the full set before adding anything; never adopt a symlink or overwrite
# a user's different unit. An exact repeat of a previous stage is safe.
for unit in "${units[@]}"; do
    src="$repo/deploy/user/$unit"
    dest="$unit_dir/$unit"
    [[ -f $src ]] || fail "Missing source unit: $src"
    if [[ -e $dest || -L $dest ]]; then
        [[ ! -L $dest && -f $dest ]] && cmp -s -- "$src" "$dest" \
            || fail "Refusing to replace existing unit: $dest"
    fi
done

mkdir -p -- "$repo/logs" "$unit_dir"
tmp=
trap '[[ -z $tmp ]] || rm -f -- "$tmp"' EXIT
for unit in "${units[@]}"; do
    dest="$unit_dir/$unit"
    if [[ -e $dest || -L $dest ]]; then
        [[ ! -L $dest && -f $dest ]] && cmp -s -- "$repo/deploy/user/$unit" "$dest" \
            || fail "Refusing to replace existing unit: $dest"
        continue
    fi
    tmp=$(mktemp -- "$unit_dir/.kicraft-stage.XXXXXXXX")
    install -m 0644 -- "$repo/deploy/user/$unit" "$tmp"
    ln -T -- "$tmp" "$dest"  # publish atomically, without replacing a concurrent copy
    rm -- "$tmp"
    tmp=
done
printf 'Staged KiCraft user units in %s (not activated)\n' "$unit_dir"
