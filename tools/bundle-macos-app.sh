#!/bin/sh
# Assemble target/Micrinf.app (and, with --dmg, target/Micrinf.dmg) from the release binaries.
# No tauri-cli / cargo-bundle needed: a .app is a folder with an Info.plist and the executables.
#
#   tools/bundle-macos-app.sh            # build micrinf-app + micrinf (release), then bundle
#   tools/bundle-macos-app.sh --no-build # bundle the binaries already in target/release
#   tools/bundle-macos-app.sh --dmg      # ... and make a compressed disk image too
#
# The bundle holds Contents/MacOS/micrinf-app (the window) and Contents/MacOS/micrinf (the CLI the app runs as
# `micrinf start` / `micrinf stop`; the server it starts is that same binary). Both are stripped of local symbols
# and signed ad hoc (enough to run on this Mac; distribution needs a Developer ID signature and notarization).
set -eu

cd "$(dirname "$0")/.."
build=1
dmg=0
for a in "$@"; do
  case "$a" in
    --no-build) build=0 ;;
    --dmg) dmg=1 ;;
    -h|--help) sed -n '2,12p' "$0"; exit 0 ;;
    *) echo "unknown option: $a" >&2; exit 2 ;;
  esac
done

target=${CARGO_TARGET_DIR:-target}
rel="$target/release"
if [ "$build" = 1 ]; then
  # no local paths in the shipped binaries: the cargo registry, the toolchain (its standard library sources) and
  # this checkout are remapped in panic locations and debug info
  cargo_home=${CARGO_HOME:-$HOME/.cargo}
  sysroot=$(rustc --print sysroot)
  RUSTFLAGS="${RUSTFLAGS:-} --remap-path-prefix=$cargo_home=/cargo --remap-path-prefix=$sysroot=/rustc --remap-path-prefix=$PWD=." \
    cargo build --release -p micrinf-app -p micrinf
fi
# refuse to bundle binaries that still name this machine's home folder
for b in micrinf-app micrinf; do
  if [ -x "$rel/$b" ] && strings "$rel/$b" | grep -qF "$HOME/"; then
    echo "$rel/$b contains paths under $HOME (built without the remapping? drop --no-build)" >&2
    exit 1
  fi
done
for b in micrinf-app micrinf; do
  [ -x "$rel/$b" ] || { echo "missing $rel/$b (build it, or drop --no-build)" >&2; exit 1; }
done

version=$(sed -n 's/^version = "\(.*\)"/\1/p' Cargo.toml | head -n 1)
app="$target/Micrinf.app"
rm -rf "$app"
mkdir -p "$app/Contents/MacOS" "$app/Contents/Resources"
cp "$rel/micrinf-app" "$rel/micrinf" "$app/Contents/MacOS/"
strip -x "$app/Contents/MacOS/micrinf-app" "$app/Contents/MacOS/micrinf" 2>/dev/null || true
cp LICENSE "$app/Contents/Resources/" 2>/dev/null || true

# the app icon: assets/AppIcon-1024.png (the Micrinf mark on the macOS icon grid) -> AppIcon.icns (sips + iconutil)
icon_src=assets/AppIcon-1024.png
if [ -f "$icon_src" ]; then
  iconset="$target/AppIcon.iconset"
  rm -rf "$iconset"
  mkdir -p "$iconset"
  for s in 16 32 128 256 512; do
    sips -z $s $s "$icon_src" --out "$iconset/icon_${s}x${s}.png" >/dev/null
    sips -z $((s * 2)) $((s * 2)) "$icon_src" --out "$iconset/icon_${s}x${s}@2x.png" >/dev/null
  done
  iconutil -c icns "$iconset" -o "$app/Contents/Resources/AppIcon.icns"
  rm -rf "$iconset"
fi

cat > "$app/Contents/Info.plist" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>CFBundleName</key><string>Micrinf</string>
  <key>CFBundleDisplayName</key><string>Micrinf</string>
  <key>CFBundleIdentifier</key><string>io.github.micrinf.app</string>
  <key>CFBundleExecutable</key><string>micrinf-app</string>
  <key>CFBundleIconFile</key><string>AppIcon</string>
  <key>CFBundlePackageType</key><string>APPL</string>
  <key>CFBundleShortVersionString</key><string>$version</string>
  <key>CFBundleVersion</key><string>$version</string>
  <key>CFBundleInfoDictionaryVersion</key><string>6.0</string>
  <key>CFBundleDevelopmentRegion</key><string>en</string>
  <key>LSApplicationCategoryType</key><string>public.app-category.developer-tools</string>
  <!-- lower than the engine's macOS 26 on purpose: older systems open the app and see the start-up check message -->
  <key>LSMinimumSystemVersion</key><string>13.0</string>
  <key>NSHighResolutionCapable</key><true/>
  <key>NSSupportsAutomaticGraphicsSwitching</key><true/>
  <key>NSHumanReadableCopyright</key><string>Apache License 2.0</string>
</dict>
</plist>
EOF

codesign --force --sign - "$app/Contents/MacOS/micrinf" >/dev/null 2>&1 || true
codesign --force --sign - "$app" >/dev/null 2>&1 || echo "warning: ad-hoc signing failed" >&2
echo "$app  ($(du -sh "$app" | cut -f1))"

if [ "$dmg" = 1 ]; then
  stage="$target/dmg-stage"
  rm -rf "$stage" "$target/Micrinf.dmg"
  mkdir -p "$stage"
  cp -R "$app" "$stage/"
  ln -s /Applications "$stage/Applications"
  hdiutil create -quiet -volname Micrinf -srcfolder "$stage" -ov -format UDZO "$target/Micrinf.dmg"
  rm -rf "$stage"
  echo "$target/Micrinf.dmg  ($(du -sh "$target/Micrinf.dmg" | cut -f1))"
fi
