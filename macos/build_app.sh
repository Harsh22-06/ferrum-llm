#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
APP_DIR="$ROOT_DIR/Ferrum.app"
CONTENTS_DIR="$APP_DIR/Contents"
MACOS_DIR="$CONTENTS_DIR/MacOS"
RESOURCES_DIR="$CONTENTS_DIR/Resources"
MODULE_CACHE="/tmp/swift-cache"

rm -rf "$APP_DIR"
mkdir -p "$MACOS_DIR" "$RESOURCES_DIR" "$MODULE_CACHE"

echo "Building Ferrum.app (SwiftUI native macOS client)..."
swiftc \
  -swift-version 5 \
  -parse-as-library \
  -module-cache-path "$MODULE_CACHE" \
  -O \
  -framework SwiftUI \
  -framework AppKit \
  -framework UniformTypeIdentifiers \
  -framework Vision \
  "$ROOT_DIR"/macos/Sources/*.swift \
  -o "$MACOS_DIR/Ferrum"

ENGINE_BIN="$ROOT_DIR/target/release/ferrum-llm"
if [ -x "$ENGINE_BIN" ]; then
  cp "$ENGINE_BIN" "$RESOURCES_DIR/ferrum-llm"
  chmod +x "$RESOURCES_DIR/ferrum-llm"
  echo "Bundled engine binary: $ENGINE_BIN"
else
  echo "Note: $ENGINE_BIN not found; run 'cargo build --release' so Ferrum.app can launch the engine."
fi

# Generate the golden-yellow periodic-table Fe AppIcon.icns (no atomic/mass numbers).
ICONSET_DIR="/tmp/FerrumIcon.iconset"
rm -rf "$ICONSET_DIR"
mkdir -p "$ICONSET_DIR"
if command -v iconutil >/dev/null 2>&1; then
  cat > /tmp/ferrum_make_icon.swift <<'EOF'
import AppKit
import CoreGraphics
import Foundation

let outDir = "/tmp/FerrumIcon.iconset"
let sizes: [(String, Int)] = [
    ("icon_16x16.png", 16), ("icon_16x16@2x.png", 32),
    ("icon_32x32.png", 32), ("icon_32x32@2x.png", 64),
    ("icon_128x128.png", 128), ("icon_128x128@2x.png", 256),
    ("icon_256x256.png", 256), ("icon_256x256@2x.png", 512),
    ("icon_512x512.png", 512), ("icon_512x512@2x.png", 1024),
]

for (name, px) in sizes {
    let s = CGFloat(px)
    let rep = NSBitmapImageRep(
        bitmapDataPlanes: nil, pixelsWide: px, pixelsHigh: px,
        bitsPerSample: 8, samplesPerPixel: 4, hasAlpha: true, isPlanar: false,
        colorSpaceName: .deviceRGB, bytesPerRow: 0, bitsPerPixel: 0
    )!
    NSGraphicsContext.saveGraphicsState()
    NSGraphicsContext.current = NSGraphicsContext(bitmapImageRep: rep)

    // Standard macOS icon padding (~9% margin) with continuous rounded-square tile.
    let pad = s * 0.09
    let side = s * 0.82
    let rect = NSRect(x: pad, y: pad, width: side, height: side)
    let radius = side * 0.22
    let tile = NSBezierPath(roundedRect: rect, xRadius: radius, yRadius: radius)

    let bgGrad = NSGradient(
        starting: NSColor(red: 0.992, green: 0.878, blue: 0.467, alpha: 1.0), // #FDE077
        ending: NSColor(red: 0.988, green: 0.831, blue: 0.361, alpha: 1.0)    // #FCD45C
    )!
    bgGrad.draw(in: tile, angle: -90)

    // Subtle light sheen along the top edge.
    NSColor(white: 1.0, alpha: 0.28).setStroke()
    tile.lineWidth = max(1.0, side * 0.014)
    tile.stroke()

    let font = NSFont.systemFont(ofSize: side * 0.50, weight: .heavy)
    let attrs: [NSAttributedString.Key: Any] = [
        .font: font,
        .foregroundColor: NSColor(red: 0.059, green: 0.090, blue: 0.165, alpha: 1.0), // #0F172A
        .kern: -side * 0.018,
    ]
    let str = NSAttributedString(string: "Fe", attributes: attrs)
    let ts = str.size()
    let drawX = pad + (side - ts.width) / 2.0
    let drawY = pad + (side - ts.height) / 2.0 + side * 0.01
    str.draw(at: NSPoint(x: drawX, y: drawY))

    NSGraphicsContext.restoreGraphicsState()
    if let png = rep.representation(using: .png, properties: [:]) {
        try? png.write(to: URL(fileURLWithPath: "\(outDir)/\(name)"))
    }
}
EOF
  if swiftc -module-cache-path "$MODULE_CACHE" -O -framework AppKit /tmp/ferrum_make_icon.swift -o /tmp/ferrum_make_icon >/dev/null 2>&1 \
     && /tmp/ferrum_make_icon >/dev/null 2>&1 \
     && iconutil -c icns "$ICONSET_DIR" -o "$RESOURCES_DIR/FerrumIcon.icns" >/dev/null 2>&1; then
    echo "Generated FerrumIcon.icns"
  else
    echo "Note: skipping FerrumIcon.icns generation"
  fi
  rm -rf "$ICONSET_DIR" /tmp/ferrum_make_icon.swift /tmp/ferrum_make_icon
fi

BUILD_NUM="$(date +%s)"
cat > "$CONTENTS_DIR/Info.plist" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>CFBundleName</key>
  <string>Ferrum</string>
  <key>CFBundleDisplayName</key>
  <string>Ferrum</string>
  <key>CFBundleIdentifier</key>
  <string>dev.ferrum.llm</string>
  <key>CFBundleVersion</key>
  <string>${BUILD_NUM}</string>
  <key>CFBundleShortVersionString</key>
  <string>0.3.0</string>
  <key>CFBundleExecutable</key>
  <string>Ferrum</string>
  <key>CFBundlePackageType</key>
  <string>APPL</string>
  <key>CFBundleIconFile</key>
  <string>FerrumIcon</string>
  <key>LSMinimumSystemVersion</key>
  <string>14.0</string>
  <key>NSHighResolutionCapable</key>
  <true/>
  <key>NSAppTransportSecurity</key>
  <dict>
    <key>NSAllowsLocalNetworking</key>
    <true/>
  </dict>
</dict>
</plist>
EOF

if command -v codesign >/dev/null 2>&1; then
  codesign --force --deep --sign - "$APP_DIR" >/dev/null 2>&1 || echo "Note: ad-hoc codesign skipped"
fi

touch "$RESOURCES_DIR/FerrumIcon.icns" "$APP_DIR"
/System/Library/Frameworks/CoreServices.framework/Frameworks/LaunchServices.framework/Support/lsregister -f "$APP_DIR" >/dev/null 2>&1 || true

echo "Done: $APP_DIR"
