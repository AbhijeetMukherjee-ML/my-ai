#!/bin/bash
set -euo pipefail

DIR="$(cd "$(dirname "$0")" && pwd)"
APP_NAME="MY AI"
BIN_NAME="MYAI"
BUNDLE_ID="com.local.myai"
FINAL_APP="/Applications/${APP_NAME}.app"

mkdir -p "$DIR/bin"

echo "1) Building mac_control CLI helper..."
swiftc -swift-version 5 -O \
    -framework Foundation -framework AppKit -framework ApplicationServices -framework CoreGraphics \
    "$DIR/native/mac_control.swift" \
    -o "$DIR/bin/mac_control"

if [ -f "$DIR/native/pdf_helper.swift" ]; then
    echo "2) Building pdf_helper CLI helper..."
    swiftc -swift-version 5 -O \
        -framework Foundation -framework PDFKit -framework Quartz \
        "$DIR/native/pdf_helper.swift" \
        -o "$DIR/bin/pdf_helper"
fi

TMP_BUILD="$(mktemp -d /tmp/myai_build_XXXXXX)"
trap 'rm -rf "$TMP_BUILD"' EXIT

TMP_APP="$TMP_BUILD/${APP_NAME}.app"
mkdir -p "$TMP_APP/Contents/MacOS" "$TMP_APP/Contents/Resources"

echo "3) Generating MY AI AppIcon.icns..."
if [ -x "$DIR/.venv/bin/python" ]; then
    "$DIR/.venv/bin/python" "$DIR/native/generate_icon.py" "$TMP_APP/Contents/Resources/AppIcon.icns"
else
    python3 "$DIR/native/generate_icon.py" "$TMP_APP/Contents/Resources/AppIcon.icns"
fi

echo "4) Writing Info.plist..."
cat > "$TMP_APP/Contents/Info.plist" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>CFBundleDevelopmentRegion</key>
    <string>en</string>
    <key>CFBundleDisplayName</key>
    <string>${APP_NAME}</string>
    <key>CFBundleExecutable</key>
    <string>${BIN_NAME}</string>
    <key>CFBundleIconFile</key>
    <string>AppIcon</string>
    <key>CFBundleIdentifier</key>
    <string>${BUNDLE_ID}</string>
    <key>CFBundleInfoDictionaryVersion</key>
    <string>6.0</string>
    <key>CFBundleName</key>
    <string>${APP_NAME}</string>
    <key>CFBundlePackageType</key>
    <string>APPL</string>
    <key>CFBundleShortVersionString</key>
    <string>2.0.0</string>
    <key>CFBundleVersion</key>
    <string>2</string>
    <key>LSMinimumSystemVersion</key>
    <string>14.0</string>
    <key>NSHighResolutionCapable</key>
    <true/>
    <key>NSAppleEventsUsageDescription</key>
    <string>MY AI sends local Apple Events only when you ask it to automate apps like Notes, Finder, Safari, or Blender.</string>
    <key>MYAIWorkspaceDir</key>
    <string>${DIR}</string>
</dict>
</plist>
EOF

echo "5) Compiling ${APP_NAME}.app SwiftUI binary..."
swiftc -parse-as-library -swift-version 5 -O \
    -framework SwiftUI -framework AppKit -framework UniformTypeIdentifiers \
    "$DIR/native/DocAIApp.swift" \
    -o "$TMP_APP/Contents/MacOS/${BIN_NAME}"

echo "6) Signing app bundle cleanly..."
xattr -cr "$TMP_APP"
codesign --force --deep --sign - "$TMP_APP"

echo "7) Installing ${FINAL_APP} (single app copy)..."
rm -rf "$DIR/DocAI.app" "$DIR/MY Ai.app" "$DIR/MY AI.app" "$DIR/MYAI.app" "/Applications/DocAI.app" "/Applications/MY Ai.app" "/Applications/MYAI.app" "$FINAL_APP"
ditto "$TMP_APP" "$FINAL_APP"

echo "8) Installing Blender startup bridge (including Blender 5.3)..."
if [ -x "$DIR/.venv/bin/python" ]; then
    "$DIR/.venv/bin/python" -c "import blender_bridge; print(blender_bridge.install_blender_startup_bridge())"
fi

xattr -dr com.apple.FinderInfo "$FINAL_APP" 2>/dev/null || true
echo "Built: $FINAL_APP"
