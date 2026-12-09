import Foundation
import AppKit
import ApplicationServices
import CoreGraphics

func printJSON(_ obj: Any) {
    if let data = try? JSONSerialization.data(withJSONObject: obj, options: [.sortedKeys]),
       let str = String(data: data, encoding: .utf8) {
        print(str)
    } else {
        print("{\"ok\":false,\"error\":\"Failed to serialize JSON\"}")
    }
}

func failJSON(_ message: String, extra: [String: Any] = [:]) -> Never {
    var obj: [String: Any] = ["ok": false, "error": message]
    for (k, v) in extra {
        obj[k] = v
    }
    printJSON(obj)
    exit(1)
}

func requireAccessibility() {
    if !AXIsProcessTrusted() {
        failJSON(
            "Accessibility permission required. Click 'Grant Access' in MY AI sidebar.",
            extra: ["needs_accessibility": true]
        )
    }
}

func runningRegularApps() -> [NSRunningApplication] {
    return NSWorkspace.shared.runningApplications.filter { $0.activationPolicy == .regular }
}

func cmdStatus() {
    let trusted = AXIsProcessTrusted()
    let front = NSWorkspace.shared.frontmostApplication
    let running = runningRegularApps()
        .compactMap { $0.localizedName }
        .sorted()
    printJSON([
        "ok": true,
        "accessibility_trusted": trusted,
        "frontmost_app": front?.localizedName ?? "",
        "frontmost_bundle_id": front?.bundleIdentifier ?? "",
        "running_apps": running
    ])
}

func cmdRequestAccessibility() {
    let key = kAXTrustedCheckOptionPrompt.takeUnretainedValue() as String
    let options = [key: true] as CFDictionary
    let trusted = AXIsProcessTrustedWithOptions(options)
    printJSON([
        "ok": true,
        "accessibility_trusted": trusted
    ])
}

func openSystemSettingsAnchor(_ anchor: String, pane: String) {
    if let url = URL(string: "x-apple.systempreferences:com.apple.preference.security?\(anchor)") {
        let opened = NSWorkspace.shared.open(url)
        printJSON(["ok": opened, "pane": pane, "anchor": anchor])
    } else {
        failJSON("Invalid System Settings URL")
    }
}

func cmdOpenAccessibilitySettings() {
    openSystemSettingsAnchor("Privacy_Accessibility", pane: "accessibility")
}

func cmdOpenSettings(pane: String) {
    let key = pane.lowercased().trimmingCharacters(in: .whitespacesAndNewlines)
    let anchor: String
    switch key {
    case "accessibility", "ax":
        anchor = "Privacy_Accessibility"
    case "automation", "events", "apple-events":
        anchor = "Privacy_Automation"
    case "full-disk", "fulldisk", "files", "all-files":
        anchor = "Privacy_AllFiles"
    case "screen", "screen-recording", "screenrecording":
        anchor = "Privacy_ScreenCapture"
    default:
        anchor = "Privacy_Accessibility"
    }
    openSystemSettingsAnchor(anchor, pane: key)
}

func installedAppNames(in dir: String) -> [String] {
    guard let items = try? FileManager.default.contentsOfDirectory(atPath: dir) else {
        return []
    }
    return items
        .filter { $0.hasSuffix(".app") }
        .map { String($0.dropLast(4)) }
}

func cmdListApps() {
    let running = runningRegularApps()
        .compactMap { $0.localizedName }
        .sorted()

    var installedSet = Set<String>()
    let searchDirs = [
        "/Applications",
        "/System/Applications",
        "/System/Applications/Utilities",
        (NSHomeDirectory() as NSString).appendingPathComponent("Applications")
    ]
    for d in searchDirs {
        for app in installedAppNames(in: d) {
            installedSet.insert(app)
        }
    }

    printJSON([
        "ok": true,
        "running_apps": running,
        "installed_apps": Array(installedSet).sorted()
    ])
}

func findRunningApp(named target: String) -> NSRunningApplication? {
    let low = target.lowercased()
    let apps = runningRegularApps()
    if let exact = apps.first(where: { ($0.localizedName ?? "").lowercased() == low }) {
        return exact
    }
    if let partial = apps.first(where: { ($0.localizedName ?? "").lowercased().contains(low) }) {
        return partial
    }
    return nil
}

func cmdActivate(appName: String) {
    if let running = findRunningApp(named: appName) {
        let ok = running.activate(options: [.activateAllWindows])
        printJSON([
            "ok": ok,
            "app": running.localizedName ?? appName,
            "launched": false
        ])
        return
    }

    let proc = Process()
    proc.executableURL = URL(fileURLWithPath: "/usr/bin/open")
    proc.arguments = ["-a", appName]
    let errPipe = Pipe()
    proc.standardError = errPipe
    do {
        try proc.run()
        proc.waitUntilExit()
        if proc.terminationStatus == 0 {
            printJSON(["ok": true, "app": appName, "launched": true])
        } else {
            let errData = errPipe.fileHandleForReading.readDataToEndOfFile()
            let errStr = String(data: errData, encoding: .utf8)?.trimmingCharacters(in: .whitespacesAndNewlines) ?? "Failed to open \(appName)"
            failJSON(errStr)
        }
    } catch {
        failJSON("Failed to open \(appName): \(error.localizedDescription)")
    }
}

func axStringAttr(_ el: AXUIElement, _ attr: String) -> String? {
    var val: CFTypeRef?
    guard AXUIElementCopyAttributeValue(el, attr as CFString, &val) == .success,
          let ref = val else { return nil }
    if let s = ref as? String {
        return s
    }
    return nil
}

func axChildren(_ el: AXUIElement) -> [AXUIElement] {
    var val: CFTypeRef?
    guard AXUIElementCopyAttributeValue(el, kAXChildrenAttribute as CFString, &val) == .success,
          let arr = val as? [AXUIElement] else {
        return []
    }
    return arr
}

func axFrame(_ el: AXUIElement) -> [String: Double]? {
    var posRef: CFTypeRef?
    var sizeRef: CFTypeRef?
    guard AXUIElementCopyAttributeValue(el, kAXPositionAttribute as CFString, &posRef) == .success,
          AXUIElementCopyAttributeValue(el, kAXSizeAttribute as CFString, &sizeRef) == .success,
          let pRef = posRef,
          let sRef = sizeRef else {
        return nil
    }
    var pt = CGPoint.zero
    var sz = CGSize.zero
    let posVal = pRef as! AXValue
    let sizeVal = sRef as! AXValue
    if AXValueGetValue(posVal, .cgPoint, &pt) && AXValueGetValue(sizeVal, .cgSize, &sz) {
        return [
            "x": Double(round(pt.x)),
            "y": Double(round(pt.y)),
            "w": Double(round(sz.width)),
            "h": Double(round(sz.height))
        ]
    }
    return nil
}

func cmdUITree(appName: String?) {
    requireAccessibility()

    let targetApp: NSRunningApplication?
    if let name = appName, !name.isEmpty {
        targetApp = findRunningApp(named: name)
    } else {
        targetApp = NSWorkspace.shared.frontmostApplication
    }
    guard let app = targetApp else {
        failJSON("Target application not found or not running.")
    }

    let appEl = AXUIElementCreateApplication(app.processIdentifier)
    var collected: [[String: Any]] = []
    let maxElements = 120
    let maxDepth = 4

    func walk(_ el: AXUIElement, depth: Int) {
        if collected.count >= maxElements || depth > maxDepth {
            return
        }
        let role = axStringAttr(el, kAXRoleAttribute as String) ?? ""
        let title = axStringAttr(el, kAXTitleAttribute as String) ?? axStringAttr(el, kAXDescriptionAttribute as String) ?? ""
        var value = axStringAttr(el, kAXValueAttribute as String) ?? ""
        if value.count > 80 {
            value = String(value.prefix(80)) + "..."
        }
        if !role.isEmpty && (depth <= 1 || !title.isEmpty || !value.isEmpty || role == "AXButton" || role == "AXTextField" || role == "AXTextArea" || role == "AXMenuItem") {
            var item: [String: Any] = ["role": role, "depth": depth]
            if !title.isEmpty { item["title"] = title }
            if !value.isEmpty { item["value"] = value }
            if let fr = axFrame(el) { item["frame"] = fr }
            collected.append(item)
        }
        for child in axChildren(el) {
            if collected.count >= maxElements { break }
            walk(child, depth: depth + 1)
        }
    }

    walk(appEl, depth: 0)
    printJSON([
        "ok": true,
        "app": app.localizedName ?? "",
        "pid": Int(app.processIdentifier),
        "elements": collected
    ])
}

func cmdClick(x: Double, y: Double, kind: String) {
    requireAccessibility()
    let pt = CGPoint(x: x, y: y)
    let move = CGEvent(mouseEventSource: nil, mouseType: .mouseMoved, mouseCursorPosition: pt, mouseButton: .left)
    move?.post(tap: .cghidEventTap)
    usleep(12000)

    if kind == "right" {
        let down = CGEvent(mouseEventSource: nil, mouseType: .rightMouseDown, mouseCursorPosition: pt, mouseButton: .right)
        let up = CGEvent(mouseEventSource: nil, mouseType: .rightMouseUp, mouseCursorPosition: pt, mouseButton: .right)
        down?.post(tap: .cghidEventTap)
        usleep(12000)
        up?.post(tap: .cghidEventTap)
    } else if kind == "double" {
        for clickState in [1, 2] {
            let down = CGEvent(mouseEventSource: nil, mouseType: .leftMouseDown, mouseCursorPosition: pt, mouseButton: .left)
            let up = CGEvent(mouseEventSource: nil, mouseType: .leftMouseUp, mouseCursorPosition: pt, mouseButton: .left)
            down?.setIntegerValueField(.mouseEventClickState, value: Int64(clickState))
            up?.setIntegerValueField(.mouseEventClickState, value: Int64(clickState))
            down?.post(tap: .cghidEventTap)
            usleep(10000)
            up?.post(tap: .cghidEventTap)
            usleep(12000)
        }
    } else {
        let down = CGEvent(mouseEventSource: nil, mouseType: .leftMouseDown, mouseCursorPosition: pt, mouseButton: .left)
        let up = CGEvent(mouseEventSource: nil, mouseType: .leftMouseUp, mouseCursorPosition: pt, mouseButton: .left)
        down?.post(tap: .cghidEventTap)
        usleep(12000)
        up?.post(tap: .cghidEventTap)
    }

    printJSON(["ok": true, "x": x, "y": y, "kind": kind])
}

func postKey(keyCode: CGKeyCode, flags: CGEventFlags = []) {
    let down = CGEvent(keyboardEventSource: nil, virtualKey: keyCode, keyDown: true)
    let up = CGEvent(keyboardEventSource: nil, virtualKey: keyCode, keyDown: false)
    down?.flags = flags
    up?.flags = flags
    down?.post(tap: .cghidEventTap)
    usleep(8000)
    up?.post(tap: .cghidEventTap)
}

func cmdType(text: String) {
    requireAccessibility()
    for ch in text {
        if ch == "\n" {
            postKey(keyCode: 36)
        } else if ch == "\t" {
            postKey(keyCode: 48)
        } else {
            var utf16 = Array(String(ch).utf16)
            let down = CGEvent(keyboardEventSource: nil, virtualKey: 0, keyDown: true)
            let up = CGEvent(keyboardEventSource: nil, virtualKey: 0, keyDown: false)
            down?.keyboardSetUnicodeString(stringLength: utf16.count, unicodeString: &utf16)
            up?.keyboardSetUnicodeString(stringLength: utf16.count, unicodeString: &utf16)
            down?.post(tap: .cghidEventTap)
            usleep(2500)
            up?.post(tap: .cghidEventTap)
        }
        usleep(2500)
    }
    printJSON(["ok": true, "length": text.count])
}

func keyCodeMap() -> [String: CGKeyCode] {
    return [
        "a": 0, "s": 1, "d": 2, "f": 3, "h": 4, "g": 5, "z": 6, "x": 7, "c": 8, "v": 9,
        "b": 11, "q": 12, "w": 13, "e": 14, "r": 15, "y": 16, "t": 17, "1": 18, "2": 19,
        "3": 20, "4": 21, "6": 22, "5": 23, "=": 24, "9": 25, "7": 26, "-": 27, "8": 28,
        "0": 29, "]": 30, "o": 31, "u": 32, "[": 33, "i": 34, "p": 35, "return": 36, "enter": 36,
        "l": 37, "j": 38, "'": 39, "k": 40, ";": 41, "\\": 42, ",": 43, "/": 44, "n": 45, "m": 46,
        ".": 47, "tab": 48, "space": 49, "`": 50, "delete": 51, "backspace": 51, "escape": 53, "esc": 53,
        "f1": 122, "f2": 120, "f3": 99, "f4": 118, "f5": 96, "f6": 97, "f7": 98, "f8": 100,
        "f9": 101, "f10": 109, "f11": 103, "f12": 111,
        "left": 123, "right": 124, "down": 125, "up": 126
    ]
}

func cmdHotkey(combo: String) {
    requireAccessibility()
    let parts = combo.lowercased().split(separator: "+").map { $0.trimmingCharacters(in: .whitespaces) }
    var flags: CGEventFlags = []
    var keyToken: String?

    for p in parts {
        switch p {
        case "cmd", "command", "super": flags.insert(.maskCommand)
        case "shift": flags.insert(.maskShift)
        case "ctrl", "control": flags.insert(.maskControl)
        case "alt", "opt", "option": flags.insert(.maskAlternate)
        default: keyToken = p
        }
    }

    guard let k = keyToken, let code = keyCodeMap()[k] else {
        failJSON("Unknown key in hotkey combo: '\(combo)'")
    }
    postKey(keyCode: code, flags: flags)
    printJSON(["ok": true, "combo": combo])
}

func cmdPressMenu(appName: String, menuTitle: String, itemTitle: String) {
    requireAccessibility()
    guard let app = findRunningApp(named: appName) else {
        failJSON("Application '\(appName)' is not running.")
    }
    let appEl = AXUIElementCreateApplication(app.processIdentifier)
    var menuBarRef: CFTypeRef?
    guard AXUIElementCopyAttributeValue(appEl, kAXMenuBarAttribute as CFString, &menuBarRef) == .success,
          let menuBar = menuBarRef else {
        failJSON("Could not access menu bar of '\(appName)'.")
    }
    let menuBarEl = menuBar as! AXUIElement

    let menus = axChildren(menuBarEl)
    guard let targetMenu = menus.first(where: {
        (axStringAttr($0, kAXTitleAttribute as String) ?? "").lowercased() == menuTitle.lowercased()
    }) else {
        failJSON("Menu '\(menuTitle)' not found in '\(appName)'.")
    }

    func findMenuItem(_ root: AXUIElement) -> AXUIElement? {
        for child in axChildren(root) {
            let title = axStringAttr(child, kAXTitleAttribute as String) ?? ""
            let role = axStringAttr(child, kAXRoleAttribute as String) ?? ""
            if role == "AXMenuItem" && title.lowercased() == itemTitle.lowercased() {
                return child
            }
            if let hit = findMenuItem(child) {
                return hit
            }
        }
        return nil
    }

    guard let itemEl = findMenuItem(targetMenu) else {
        failJSON("Menu item '\(itemTitle)' not found under '\(menuTitle)' in '\(appName)'.")
    }

    let err = AXUIElementPerformAction(itemEl, kAXPressAction as CFString)
    if err == .success {
        printJSON(["ok": true, "app": app.localizedName ?? appName, "menu": menuTitle, "item": itemTitle])
    } else {
        failJSON("Failed to press menu item '\(itemTitle)' (AXError \(err.rawValue))")
    }
}

func cmdScreenshot(outputPath: String) {
    let proc = Process()
    proc.executableURL = URL(fileURLWithPath: "/usr/sbin/screencapture")
    proc.arguments = ["-x", outputPath]
    do {
        try proc.run()
        proc.waitUntilExit()
        if proc.terminationStatus == 0 {
            printJSON(["ok": true, "path": outputPath])
        } else {
            failJSON("screencapture exited with code \(proc.terminationStatus)")
        }
    } catch {
        failJSON("screencapture failed: \(error.localizedDescription)")
    }
}

let args = CommandLine.arguments
if args.count < 2 {
    failJSON("Usage: mac_control <status|request-accessibility|open-accessibility-settings|open-settings|list-apps|activate|ui-tree|click|type|hotkey|press-menu|screenshot> ...")
}

switch args[1] {
case "status":
    cmdStatus()
case "request-accessibility":
    cmdRequestAccessibility()
case "open-accessibility-settings":
    cmdOpenAccessibilitySettings()
case "open-settings":
    let pane = args.count >= 3 ? args[2] : "accessibility"
    cmdOpenSettings(pane: pane)
case "list-apps":
    cmdListApps()
case "activate":
    guard args.count >= 3 else { failJSON("Usage: mac_control activate <app_name>") }
    cmdActivate(appName: args[2])
case "ui-tree":
    let appName = args.count >= 3 ? args[2] : nil
    cmdUITree(appName: appName)
case "click":
    guard args.count >= 4, let x = Double(args[2]), let y = Double(args[3]) else {
        failJSON("Usage: mac_control click <x> <y> [single|double|right]")
    }
    let kind = args.count >= 5 ? args[4] : "single"
    cmdClick(x: x, y: y, kind: kind)
case "type":
    guard args.count >= 3 else { failJSON("Usage: mac_control type <text>") }
    cmdType(text: args[2])
case "hotkey":
    guard args.count >= 3 else { failJSON("Usage: mac_control hotkey <combo>") }
    cmdHotkey(combo: args[2])
case "press-menu":
    guard args.count >= 5 else { failJSON("Usage: mac_control press-menu <app_name> <menu_title> <item_title>") }
    cmdPressMenu(appName: args[2], menuTitle: args[3], itemTitle: args[4])
case "screenshot":
    guard args.count >= 3 else { failJSON("Usage: mac_control screenshot <output_path>") }
    cmdScreenshot(outputPath: args[2])
default:
    failJSON("Unknown command: \(args[1])")
}
