import AppKit
import Foundation
import SwiftUI
import UniformTypeIdentifiers

// MARK: - Models

struct DocumentItem: Identifiable, Equatable {
    var id: String { filePath }
    let filePath: String
    let source: String
    let fileType: String
    let chunks: Int
    let totalPagesOrSlides: String
    let exists: Bool

    init?(dict: [String: Any]) {
        guard let fp = dict["file_path"] as? String,
              let src = dict["source"] as? String else { return nil }
        self.filePath = fp
        self.source = src
        self.fileType = (dict["file_type"] as? String) ?? ""
        self.chunks = (dict["chunks"] as? Int) ?? 0
        self.totalPagesOrSlides = "\(dict["total_pages_or_slides"] ?? "N/A")"
        self.exists = (dict["exists"] as? Bool) ?? FileManager.default.fileExists(atPath: fp)
    }
}

struct EditHistoryItem: Identifiable {
    let id: String
    let source: String
    let operation: String
    let summary: String
    let timestamp: String
}

struct CitationItem: Identifiable {
    let id = UUID()
    let source: String
    let location: String
    let snippet: String
    let filePath: String
}

struct TodoItem: Identifiable, Equatable {
    let id: String
    let title: String
    let done: Bool
}

struct TimerItem: Identifiable, Equatable {
    let id: String
    let label: String
    let fireAtStr: String
}

struct TrainedSkillItem: Identifiable, Equatable {
    let id: String
    let triggerPhrase: String
    let category: String
    let source: String
    let description: String
}

func formatBuildDuration(_ seconds: Double) -> String {
    let total = max(0, Int(seconds.rounded()))
    let hrs = total / 3600
    let mins = (total % 3600) / 60
    let secs = total % 60
    if hrs > 0 {
        return String(format: "%dh %02dm %02ds", hrs, mins, secs)
    }
    if mins > 0 {
        return String(format: "%dm %02ds", mins, secs)
    }
    return String(format: "%.1fs", seconds)
}

struct ChatMessage: Identifiable {
    let id = UUID()
    let role: String // "user" or "assistant"
    var text: String
    var kind: String = "chat"
    var elapsedSec: Double? = nil
    var citations: [CitationItem] = []
    var diffPreview: String = ""
    var codePreview: String = ""
    var scriptPath: String = ""
    var previewImagePath: String = ""
    var contactSheetPath: String = ""
    var blendPath: String = ""
    var projectDir: String = ""
    var qualityScore: Double? = nil
    var iterationsCompleted: Int? = nil
    var livePhase: String = ""
    var liveIteration: Int = 0
    var liveMaxIterations: Int = 0
    var liveElapsedSec: Double = 0
    var liveBudgetSec: Double = 0
    var liveBestScore: Double? = nil
    var summary: String = ""
    var filePath: String = ""
    var editId: String = ""
    var objects: [String] = []
    var thinkingSteps: [String] = []
    var executedSteps: [[String: Any]] = []
    var savedAsSkill: Bool = false
    var pendingActions: [[String: Any]] = []
    var pendingSteps: [[String: Any]] = []
    var pendingExplanation: String = ""
    var pendingToolCategory: String = "computer"
    var needsAccessibility: Bool = false
    var isDestructive: Bool = false
    var warningText: String = ""
}

enum EffortLevel: String, CaseIterable, Identifiable {
    case fast = "fast"
    case thorough = "thorough"
    case deep = "deep"
    case master = "master"

    var id: String { rawValue }

    var label: String {
        switch self {
        case .fast: return "Fast"
        case .thorough: return "Thorough"
        case .deep: return "Deep"
        case .master: return "Master (2h)"
        }
    }
}

enum AssistantMode: String, CaseIterable, Identifiable {
    case auto = "auto"
    case computer = "computer"
    case blender = "blender"
    case chat = "chat"
    case edit = "edit"

    var id: String { rawValue }

    var label: String {
        switch self {
        case .auto: return "Auto"
        case .computer: return "Mac"
        case .blender: return "Blender"
        case .chat: return "Doc Q&A"
        case .edit: return "Office / Edit"
        }
    }

    var icon: String {
        switch self {
        case .auto: return "sparkles"
        case .computer: return "macwindow"
        case .blender: return "cube.transparent"
        case .chat: return "doc.text.magnifyingglass"
        case .edit: return "doc.badge.gearshape"
        }
    }
}

// MARK: - Brand Palette

private extension Color {
    static let obsidianBg = Color(red: 0.043, green: 0.059, blue: 0.098)
    static let sidebarBg = Color(red: 0.055, green: 0.075, blue: 0.125)
    static let glassCard = Color.white.opacity(0.05)
    static let electricCyan = Color(red: 0.098, green: 0.827, blue: 0.933)
}

// MARK: - Backend Client (All Observable UI State Here — Zero @State/@StateObject Macros)

final class BackendClient: ObservableObject {
    static let shared = BackendClient()

    @Published var isConnected: Bool = false
    @Published var isBusy: Bool = false
    @Published var statusText: String = "Starting offline AI engine..."
    @Published var ollamaRunning: Bool = false
    @Published var models: [String] = ["myai:latest", "phi3:latest"]
    @Published var selectedModel: String = "myai:latest"
    @Published var lastLatencySec: Double? = nil

    @Published var blenderInstalled: Bool = false
    @Published var blenderConnected: Bool = false
    @Published var blenderBridgeInstalled: Bool = false
    @Published var blenderVersion: String = ""
    @Published var blenderSceneCount: Int = 0

    @Published var accessibilityTrusted: Bool = false
    @Published var frontmostApp: String = ""

    @Published var trainedCount: Int = 0
    @Published var trainedSkills: [TrainedSkillItem] = []
    @Published var memoryCount: Int = 0
    @Published var todos: [TodoItem] = []
    @Published var timers: [TimerItem] = []
    @Published var speakReplies: Bool = false
    @Published var showTeachSheet: Bool = false
    @Published var teachTrigger: String = ""
    @Published var teachInstruction: String = ""

    // 10h Offline Continuous Training state
    @Published var trainingRunning: Bool = false
    @Published var trainingElapsedSec: Double = 0
    @Published var trainingTargetHours: Double = 10.0
    @Published var trainingAccuracyPct: Double = 0.0
    @Published var trainingAvgLatencySec: Double = 0.0
    @Published var trainingTasksEvaluated: Int = 0
    @Published var trainingLastTask: String = ""

    @Published var documents: [DocumentItem] = []
    @Published var activeFilePath: String? = nil
    @Published var history: [EditHistoryItem] = []

    @Published var messages: [ChatMessage] = []
    @Published var draftInput: String = ""
    @Published var mode: AssistantMode = .blender
    @Published var effort: EffortLevel = .master
    @Published var autoApply: Bool = true
    @Published var expandedTraceIds: Set<UUID> = []
    @Published var contactSheetIds: Set<UUID> = []
    @Published var showPreviewPane: Bool = false
    @Published var previewTitle: String = "Workspace Inspector"
    @Published var previewText: String = "Select a file or run an action to inspect details here."
    @Published var previewImagePath: String = ""
    @Published var lastErrorBanner: String? = nil

    // Cloud Vision / Local AI Engine Config
    @Published var showEngineSettingsSheet: Bool = false
    @Published var llmConfiguredProvider: String = "auto"
    @Published var llmActiveProvider: String = "ollama"
    @Published var llmBuilderModel: String = ""
    @Published var llmVisionModel: String = ""
    @Published var llmVisionAvailable: Bool = false
    @Published var hasGeminiKey: Bool = false
    @Published var hasAnthropicKey: Bool = false
    @Published var hasOpenAIKey: Bool = false
    @Published var geminiKeyHint: String = ""
    @Published var anthropicKeyHint: String = ""
    @Published var openaiKeyHint: String = ""
    @Published var blenderBudgetMinutes: Int = 120
    @Published var draftProvider: String = "auto"
    @Published var draftBuilderModel: String = ""
    @Published var draftVisionModel: String = ""
    @Published var draftGeminiKey: String = ""
    @Published var draftAnthropicKey: String = ""
    @Published var draftOpenAIKey: String = ""
    @Published var draftBudgetMinutes: Int = 120
    @Published var llmTestMessage: String = ""

    private var process: Process?
    private var stdinPipe: Pipe?
    private var stdoutPipe: Pipe?
    private var readBuffer = Data()
    private var requestCounter: Int = 0
    private var activeAssistantMsgID: UUID? = nil
    private var trainingPollTimer: Timer? = nil

    let workspaceDir: String

    private init() {
        let bundleURL = Bundle.main.bundleURL
        let parentDir = bundleURL.deletingLastPathComponent().path
        let candidateBridge = (parentDir as NSString).appendingPathComponent("backend_bridge.py")
        if FileManager.default.fileExists(atPath: candidateBridge) {
            self.workspaceDir = parentDir
        } else if let infoDir = Bundle.main.object(forInfoDictionaryKey: "MYAIWorkspaceDir") as? String,
                  !infoDir.isEmpty,
                  FileManager.default.fileExists(atPath: (infoDir as NSString).appendingPathComponent("backend_bridge.py")) {
            self.workspaceDir = infoDir
        } else {
            self.workspaceDir = FileManager.default.homeDirectoryForCurrentUser.appendingPathComponent("Desktop/Ai").path
        }
    }

    func start() {
        guard process == nil else { return }
        let pythonPath = (workspaceDir as NSString).appendingPathComponent(".venv/bin/python")
        let bridgePath = (workspaceDir as NSString).appendingPathComponent("backend_bridge.py")

        guard FileManager.default.fileExists(atPath: bridgePath) else {
            DispatchQueue.main.async {
                self.statusText = "Missing backend_bridge.py in \(self.workspaceDir)"
            }
            return
        }

        let proc = Process()
        proc.currentDirectoryURL = URL(fileURLWithPath: workspaceDir)
        proc.executableURL = URL(fileURLWithPath: FileManager.default.fileExists(atPath: pythonPath) ? pythonPath : "/usr/bin/python3")
        proc.arguments = ["-u", bridgePath]

        let inPipe = Pipe()
        let outPipe = Pipe()
        proc.standardInput = inPipe
        proc.standardOutput = outPipe
        proc.standardError = FileHandle.nullDevice

        outPipe.fileHandleForReading.readabilityHandler = { [weak self] handle in
            let chunk = handle.availableData
            guard let self = self else { return }
            if chunk.isEmpty {
                DispatchQueue.main.async {
                    self.isConnected = false
                    self.isBusy = false
                    self.statusText = "Offline backend stopped."
                }
                return
            }
            self.consumeStdoutData(chunk)
        }

        do {
            try proc.run()
            self.process = proc
            self.stdinPipe = inPipe
            self.stdoutPipe = outPipe
            self.isConnected = true
            self.sendCommand("init")
        } catch {
            DispatchQueue.main.async {
                self.statusText = "Failed to start local engine: \(error.localizedDescription)"
            }
        }
    }

    func stop() {
        trainingPollTimer?.invalidate()
        trainingPollTimer = nil
        stdoutPipe?.fileHandleForReading.readabilityHandler = nil
        process?.terminate()
        process = nil
        stdinPipe = nil
        stdoutPipe = nil
    }

    private func consumeStdoutData(_ chunk: Data) {
        readBuffer.append(chunk)
        while let newlineRange = readBuffer.firstRange(of: Data([0x0A])) {
            let lineData = readBuffer.subdata(in: 0..<newlineRange.lowerBound)
            readBuffer.removeSubrange(0...newlineRange.lowerBound)
            guard !lineData.isEmpty,
                  let obj = try? JSONSerialization.jsonObject(with: lineData) as? [String: Any] else {
                continue
            }
            DispatchQueue.main.async {
                self.handleEvent(obj)
            }
        }
    }

    private func sendCommand(_ cmd: String, payload: [String: Any] = [:]) {
        guard let inPipe = stdinPipe else { return }
        requestCounter += 1
        var body = payload
        body["id"] = "req_\(requestCounter)"
        body["cmd"] = cmd
        guard let data = try? JSONSerialization.data(withJSONObject: body),
              var line = String(data: data, encoding: .utf8) else { return }
        line.append("\n")
        if let bytes = line.data(using: .utf8) {
            try? inPipe.fileHandleForWriting.write(contentsOf: bytes)
        }
    }

    // MARK: - Actions

    func cancelCurrentTask() {
        guard isBusy else { return }
        statusText = "Stopping current process..."
        sendCommand("cancel")
    }

    func clearChat() {
        if isBusy {
            cancelCurrentTask()
        }
        messages.removeAll()
        expandedTraceIds.removeAll()
        activeAssistantMsgID = nil
        lastLatencySec = nil
        lastErrorBanner = nil
        statusText = ollamaRunning ? "MY AI Native • Ready (\(selectedModel))" : "Ready"
    }

    func copyToClipboard(_ text: String) {
        let pb = NSPasteboard.general
        pb.clearContents()
        pb.setString(text, forType: .string)
    }

    func openFile(_ path: String) {
        guard !path.isEmpty else { return }
        NSWorkspace.shared.open(URL(fileURLWithPath: path))
    }

    func revealInFinder(_ path: String) {
        guard !path.isEmpty else { return }
        NSWorkspace.shared.activateFileViewerSelecting([URL(fileURLWithPath: path)])
    }

    func startContinuousTraining(hours: Double = 10.0) {
        sendCommand("start_training", payload: ["hours": hours])
        ensureTrainingPoller()
    }

    func stopContinuousTraining() {
        sendCommand("stop_training")
    }

    private func ensureTrainingPoller() {
        if trainingPollTimer != nil { return }
        trainingPollTimer = Timer.scheduledTimer(withTimeInterval: 5.0, repeats: true) { [weak self] _ in
            guard let self = self else { return }
            if self.trainingRunning {
                self.sendCommand("get_training_status")
            } else {
                self.trainingPollTimer?.invalidate()
                self.trainingPollTimer = nil
            }
        }
    }

    func refreshStatus() {
        sendCommand("get_system_status")
    }

    func launchBlender() {
        isBusy = true
        statusText = "Launching Blender 5.3 with live bridge..."
        sendCommand("launch_blender")
    }

    func installBlenderBridge() {
        sendCommand("install_blender_bridge")
    }

    func requestAccessibility() {
        sendCommand("request_accessibility")
    }

    func openPrivacyPane(_ pane: String) {
        sendCommand("open_privacy_pane", payload: ["pane": pane])
    }

    func addFiles(paths: [String]) {
        guard !paths.isEmpty else { return }
        isBusy = true
        statusText = "Attaching file(s)..."
        sendCommand("add_files", payload: ["paths": paths])
    }

    func pickFilesPanel() {
        let panel = NSOpenPanel()
        panel.canChooseFiles = true
        panel.canChooseDirectories = false
        panel.allowsMultipleSelection = true
        panel.prompt = "Attach"
        panel.message = "Attach files for on-demand Q&A or editing (MY AI never reads them unless you ask)."
        if panel.runModal() == .OK {
            addFiles(paths: panel.urls.map { $0.path })
        }
    }

    func removeFile(_ path: String) {
        sendCommand("remove_file", payload: ["file_path": path])
        if activeFilePath == path {
            activeFilePath = nil
        }
    }

    func clearAllFiles() {
        sendCommand("clear_all")
        activeFilePath = nil
    }

    func selectDocument(_ doc: DocumentItem) {
        activeFilePath = doc.filePath
        previewTitle = doc.source
        showPreviewPane = true
        sendCommand("get_structure", payload: ["file_path": doc.filePath])
    }

    func sendCurrentMessage() {
        let trimmed = draftInput.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty, !isBusy else { return }
        draftInput = ""
        lastErrorBanner = nil

        messages.append(ChatMessage(role: "user", text: trimmed))
        var assistantPlaceholder = ChatMessage(role: "assistant", text: "")
        assistantPlaceholder.kind = "streaming"
        messages.append(assistantPlaceholder)
        activeAssistantMsgID = assistantPlaceholder.id

        isBusy = true
        statusText = "Working offline..."

        let chatHistoryPayload: [[String: String]] = messages
            .dropLast(2)
            .suffix(6)
            .map { ["role": $0.role, "content": $0.text] }

        var payload: [String: Any] = [
            "message": trimmed,
            "mode": mode.rawValue,
            "effort": effort.rawValue,
            "auto_apply": autoApply,
            "model": selectedModel,
            "chat_history": chatHistoryPayload,
        ]
        if effort == .master {
            payload["time_budget_sec"] = blenderBudgetMinutes * 60
        }
        if let active = activeFilePath {
            payload["active_file_path"] = active
        }
        sendCommand("send_message", payload: payload)
    }

    func openLocalPath(_ path: String, reveal: Bool = false) {
        guard !path.isEmpty else { return }
        sendCommand("open_path", payload: ["path": path, "reveal": reveal])
    }

    func openEngineSettings() {
        draftProvider = llmConfiguredProvider
        draftBudgetMinutes = blenderBudgetMinutes
        draftGeminiKey = ""
        draftAnthropicKey = ""
        draftOpenAIKey = ""
        llmTestMessage = ""
        showEngineSettingsSheet = true
        sendCommand("get_llm_config")
    }

    func saveEngineSettings() {
        var cfg: [String: Any] = [
            "provider": draftProvider,
            "builder_model": draftBuilderModel.trimmingCharacters(in: .whitespacesAndNewlines),
            "vision_model": draftVisionModel.trimmingCharacters(in: .whitespacesAndNewlines),
            "blender_budget_minutes": draftBudgetMinutes,
        ]
        let gk = draftGeminiKey.trimmingCharacters(in: .whitespacesAndNewlines)
        let ak = draftAnthropicKey.trimmingCharacters(in: .whitespacesAndNewlines)
        let ok = draftOpenAIKey.trimmingCharacters(in: .whitespacesAndNewlines)
        if !gk.isEmpty { cfg["gemini_api_key"] = gk }
        if !ak.isEmpty { cfg["anthropic_api_key"] = ak }
        if !ok.isEmpty { cfg["openai_api_key"] = ok }
        sendCommand("save_llm_config", payload: ["config": cfg])
        draftGeminiKey = ""
        draftAnthropicKey = ""
        draftOpenAIKey = ""
        llmTestMessage = "Saved configuration."
    }

    func clearProviderKey(_ field: String) {
        sendCommand("save_llm_config", payload: ["config": ["clear_\(field)": true]])
        llmTestMessage = "Cleared key."
    }

    func testEngineConnection() {
        llmTestMessage = "Testing AI connection..."
        sendCommand("test_llm_connection")
    }

    func toggleTraceExpansion(_ id: UUID) {
        if expandedTraceIds.contains(id) {
            expandedTraceIds.remove(id)
        } else {
            expandedTraceIds.insert(id)
        }
    }

    func setContactSheetVisible(_ id: UUID, visible: Bool) {
        if visible {
            contactSheetIds.insert(id)
        } else {
            contactSheetIds.remove(id)
        }
    }

    func teachSkill() {
        let trig = teachTrigger.trimmingCharacters(in: .whitespacesAndNewlines)
        let inst = teachInstruction.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trig.isEmpty else { return }
        isBusy = true
        statusText = "Training MY AI on '\(trig)'..."
        sendCommand("teach_skill", payload: [
            "trigger": trig,
            "instruction": inst.isEmpty ? trig : inst,
            "model": selectedModel,
        ])
        teachTrigger = ""
        teachInstruction = ""
        showTeachSheet = false
    }

    func saveMessageAsSkill(messageId: UUID) {
        guard let idx = messages.firstIndex(where: { $0.id == messageId }),
              idx > 0 else { return }
        let msg = messages[idx]
        guard !msg.executedSteps.isEmpty else { return }
        let userTrigger = messages[0..<idx].last(where: { $0.role == "user" })?.text ?? msg.summary
        guard !userTrigger.isEmpty else { return }
        sendCommand("save_last_as_skill", payload: [
            "trigger": userTrigger,
            "steps": msg.executedSteps,
            "explanation": msg.text,
        ])
        messages[idx].savedAsSkill = true
    }

    func toggleTodo(_ id: String) {
        sendCommand("toggle_todo", payload: ["todo_id": id])
    }

    func cancelTimer(_ id: String) {
        sendCommand("cancel_timer", payload: ["timer_id": id])
    }

    func toggleSpeakReplies() {
        speakReplies.toggle()
        if !speakReplies {
            sendCommand("speak_text", payload: ["text": "", "stop": true])
        }
    }

    func useQuickPrompt(_ prompt: String, suggestedMode: AssistantMode = .auto) {
        mode = suggestedMode
        draftInput = prompt
        sendCurrentMessage()
    }

    func confirmPendingActions(messageId: UUID) {
        guard let idx = messages.firstIndex(where: { $0.id == messageId }) else { return }
        let msg = messages[idx]
        isBusy = true
        if !msg.pendingActions.isEmpty {
            statusText = "Applying document edits..."
            sendCommand("apply_pending_edit", payload: [
                "file_path": msg.filePath,
                "actions": msg.pendingActions,
                "explanation": msg.pendingExplanation,
            ])
        } else if !msg.pendingSteps.isEmpty {
            statusText = "Running action on your Mac..."
            sendCommand("apply_pending_computer", payload: [
                "steps": msg.pendingSteps,
                "explanation": msg.pendingExplanation,
                "tool_category": msg.pendingToolCategory,
            ])
        }
        messages[idx].pendingActions = []
        messages[idx].pendingSteps = []
    }

    func undoEdit(editId: String, filePath: String) {
        isBusy = true
        statusText = "Restoring backup..."
        sendCommand("undo_edit", payload: ["edit_id": editId, "file_path": filePath])
    }

    // MARK: - Event Handling

    private func updateSystemFields(_ evt: [String: Any]) {
        if let docsArr = evt["documents"] as? [[String: Any]] {
            self.documents = docsArr.compactMap { DocumentItem(dict: $0) }
        }
        if let histArr = evt["history"] as? [[String: Any]] {
            self.history = histArr.compactMap { h in
                guard let id = h["edit_id"] as? String else { return nil }
                return EditHistoryItem(
                    id: id,
                    source: (h["source"] as? String) ?? "",
                    operation: (h["operation"] as? String) ?? "",
                    summary: (h["summary"] as? String) ?? "",
                    timestamp: (h["timestamp"] as? String) ?? ""
                )
            }
        }
        if let sys = evt["system_status"] as? [String: Any] {
            if let ax = sys["accessibility_trusted"] as? Bool { self.accessibilityTrusted = ax }
            if let fm = sys["frontmost_app"] as? String { self.frontmostApp = fm }
            if let bi = sys["blender_installed"] as? Bool { self.blenderInstalled = bi }
            if let bc = sys["blender_connected"] as? Bool { self.blenderConnected = bc }
        }
        if let bl = evt["blender"] as? [String: Any] {
            if let inst = bl["installed"] as? Bool { self.blenderInstalled = inst }
            if let conn = bl["connected"] as? Bool { self.blenderConnected = conn }
            if let bri = bl["bridge_installed"] as? Bool { self.blenderBridgeInstalled = bri }
            if let ver = bl["blender_version"] as? String { self.blenderVersion = ver }
            if let scene = bl["scene"] as? [[String: Any]] { self.blenderSceneCount = scene.count }
        }
        if let ollama = evt["ollama"] as? [String: Any] {
            self.ollamaRunning = (ollama["running"] as? Bool) ?? false
            if let m = ollama["models"] as? [String], !m.isEmpty {
                self.models = m
                if !m.contains(self.selectedModel) {
                    self.selectedModel = m.first ?? "myai:latest"
                }
            }
        } else if let runningTop = evt["ollama_running"] as? Bool {
            self.ollamaRunning = runningTop
            if let m = evt["models"] as? [String], !m.isEmpty {
                self.models = m
                if !m.contains(self.selectedModel) {
                    self.selectedModel = m.first ?? "myai:latest"
                }
            }
        }
        if let tr = evt["training"] as? [String: Any] {
            let runNow = (tr["running"] as? Bool) ?? false
            self.trainingRunning = runNow
            if let el = tr["elapsed_seconds"] as? Double { self.trainingElapsedSec = el }
            if let th = tr["target_hours"] as? Double { self.trainingTargetHours = th }
            if let acc = tr["rolling_accuracy_pct"] as? Double { self.trainingAccuracyPct = acc }
            if let lat = tr["avg_latency_sec"] as? Double { self.trainingAvgLatencySec = lat }
            if let evCnt = tr["tasks_evaluated"] as? Int { self.trainingTasksEvaluated = evCnt }
            if let lt = tr["last_task"] as? String { self.trainingLastTask = lt }
            if runNow {
                self.ensureTrainingPoller()
            }
        }
        if let evd = evt["everyday"] as? [String: Any] {
            if let cnt = evd["trained_count"] as? Int { self.trainedCount = cnt }
            if let mems = evd["memories"] as? [[String: Any]] { self.memoryCount = mems.count }
            if let skArr = evd["trained_skills"] as? [[String: Any]] {
                self.trainedSkills = skArr.compactMap { s in
                    guard let id = s["id"] as? String, let trig = s["trigger_phrase"] as? String else { return nil }
                    return TrainedSkillItem(
                        id: id,
                        triggerPhrase: trig,
                        category: (s["category"] as? String) ?? "",
                        source: (s["source"] as? String) ?? "",
                        description: (s["description"] as? String) ?? ""
                    )
                }
            }
            if let tdArr = evd["todos"] as? [[String: Any]] {
                self.todos = tdArr.compactMap { t in
                    guard let id = t["id"] as? String, let title = t["title"] as? String else { return nil }
                    return TodoItem(id: id, title: title, done: (t["done"] as? Bool) ?? false)
                }
            }
            if let tmArr = evd["timers"] as? [[String: Any]] {
                self.timers = tmArr.compactMap { tm in
                    guard let id = tm["id"] as? String, let lbl = tm["label"] as? String else { return nil }
                    return TimerItem(id: id, label: lbl, fireAtStr: (tm["fire_at_str"] as? String) ?? "")
                }
            }
        }
        if let lc = evt["llm_config"] as? [String: Any] {
            if let cp = lc["configured_provider"] as? String { self.llmConfiguredProvider = cp }
            if let ap = lc["active_provider"] as? String { self.llmActiveProvider = ap }
            if let bm = lc["builder_model"] as? String { self.llmBuilderModel = bm }
            if let vm = lc["vision_model"] as? String { self.llmVisionModel = vm }
            if let va = lc["vision_available"] as? Bool { self.llmVisionAvailable = va }
            if let cb = lc["custom_builder_model"] as? String, self.draftBuilderModel.isEmpty { self.draftBuilderModel = cb }
            if let cv = lc["custom_vision_model"] as? String, self.draftVisionModel.isEmpty { self.draftVisionModel = cv }
            if let hg = lc["has_gemini_key"] as? Bool { self.hasGeminiKey = hg }
            if let ha = lc["has_anthropic_key"] as? Bool { self.hasAnthropicKey = ha }
            if let ho = lc["has_openai_key"] as? Bool { self.hasOpenAIKey = ho }
            if let gh = lc["gemini_key_hint"] as? String { self.geminiKeyHint = gh }
            if let ah = lc["anthropic_key_hint"] as? String { self.anthropicKeyHint = ah }
            if let oh = lc["openai_key_hint"] as? String { self.openaiKeyHint = oh }
            if let bmMin = lc["blender_budget_minutes"] as? Int { self.blenderBudgetMinutes = bmMin }
        }
    }

    private func handleEvent(_ evt: [String: Any]) {
        updateSystemFields(evt)

        let eventType = (evt["event"] as? String) ?? (evt["type"] as? String) ?? ""

        if eventType == "training_updated" || eventType == "llm_config_updated" {
            return
        }

        if eventType == "llm_test_result" {
            if let tr = evt["test_result"] as? [String: Any] {
                if (tr["ok"] as? Bool) == true {
                    let prov = (tr["provider"] as? String) ?? ""
                    let bm = (tr["builder_model"] as? String) ?? ""
                    let vm = (tr["vision_model"] as? String) ?? ""
                    let modeStr = vm.isEmpty ? "Mode: Direct Blender 3D" : "Vision: \(vm)"
                    self.llmTestMessage = "Connected to \(prov) • Builder: \(bm) • \(modeStr)"
                } else {
                    self.llmTestMessage = "Failed: \((tr["error"] as? String) ?? "Unknown error")"
                }
            }
            return
        }

        if eventType == "blender_progress" {
            if let activeId = activeAssistantMsgID,
               let idx = messages.firstIndex(where: { $0.id == activeId }) {
                messages[idx].livePhase = (evt["phase"] as? String) ?? ""
                messages[idx].liveIteration = (evt["iteration"] as? Int) ?? 0
                messages[idx].liveMaxIterations = (evt["max_iterations"] as? Int) ?? 0
                messages[idx].liveElapsedSec = (evt["elapsed_sec"] as? Double) ?? 0
                messages[idx].liveBudgetSec = (evt["budget_sec"] as? Double) ?? 0
                messages[idx].liveBestScore = evt["best_score"] as? Double
                if let imgP = evt["preview_image"] as? String, !imgP.isEmpty {
                    messages[idx].previewImagePath = imgP
                    self.previewImagePath = imgP
                    self.previewTitle = "Live Blender 4-Angle Render"
                }
                if let sum = evt["summary"] as? String, !sum.isEmpty {
                    self.statusText = sum
                }
            }
            return
        }

        if eventType == "ready" || eventType == "everyday_updated" {
            self.isBusy = false
            self.statusText = self.ollamaRunning ? "MY AI Native • Ready (\(self.selectedModel))" : "Start MY AI Native runtime to chat"
            return
        }

        if eventType == "system_status" || eventType == "blender_status" {
            self.isBusy = false
            return
        }

        if eventType == "status" {
            if let msg = evt["message"] as? String {
                self.statusText = msg
                if let activeId = activeAssistantMsgID,
                   let idx = messages.firstIndex(where: { $0.id == activeId }) {
                    if messages[idx].thinkingSteps.last != msg {
                        messages[idx].thinkingSteps.append(msg)
                    }
                }
            }
            return
        }

        if eventType == "token" {
            if let tok = evt["text"] as? String,
               let activeId = activeAssistantMsgID,
               let idx = messages.firstIndex(where: { $0.id == activeId }) {
                messages[idx].text.append(tok)
            }
            return
        }

        if eventType == "documents_updated" {
            self.isBusy = false
            if let first = documents.first, activeFilePath == nil {
                activeFilePath = first.filePath
            }
            self.statusText = "Files updated"
            return
        }

        if eventType == "structure" {
            self.isBusy = false
            if let s = evt["structure"] as? [String: Any] {
                if let formatted = s["summary_text"] as? String {
                    self.previewText = formatted
                } else if let data = try? JSONSerialization.data(withJSONObject: s, options: [.prettyPrinted]),
                          let raw = String(data: data, encoding: .utf8) {
                    self.previewText = raw
                }
                self.showPreviewPane = true
            }
            return
        }

        if eventType == "done" {
            self.isBusy = false

            if let elapsed = evt["elapsed_sec"] as? Double {
                self.lastLatencySec = elapsed
            }

            // Non-chat done responses (e.g., launch_blender, open_privacy_pane)
            if evt["kind"] == nil {
                if let bl = evt["blender"] as? [String: Any], (bl["connected"] as? Bool) == true {
                    self.statusText = "Blender \(self.blenderVersion.isEmpty ? "5.3" : self.blenderVersion) Connected"
                } else if let err = evt["error"] as? String, !err.isEmpty {
                    self.lastErrorBanner = err
                    self.statusText = err
                } else {
                    self.statusText = "Ready"
                }
                return
            }

            let kind = (evt["kind"] as? String) ?? "chat"
            let targetIndex: Int? = {
                if let aid = activeAssistantMsgID,
                   let i = messages.firstIndex(where: { $0.id == aid }) {
                    return i
                }
                return nil
            }()
            activeAssistantMsgID = nil

            var msg = targetIndex != nil ? messages[targetIndex!] : ChatMessage(role: "assistant", text: "")
            msg.kind = kind
            msg.elapsedSec = evt["elapsed_sec"] as? Double
            if let steps = evt["thinking_steps"] as? [String], !steps.isEmpty {
                msg.thinkingSteps = steps
            }

            if kind == "cancelled" {
                let stopNote = (evt["message"] as? String) ?? "Stopped by user."
                if msg.text.isEmpty {
                    msg.text = stopNote
                } else if !msg.text.hasSuffix(stopNote) {
                    msg.text += "\n\n[\(stopNote)]"
                }
                self.statusText = "Stopped"
            } else if kind == "error" {
                let errText = (evt["error"] as? String) ?? "Unknown offline error"
                msg.text = msg.text.isEmpty ? errText : "\(msg.text)\n\nError: \(errText)"
                msg.codePreview = (evt["code_preview"] as? String) ?? ""
                msg.needsAccessibility = (evt["needs_accessibility"] as? Bool) ?? false
                self.statusText = "Error"
            } else if kind == "chat" {
                if let ans = evt["answer"] as? String, !ans.isEmpty {
                    msg.text = ans
                }
                if let cits = evt["citations"] as? [[String: Any]] {
                    msg.citations = cits.map {
                        CitationItem(
                            source: ($0["source"] as? String) ?? "",
                            location: ($0["location"] as? String) ?? "",
                            snippet: ($0["snippet"] as? String) ?? "",
                            filePath: ($0["file_path"] as? String) ?? ""
                        )
                    }
                }
                self.statusText = "Ready"
            } else if kind == "blender_done" {
                let expl = (evt["explanation"] as? String) ?? "Built 3D scene in Blender."
                let sum = (evt["summary"] as? String) ?? ""
                msg.summary = sum
                msg.text = sum.isEmpty ? expl : "\(expl)\n\n\(sum)"
                msg.codePreview = (evt["code_preview"] as? String) ?? ""
                msg.scriptPath = (evt["script_path"] as? String) ?? ""
                msg.previewImagePath = (evt["preview_image"] as? String) ?? ""
                msg.contactSheetPath = (evt["contact_sheet_path"] as? String) ?? ""
                msg.blendPath = (evt["blend_path"] as? String) ?? ""
                msg.projectDir = (evt["project_dir"] as? String) ?? ""
                msg.qualityScore = evt["quality_score"] as? Double
                msg.iterationsCompleted = evt["iterations_completed"] as? Int
                if let objDicts = evt["objects"] as? [[String: Any]] {
                    msg.objects = objDicts.compactMap { $0["name"] as? String }
                } else if let objNames = evt["objects"] as? [String] {
                    msg.objects = objNames
                }
                if !msg.previewImagePath.isEmpty {
                    self.previewImagePath = msg.previewImagePath
                }
                if !msg.codePreview.isEmpty {
                    self.previewTitle = "Blender 3D Script"
                    self.previewText = msg.codePreview
                }
                self.statusText = "Blender Updated"
            } else if kind == "computer_done" {
                let expl = (evt["explanation"] as? String) ?? "Action completed."
                let out = (evt["output"] as? String) ?? ""
                let sum = (evt["summary"] as? String) ?? ""
                msg.summary = sum
                msg.text = out.isEmpty ? (sum.isEmpty ? expl : "\(expl)\n\n\(sum)") : "\(expl)\n\n\(out)"
                msg.codePreview = (evt["code_preview"] as? String) ?? ""
                msg.executedSteps = (evt["executed_steps"] as? [[String: Any]]) ?? []
                if !msg.codePreview.isEmpty {
                    self.previewTitle = "Local Action Script"
                    self.previewText = msg.codePreview
                }
                self.statusText = "Done"
            } else if kind == "computer_pending" {
                let expl = (evt["explanation"] as? String) ?? "Confirm local Mac action"
                msg.text = expl
                msg.pendingExplanation = expl
                msg.codePreview = (evt["code_preview"] as? String) ?? ""
                msg.pendingSteps = (evt["steps"] as? [[String: Any]]) ?? []
                msg.pendingToolCategory = (evt["tool_category"] as? String) ?? "computer"
                msg.isDestructive = (evt["is_destructive"] as? Bool) ?? false
                msg.warningText = (evt["warning"] as? String) ?? ""
                self.statusText = "Awaiting confirmation"
            } else if kind == "edit_applied" || kind == "undo_applied" {
                let sum = (evt["summary"] as? String) ?? (evt["explanation"] as? String) ?? "Updated file."
                let expl = (evt["explanation"] as? String) ?? ""
                msg.text = expl.isEmpty || expl == sum ? sum : "\(expl)\n\n\(sum)"
                msg.filePath = (evt["file_path"] as? String) ?? ""
                msg.editId = (evt["edit_id"] as? String) ?? ""
                msg.diffPreview = (evt["diff_preview"] as? String) ?? ""
                if !msg.diffPreview.isEmpty {
                    self.previewTitle = (evt["source"] as? String) ?? "Document Diff"
                    self.previewText = msg.diffPreview
                }
                self.statusText = kind == "undo_applied" ? "Restored" : "Saved"
            } else if kind == "edit_pending" {
                let expl = (evt["explanation"] as? String) ?? "Confirm document edit"
                msg.text = expl
                msg.pendingExplanation = expl
                msg.filePath = (evt["file_path"] as? String) ?? ""
                msg.pendingActions = (evt["actions"] as? [[String: Any]]) ?? []
                self.statusText = "Awaiting confirmation"
            }

            if let idx = targetIndex {
                messages[idx] = msg
            } else {
                messages.append(msg)
            }
            if self.speakReplies && (kind == "chat" || kind == "computer_done" || kind == "blender_done") && !msg.text.isEmpty {
                sendCommand("speak_text", payload: ["text": msg.text])
            }
        }
    }
}

// MARK: - Root Views

@main
struct MyAIApp: App {
    @ObservedObject var client = BackendClient.shared

    var body: some Scene {
        WindowGroup("MY AI") {
            ContentView(client: client)
                .frame(minWidth: 1020, minHeight: 680)
                .onAppear {
                    client.start()
                }
        }
        .windowStyle(.titleBar)
    }
}

struct ContentView: View {
    @ObservedObject var client: BackendClient

    var body: some View {
        NavigationSplitView {
            SidebarView(client: client)
                .navigationSplitViewColumnWidth(min: 265, ideal: 292, max: 350)
        } detail: {
            HSplitView {
                MainChatPane(client: client)
                    .frame(minWidth: 540, maxWidth: .infinity, maxHeight: .infinity)

                if client.showPreviewPane {
                    InspectorPane(client: client)
                        .frame(minWidth: 290, idealWidth: 340, maxWidth: 460, maxHeight: .infinity)
                }
            }
        }
        .preferredColorScheme(.dark)
        .sheet(isPresented: $client.showTeachSheet) {
            TeachSkillSheet(client: client)
        }
        .sheet(isPresented: $client.showEngineSettingsSheet) {
            BlenderEngineSettingsSheet(client: client)
        }
    }
}

// MARK: - Sidebar

struct SidebarView: View {
    @ObservedObject var client: BackendClient

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 16) {
                // Brand Header
                HStack(spacing: 11) {
                    ZStack {
                        RoundedRectangle(cornerRadius: 11, style: .continuous)
                            .fill(
                                LinearGradient(
                                    colors: [Color.electricCyan.opacity(0.28), Color.blue.opacity(0.16)],
                                    startPoint: .topLeading,
                                    endPoint: .bottomTrailing
                                )
                            )
                        RoundedRectangle(cornerRadius: 11, style: .continuous)
                            .stroke(Color.electricCyan.opacity(0.45), lineWidth: 1)
                        Image(systemName: "brain.head.profile")
                            .font(.system(size: 19, weight: .semibold))
                            .foregroundStyle(Color.electricCyan)
                    }
                    .frame(width: 38, height: 38)

                    VStack(alignment: .leading, spacing: 2) {
                        Text("MY AI")
                            .font(.headline.weight(.bold))
                            .foregroundStyle(.white)
                        Text("100% Offline • On-Device")
                            .font(.caption2)
                            .foregroundStyle(.secondary)
                    }
                    Spacer()
                }
                .padding(.top, 6)

                // SECTION 1: 10-HOUR OFFLINE SELF-TRAINING & ACCURACY
                VStack(alignment: .leading, spacing: 8) {
                    HStack {
                        Text("10H SELF-TRAINING")
                            .font(.caption2.weight(.bold))
                            .foregroundStyle(.secondary)
                        Spacer()
                        Button {
                            client.showTeachSheet = true
                        } label: {
                            Label("Teach", systemImage: "plus.circle.fill")
                                .font(.caption2.weight(.semibold))
                        }
                        .buttonStyle(.borderedProminent)
                        .tint(.cyan)
                        .controlSize(.mini)
                    }

                    VStack(alignment: .leading, spacing: 8) {
                        HStack(spacing: 10) {
                            VStack(alignment: .leading, spacing: 2) {
                                Text("ACCURACY")
                                    .font(.system(size: 9, weight: .semibold))
                                    .foregroundStyle(.secondary)
                                Text(client.trainingAccuracyPct > 0 ? String(format: "%.1f%%", client.trainingAccuracyPct) : "Ready")
                                    .font(.subheadline.weight(.bold))
                                    .foregroundStyle(client.trainingAccuracyPct >= 95.0 ? .green : Color.electricCyan)
                            }
                            Spacer()
                            VStack(alignment: .leading, spacing: 2) {
                                Text("AVG SPEED")
                                    .font(.system(size: 9, weight: .semibold))
                                    .foregroundStyle(.secondary)
                                Text(client.trainingAvgLatencySec > 0 ? String(format: "%.2fs", client.trainingAvgLatencySec) : "<10s")
                                    .font(.subheadline.weight(.bold))
                                    .foregroundStyle(client.trainingAvgLatencySec < 10.0 ? .green : .orange)
                            }
                            Spacer()
                            VStack(alignment: .trailing, spacing: 2) {
                                Text("SKILLS")
                                    .font(.system(size: 9, weight: .semibold))
                                    .foregroundStyle(.secondary)
                                Text("\(client.trainedCount)")
                                    .font(.subheadline.weight(.bold))
                                    .foregroundStyle(.primary)
                            }
                        }

                        if client.trainingRunning {
                            let targetSec = max(1.0, client.trainingTargetHours * 3600.0)
                            let pct = min(1.0, client.trainingElapsedSec / targetSec)
                            ProgressView(value: pct)
                                .tint(Color.electricCyan)
                            Text("Running • \(Int(client.trainingElapsedSec / 60))m elapsed • \(client.trainingTasksEvaluated) tasks")
                                .font(.caption2)
                                .foregroundStyle(Color.electricCyan)
                        } else if !client.trainingLastTask.isEmpty {
                            Text(client.trainingLastTask)
                                .font(.caption2)
                                .foregroundStyle(.secondary)
                                .lineLimit(2)
                        }

                        Button {
                            if client.trainingRunning {
                                client.stopContinuousTraining()
                            } else {
                                client.startContinuousTraining(hours: 10.0)
                            }
                        } label: {
                            Label(
                                client.trainingRunning ? "Stop Training" : "Start 10h Training",
                                systemImage: client.trainingRunning ? "stop.fill" : "bolt.fill"
                            )
                            .font(.caption.weight(.semibold))
                            .frame(maxWidth: .infinity)
                        }
                        .buttonStyle(.borderedProminent)
                        .tint(client.trainingRunning ? .red : .cyan)
                        .controlSize(.small)
                    }
                    .padding(10)
                    .background(Color.glassCard)
                    .overlay(
                        RoundedRectangle(cornerRadius: 10, style: .continuous)
                            .stroke(client.trainingRunning ? Color.electricCyan.opacity(0.45) : Color.white.opacity(0.08), lineWidth: 1)
                    )
                    .clipShape(RoundedRectangle(cornerRadius: 10, style: .continuous))
                }

                // SECTION 2: BLENDER 5.3 & MAC CONTROL
                VStack(alignment: .leading, spacing: 8) {
                    Text("BLENDER & MAC ACCESS")
                        .font(.caption2.weight(.bold))
                        .foregroundStyle(.secondary)

                    VStack(alignment: .leading, spacing: 8) {
                        HStack {
                            Circle()
                                .fill(client.blenderConnected ? Color.green : (client.blenderInstalled ? Color.electricCyan : Color.orange))
                                .frame(width: 8, height: 8)
                            Text(
                                client.blenderConnected
                                    ? "Blender \(client.blenderVersion.isEmpty ? "5.3" : client.blenderVersion) • Live"
                                    : (client.blenderInstalled ? "Blender \(client.blenderVersion.isEmpty ? "5.3" : client.blenderVersion) • Ready" : "Blender Not Found")
                            )
                            .font(.caption.weight(.semibold))
                            Spacer()
                        }

                        HStack(spacing: 8) {
                            Button {
                                client.launchBlender()
                            } label: {
                                Label(client.blenderConnected ? "Focus" : "Launch", systemImage: "cube.transparent")
                                    .font(.caption.weight(.medium))
                                    .frame(maxWidth: .infinity)
                            }
                            .buttonStyle(.borderedProminent)
                            .tint(.cyan)
                            .controlSize(.small)
                            .disabled(!client.blenderInstalled || client.isBusy)

                            Menu {
                                Button("Accessibility...") { client.openPrivacyPane("accessibility") }
                                Button("Automation (Apple Events)...") { client.openPrivacyPane("automation") }
                                Button("Full Disk Access...") { client.openPrivacyPane("full-disk") }
                                Button("Screen Recording...") { client.openPrivacyPane("screen-recording") }
                            } label: {
                                Label("Permissions", systemImage: "lock.shield")
                                    .font(.caption.weight(.medium))
                            }
                            .menuStyle(.borderedButton)
                            .controlSize(.small)
                        }
                    }
                    .padding(10)
                    .background(Color.glassCard)
                    .overlay(
                        RoundedRectangle(cornerRadius: 10, style: .continuous)
                            .stroke(Color.white.opacity(0.08), lineWidth: 1)
                    )
                    .clipShape(RoundedRectangle(cornerRadius: 10, style: .continuous))
                }

                // SECTION 3: AI ENGINE, CLOUD VISION & BUDGET
                VStack(alignment: .leading, spacing: 8) {
                    HStack {
                        Text("AI ENGINE & VISION")
                            .font(.caption2.weight(.bold))
                            .foregroundStyle(.secondary)
                        Spacer()
                        Button {
                            client.refreshStatus()
                        } label: {
                            Image(systemName: "arrow.clockwise")
                                .font(.caption2)
                        }
                        .buttonStyle(.plain)
                    }

                    VStack(alignment: .leading, spacing: 7) {
                        HStack {
                            Circle()
                                .fill((client.llmActiveProvider != "ollama" && client.llmActiveProvider != "myai_native") || client.ollamaRunning ? Color.green : Color.red)
                                .frame(width: 7, height: 7)
                            Text(client.llmActiveProvider == "myai_native"
                                 ? "Active: MY AI NATIVE"
                                 : "Active: \(client.llmActiveProvider.uppercased())")
                                .font(.caption.weight(.semibold))
                            Spacer()
                            Text("\(client.blenderBudgetMinutes)m cap")
                                .font(.caption2.monospacedDigit())
                                .foregroundStyle(.secondary)
                        }

                        HStack(spacing: 6) {
                            Circle()
                                .fill(client.llmVisionAvailable ? Color.green : Color.electricCyan)
                                .frame(width: 6, height: 6)
                            Text(client.llmVisionAvailable
                                 ? "Vision Critic: \(client.llmVisionModel)"
                                 : (client.llmActiveProvider == "myai_native"
                                    ? "Direct Blender 3D (Native MLX)"
                                    : (client.llmActiveProvider == "ollama"
                                       ? "Direct Blender 3D (Local)"
                                       : "Direct Blender 3D (Audit)")))
                                .font(.caption2)
                                .foregroundStyle(client.llmVisionAvailable ? Color.green : Color.electricCyan)
                                .lineLimit(1)
                        }

                        Picker("Local Model", selection: $client.selectedModel) {
                            ForEach(client.models, id: \.self) { m in
                                Text(m).tag(m)
                            }
                        }
                        .labelsHidden()
                        .pickerStyle(.menu)
                        .controlSize(.small)

                        Button {
                            client.openEngineSettings()
                        } label: {
                            Label("Configure API / 2h Budget", systemImage: "slider.horizontal.3")
                                .font(.caption.weight(.medium))
                                .frame(maxWidth: .infinity)
                        }
                        .buttonStyle(.bordered)
                        .tint(.cyan)
                        .controlSize(.small)
                    }
                    .padding(10)
                    .background(Color.glassCard)
                    .overlay(
                        RoundedRectangle(cornerRadius: 10, style: .continuous)
                            .stroke(Color.white.opacity(0.08), lineWidth: 1)
                    )
                    .clipShape(RoundedRectangle(cornerRadius: 10, style: .continuous))
                }

                // SECTION 4: TIMERS & TO-DOS
                if !client.timers.isEmpty || !client.todos.filter({ !$0.done }).isEmpty || client.memoryCount > 0 {
                    VStack(alignment: .leading, spacing: 8) {
                        Text("EVERYDAY ASSISTANT")
                            .font(.caption2.weight(.bold))
                            .foregroundStyle(.secondary)

                        VStack(alignment: .leading, spacing: 6) {
                            HStack {
                                Text("\(client.memoryCount) saved memories")
                                    .font(.caption2)
                                    .foregroundStyle(.secondary)
                                Spacer()
                            }

                            ForEach(client.timers.prefix(3)) { tmr in
                                HStack(spacing: 6) {
                                    Image(systemName: "timer")
                                        .font(.caption2)
                                        .foregroundStyle(Color.electricCyan)
                                    Text("\(tmr.label) (\(tmr.fireAtStr))")
                                        .font(.caption2)
                                        .lineLimit(1)
                                    Spacer()
                                    Button {
                                        client.cancelTimer(tmr.id)
                                    } label: {
                                        Image(systemName: "xmark.circle.fill")
                                            .font(.caption2)
                                            .foregroundStyle(.secondary)
                                    }
                                    .buttonStyle(.plain)
                                }
                            }

                            ForEach(client.todos.filter { !$0.done }.prefix(4)) { td in
                                Button {
                                    client.toggleTodo(td.id)
                                } label: {
                                    HStack(spacing: 6) {
                                        Image(systemName: td.done ? "checkmark.circle.fill" : "circle")
                                            .font(.caption2)
                                            .foregroundStyle(td.done ? .green : .secondary)
                                        Text(td.title)
                                            .font(.caption2)
                                            .lineLimit(1)
                                            .foregroundStyle(.primary)
                                        Spacer()
                                    }
                                }
                                .buttonStyle(.plain)
                            }
                        }
                        .padding(10)
                        .background(Color.glassCard)
                        .overlay(
                            RoundedRectangle(cornerRadius: 10, style: .continuous)
                                .stroke(Color.white.opacity(0.08), lineWidth: 1)
                        )
                        .clipShape(RoundedRectangle(cornerRadius: 10, style: .continuous))
                    }
                }

                // SECTION 5: ON-DEMAND FILES
                VStack(alignment: .leading, spacing: 8) {
                    HStack {
                        Text("ON-DEMAND FILES")
                            .font(.caption2.weight(.bold))
                            .foregroundStyle(.secondary)
                        Spacer()
                        Button {
                            client.pickFilesPanel()
                        } label: {
                            Image(systemName: "plus")
                        }
                        .buttonStyle(.plain)
                        .help("Attach file for on-demand reading or editing")

                        if !client.documents.isEmpty {
                            Button("Clear") {
                                client.clearAllFiles()
                            }
                            .buttonStyle(.plain)
                            .font(.caption2)
                            .foregroundStyle(.secondary)
                        }
                    }

                    if client.documents.isEmpty {
                        Text("On-demand only — name any file on your Mac, or attach PPTX/DOCX/PDF here.")
                            .font(.caption2)
                            .foregroundStyle(.secondary)
                            .padding(10)
                            .frame(maxWidth: .infinity, alignment: .leading)
                            .background(Color.glassCard)
                            .clipShape(RoundedRectangle(cornerRadius: 8, style: .continuous))
                    } else {
                        VStack(spacing: 6) {
                            ForEach(client.documents) { doc in
                                HStack(spacing: 8) {
                                    Image(systemName: "doc.text")
                                        .foregroundStyle(client.activeFilePath == doc.filePath ? Color.electricCyan : .secondary)
                                    VStack(alignment: .leading, spacing: 1) {
                                        Text(doc.source)
                                            .font(.caption.weight(.medium))
                                            .lineLimit(1)
                                        Text(doc.fileType.uppercased())
                                            .font(.caption2)
                                            .foregroundStyle(.secondary)
                                    }
                                    Spacer()
                                    Button {
                                        client.removeFile(doc.filePath)
                                    } label: {
                                        Image(systemName: "xmark.circle.fill")
                                            .foregroundStyle(.secondary)
                                    }
                                    .buttonStyle(.plain)
                                }
                                .padding(8)
                                .background(client.activeFilePath == doc.filePath ? Color.electricCyan.opacity(0.14) : Color.white.opacity(0.04))
                                .clipShape(RoundedRectangle(cornerRadius: 8, style: .continuous))
                                .onTapGesture {
                                    client.selectDocument(doc)
                                }
                            }
                        }
                    }
                }
            }
            .padding(14)
        }
        .background(Color.sidebarBg)
    }
}

// MARK: - Main Chat Pane

struct MainChatPane: View {
    @ObservedObject var client: BackendClient

    var body: some View {
        ZStack {
            Color.obsidianBg.ignoresSafeArea()

            VStack(spacing: 0) {
                // Upgraded Top Glass Header
                HStack(spacing: 10) {
                    Circle()
                        .fill(client.isBusy ? Color.electricCyan : (client.ollamaRunning ? Color.green : Color.orange))
                        .frame(width: 8, height: 8)
                    Text(client.statusText)
                        .font(.caption.weight(.medium))
                        .foregroundStyle(.secondary)
                        .lineLimit(1)

                    if let lat = client.lastLatencySec {
                        Text(formatBuildDuration(lat))
                            .font(.caption2.monospacedDigit().weight(.semibold))
                            .foregroundStyle(lat < 30.0 ? .green : Color.electricCyan)
                            .padding(.horizontal, 7)
                            .padding(.vertical, 2)
                            .background(Color.white.opacity(0.07))
                            .clipShape(Capsule())
                    }

                    Spacer()

                    if client.isBusy {
                        Button {
                            client.cancelCurrentTask()
                        } label: {
                            Label("Stop", systemImage: "stop.fill")
                                .font(.caption.weight(.semibold))
                        }
                        .buttonStyle(.borderedProminent)
                        .tint(.red)
                        .controlSize(.small)
                    }

                    if !client.messages.isEmpty {
                        Button {
                            client.clearChat()
                        } label: {
                            Label("New Chat", systemImage: "square.and.pencil")
                                .font(.caption)
                        }
                        .buttonStyle(.bordered)
                        .controlSize(.small)
                    }

                    Button {
                        client.toggleSpeakReplies()
                    } label: {
                        Label(client.speakReplies ? "Speaking" : "Speak", systemImage: client.speakReplies ? "speaker.wave.2.fill" : "speaker.slash")
                            .font(.caption)
                    }
                    .buttonStyle(.bordered)
                    .tint(client.speakReplies ? .cyan : .secondary)
                    .controlSize(.small)

                    Button {
                        client.showPreviewPane.toggle()
                    } label: {
                        Label("Inspector", systemImage: "sidebar.right")
                            .font(.caption)
                    }
                    .buttonStyle(.bordered)
                    .controlSize(.small)
                }
                .padding(.horizontal, 16)
                .padding(.vertical, 10)
                .background(Color.white.opacity(0.03))

                Divider()

                // Messages or Welcome Empty State
                if client.messages.isEmpty {
                    WelcomeEmptyState(client: client)
                } else {
                    ScrollViewReader { proxy in
                        ScrollView {
                            LazyVStack(alignment: .leading, spacing: 16) {
                                ForEach(client.messages) { msg in
                                    MessageRow(client: client, msg: msg)
                                        .id(msg.id)
                                }
                            }
                            .padding(20)
                        }
                        .onChange(of: client.messages.count) { _, _ in
                            if let lastId = client.messages.last?.id {
                                withAnimation {
                                    proxy.scrollTo(lastId, anchor: .bottom)
                                }
                            }
                        }
                    }
                }

                // Floating Frosted Composer Dock
                VStack(spacing: 10) {
                    HStack(spacing: 6) {
                        ForEach(AssistantMode.allCases) { m in
                            Button {
                                client.mode = m
                            } label: {
                                Label(m.label, systemImage: m.icon)
                                    .font(.caption2.weight(.semibold))
                            }
                            .buttonStyle(.bordered)
                            .tint(client.mode == m ? .cyan : .secondary)
                            .controlSize(.small)
                        }

                        Spacer()

                        Picker("Effort", selection: $client.effort) {
                            ForEach(EffortLevel.allCases) { level in
                                Text(level.label).tag(level)
                            }
                        }
                        .labelsHidden()
                        .pickerStyle(.segmented)
                        .frame(width: 268)
                        .controlSize(.mini)

                        Toggle("Auto", isOn: $client.autoApply)
                            .toggleStyle(.switch)
                            .controlSize(.mini)
                            .font(.caption2)
                            .help("Automatically apply document edits and Mac/Blender actions")
                    }

                    HStack(alignment: .center, spacing: 10) {
                        Button {
                            client.pickFilesPanel()
                        } label: {
                            Image(systemName: "paperclip")
                                .font(.system(size: 14, weight: .medium))
                        }
                        .buttonStyle(.bordered)
                        .controlSize(.large)
                        .help("Attach PPTX, DOCX, PDF, or text file")

                        TextField("Ask MY AI to create PowerPoints/Word docs, control Mac apps, build in Blender 5.3...", text: $client.draftInput)
                            .textFieldStyle(.plain)
                            .padding(.horizontal, 12)
                            .padding(.vertical, 9)
                            .background(Color.white.opacity(0.06))
                            .clipShape(RoundedRectangle(cornerRadius: 10, style: .continuous))
                            .overlay(
                                RoundedRectangle(cornerRadius: 10, style: .continuous)
                                    .stroke(Color.white.opacity(0.12), lineWidth: 1)
                            )
                            .onSubmit {
                                if !client.isBusy {
                                    client.sendCurrentMessage()
                                }
                            }

                        if client.isBusy {
                            Button {
                                client.cancelCurrentTask()
                            } label: {
                                HStack(spacing: 5) {
                                    Image(systemName: "stop.circle.fill")
                                        .font(.system(size: 16, weight: .semibold))
                                    Text("Stop")
                                        .font(.caption.weight(.bold))
                                }
                                .padding(.horizontal, 12)
                                .padding(.vertical, 8)
                                .background(Color.red)
                                .foregroundStyle(.white)
                                .clipShape(Capsule())
                            }
                            .buttonStyle(.plain)
                            .keyboardShortcut(.cancelAction)
                            .help("Immediately stop the current AI process (Esc)")
                        } else {
                            Button {
                                client.sendCurrentMessage()
                            } label: {
                                Image(systemName: "arrow.up.circle.fill")
                                    .font(.system(size: 28))
                                    .foregroundStyle(
                                        client.draftInput.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
                                            ? Color.secondary.opacity(0.5)
                                            : Color.electricCyan
                                    )
                            }
                            .buttonStyle(.plain)
                            .disabled(client.draftInput.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
                        }
                    }
                }
                .padding(14)
                .background(Color.white.opacity(0.04))
                .overlay(
                    RoundedRectangle(cornerRadius: 14, style: .continuous)
                        .stroke(Color.electricCyan.opacity(0.22), lineWidth: 1)
                )
                .clipShape(RoundedRectangle(cornerRadius: 14, style: .continuous))
                .padding(.horizontal, 14)
                .padding(.bottom, 12)
            }
        }
        .onDrop(of: [UTType.fileURL], isTargeted: nil) { providers in
            for provider in providers {
                _ = provider.loadObject(ofClass: URL.self) { url, _ in
                    if let url = url, url.isFileURL {
                        DispatchQueue.main.async {
                            client.addFiles(paths: [url.path])
                        }
                    }
                }
            }
            return true
        }
    }
}

struct WelcomeEmptyState: View {
    @ObservedObject var client: BackendClient

    var body: some View {
        VStack(spacing: 20) {
            Spacer()

            ZStack {
                Circle()
                    .fill(
                        RadialGradient(
                            colors: [Color.electricCyan.opacity(0.28), Color.clear],
                            center: .center,
                            startRadius: 4,
                            endRadius: 56
                        )
                    )
                    .frame(width: 112, height: 112)

                RoundedRectangle(cornerRadius: 22, style: .continuous)
                    .fill(Color.electricCyan.opacity(0.14))
                    .overlay(
                        RoundedRectangle(cornerRadius: 22, style: .continuous)
                            .stroke(Color.electricCyan.opacity(0.45), lineWidth: 1.2)
                    )
                    .frame(width: 74, height: 74)

                Image(systemName: "brain.head.profile")
                    .font(.system(size: 36, weight: .light))
                    .foregroundStyle(Color.electricCyan)
            }

            VStack(spacing: 6) {
                Text("MY AI • Blender Studio")
                    .font(.largeTitle.weight(.bold))
                    .foregroundStyle(.white)
                Text("Up-to-2-hour iterative Blender 5.3 studio builder with multi-angle EEVEE visual critique, PBR shaders, plus macOS & document tools.")
                    .font(.subheadline)
                    .foregroundStyle(.secondary)
                    .multilineTextAlignment(.center)
                    .frame(maxWidth: 540)
            }

            LazyVGrid(columns: [GridItem(.fixed(186)), GridItem(.fixed(186)), GridItem(.fixed(186))], spacing: 12) {
                QuickChip(
                    title: "Classic Football",
                    subtitle: "32-panel leather soccer ball",
                    icon: "soccerball"
                ) {
                    client.useQuickPrompt("Build a photorealistic 32-panel leather football (soccer ball) on a studio cyclorama in Blender", suggestedMode: .blender)
                }

                QuickChip(
                    title: "Realistic Cat",
                    subtitle: "Organic sculpted cat & fur PBR",
                    icon: "cat"
                ) {
                    client.useQuickPrompt("Sculpt a detailed seated cat with expressive ears, whiskers, collar, and fur shader in Blender", suggestedMode: .blender)
                }

                QuickChip(
                    title: "Coffee Mug on Wood",
                    subtitle: "Glazed ceramic & wood grain",
                    icon: "cup.and.saucer"
                ) {
                    client.useQuickPrompt("Build a glossy red ceramic coffee mug with a coaster on a beveled wooden table in Blender", suggestedMode: .blender)
                }

                QuickChip(
                    title: "Cozy Forest Cabin",
                    subtitle: "Timber cabin, chimney & trees",
                    icon: "house"
                ) {
                    client.useQuickPrompt("Build a detailed cozy wooden cabin in a pine clearing with glowing windows and stone chimney in Blender", suggestedMode: .blender)
                }

                QuickChip(
                    title: "Sports Car",
                    subtitle: "Lofted chassis, rims & headlights",
                    icon: "car"
                ) {
                    client.useQuickPrompt("Build a sleek metallic red sports car with glass cabin, alloys, headlights and studio sweep in Blender", suggestedMode: .blender)
                }

                QuickChip(
                    title: "Mac Health Check",
                    subtitle: "macOS, chip, RAM & battery",
                    icon: "macbook"
                ) {
                    client.useQuickPrompt("Check my Mac's macOS version, CPU chip, RAM, battery, and free disk space", suggestedMode: .computer)
                }
            }
            .padding(.top, 6)

            Spacer()
        }
        .padding(24)
        .frame(maxWidth: .infinity, maxHeight: .infinity)
    }
}

struct QuickChip: View {
    let title: String
    let subtitle: String
    let icon: String
    let action: () -> Void

    var body: some View {
        Button(action: action) {
            VStack(alignment: .leading, spacing: 6) {
                Image(systemName: icon)
                    .font(.title3)
                    .foregroundStyle(Color.electricCyan)
                Text(title)
                    .font(.caption.weight(.semibold))
                    .foregroundStyle(.primary)
                Text(subtitle)
                    .font(.caption2)
                    .foregroundStyle(.secondary)
            }
            .padding(12)
            .frame(width: 182, alignment: .leading)
            .background(Color.glassCard)
            .clipShape(RoundedRectangle(cornerRadius: 12, style: .continuous))
            .overlay(
                RoundedRectangle(cornerRadius: 12, style: .continuous)
                    .stroke(Color.electricCyan.opacity(0.18), lineWidth: 1)
            )
        }
        .buttonStyle(.plain)
    }
}

// MARK: - Message Row

struct MessageRow: View {
    @ObservedObject var client: BackendClient
    let msg: ChatMessage

    var isUser: Bool { msg.role == "user" }
    var showContactSheet: Bool { client.contactSheetIds.contains(msg.id) }

    var body: some View {
        HStack(alignment: .top) {
            if isUser { Spacer(minLength: 90) }

            VStack(alignment: isUser ? .trailing : .leading, spacing: 8) {
                if !isUser {
                    HStack(spacing: 6) {
                        Image(systemName: msg.kind == "cancelled" ? "stop.circle.fill" : "cpu")
                            .font(.caption2)
                            .foregroundStyle(msg.kind == "cancelled" ? .orange : Color.electricCyan)
                        Text(msg.kind == "cancelled" ? "MY AI • Stopped" : "MY AI")
                            .font(.caption2.weight(.bold))
                            .foregroundStyle(msg.kind == "cancelled" ? .orange : .secondary)

                        if let el = msg.elapsedSec {
                            Text(formatBuildDuration(el))
                                .font(.caption2.monospacedDigit())
                                .foregroundStyle(el < 30.0 ? .green : Color.electricCyan)
                                .padding(.horizontal, 6)
                                .padding(.vertical, 1)
                                .background(Color.white.opacity(0.06))
                                .clipShape(Capsule())
                        }
                        if let qs = msg.qualityScore {
                            Text(String(format: "%.1f/10", qs))
                                .font(.caption2.monospacedDigit().weight(.bold))
                                .foregroundStyle(qs >= 9.0 ? .green : .orange)
                                .padding(.horizontal, 6)
                                .padding(.vertical, 1)
                                .background(Color.white.opacity(0.08))
                                .clipShape(Capsule())
                        }
                    }
                }

                if !isUser && msg.kind == "streaming" {
                    VStack(alignment: .leading, spacing: 8) {
                        HStack(spacing: 8) {
                            ProgressView()
                                .controlSize(.small)
                            Text(msg.thinkingSteps.last ?? client.statusText)
                                .font(.caption.weight(.medium))
                                .foregroundStyle(Color.electricCyan)
                            Spacer()
                            if msg.liveMaxIterations > 0 {
                                Text("Pass \(msg.liveIteration)/\(msg.liveMaxIterations)")
                                    .font(.caption2.monospacedDigit().weight(.semibold))
                                    .foregroundStyle(.secondary)
                            }
                        }

                        if msg.liveBudgetSec > 0 {
                            let pct = min(1.0, max(0.0, msg.liveElapsedSec / msg.liveBudgetSec))
                            VStack(alignment: .leading, spacing: 4) {
                                ProgressView(value: pct)
                                    .tint(Color.electricCyan)
                                HStack {
                                    Text("Stage: \(msg.livePhase.isEmpty ? "initializing" : msg.livePhase)")
                                    Spacer()
                                    if let bs = msg.liveBestScore {
                                        Text(String(format: "Best: %.2f/10", bs))
                                            .foregroundStyle(bs >= 9.0 ? .green : Color.electricCyan)
                                    }
                                    Text("\(formatBuildDuration(msg.liveElapsedSec)) / \(formatBuildDuration(msg.liveBudgetSec))")
                                }
                                .font(.caption2.monospacedDigit())
                                .foregroundStyle(.secondary)
                            }
                        }

                        if !msg.previewImagePath.isEmpty, let nsImg = NSImage(contentsOfFile: msg.previewImagePath) {
                            Image(nsImage: nsImg)
                                .resizable()
                                .aspectRatio(contentMode: .fit)
                                .frame(maxWidth: 460, maxHeight: 320)
                                .clipShape(RoundedRectangle(cornerRadius: 10, style: .continuous))
                                .overlay(
                                    RoundedRectangle(cornerRadius: 10, style: .continuous)
                                        .stroke(Color.electricCyan.opacity(0.35), lineWidth: 1)
                                )
                        }

                        if msg.thinkingSteps.count > 1 {
                            ForEach(Array(msg.thinkingSteps.dropLast().suffix(4).enumerated()), id: \.offset) { _, step in
                                HStack(spacing: 5) {
                                    Image(systemName: "checkmark.circle.fill")
                                        .font(.caption2)
                                        .foregroundStyle(.green)
                                    Text(step)
                                        .font(.caption2)
                                        .foregroundStyle(.secondary)
                                }
                            }
                        }
                    }
                    .padding(10)
                    .background(Color.electricCyan.opacity(0.09))
                    .clipShape(RoundedRectangle(cornerRadius: 10, style: .continuous))
                }

                if !(msg.text.isEmpty && msg.kind == "streaming") {
                    Text(msg.text.isEmpty ? "..." : msg.text)
                        .font(.body)
                        .textSelection(.enabled)
                        .padding(13)
                        .background(
                            isUser
                                ? Color.electricCyan.opacity(0.20)
                                : (msg.kind == "cancelled" ? Color.orange.opacity(0.10) : Color.white.opacity(0.055))
                        )
                        .overlay(
                            RoundedRectangle(cornerRadius: 13, style: .continuous)
                                .stroke(
                                    isUser
                                        ? Color.electricCyan.opacity(0.32)
                                        : (msg.kind == "cancelled" ? Color.orange.opacity(0.35) : Color.white.opacity(0.09)),
                                    lineWidth: 1
                                )
                        )
                        .clipShape(RoundedRectangle(cornerRadius: 13, style: .continuous))
                }

                if !isUser && msg.kind != "streaming" && !msg.thinkingSteps.isEmpty {
                    let isExpanded = client.expandedTraceIds.contains(msg.id)
                    VStack(alignment: .leading, spacing: 4) {
                        Button {
                            client.toggleTraceExpansion(msg.id)
                        } label: {
                            HStack(spacing: 4) {
                                Image(systemName: isExpanded ? "chevron.down" : "chevron.right")
                                    .font(.caption2)
                                Image(systemName: "checkmark.shield")
                                    .font(.caption2)
                                    .foregroundStyle(Color.electricCyan)
                                Text("Verified in \(msg.thinkingSteps.count) step(s)")
                                    .font(.caption2)
                            }
                            .foregroundStyle(.secondary)
                        }
                        .buttonStyle(.plain)

                        if isExpanded {
                            VStack(alignment: .leading, spacing: 3) {
                                ForEach(Array(msg.thinkingSteps.enumerated()), id: \.offset) { idx, step in
                                    Text("\(idx + 1). \(step)")
                                        .font(.caption2)
                                        .foregroundStyle(.secondary)
                                }
                            }
                            .padding(8)
                            .background(Color.white.opacity(0.04))
                            .clipShape(RoundedRectangle(cornerRadius: 8, style: .continuous))
                        }
                    }
                }

                if !isUser && msg.kind == "blender_done" {
                    let activeImgPath = (showContactSheet && !msg.contactSheetPath.isEmpty) ? msg.contactSheetPath : msg.previewImagePath
                    if !activeImgPath.isEmpty, let nsImg = NSImage(contentsOfFile: activeImgPath) {
                        VStack(alignment: .leading, spacing: 6) {
                            Image(nsImage: nsImg)
                                .resizable()
                                .aspectRatio(contentMode: .fit)
                                .frame(maxWidth: 520, maxHeight: 360)
                                .clipShape(RoundedRectangle(cornerRadius: 12, style: .continuous))
                                .overlay(
                                    RoundedRectangle(cornerRadius: 12, style: .continuous)
                                        .stroke(Color.electricCyan.opacity(0.35), lineWidth: 1)
                                )
                                .onTapGesture {
                                    client.openLocalPath(activeImgPath)
                                }

                            if !msg.contactSheetPath.isEmpty && !msg.previewImagePath.isEmpty {
                                Picker(
                                    "Render View",
                                    selection: Binding(
                                        get: { client.contactSheetIds.contains(msg.id) },
                                        set: { client.setContactSheetVisible(msg.id, visible: $0) }
                                    )
                                ) {
                                    Text("Studio Beauty").tag(false)
                                    Text("4-Angle Sheet").tag(true)
                                }
                                .pickerStyle(.segmented)
                                .frame(width: 230)
                                .controlSize(.mini)
                            }
                        }
                    }
                }

                if !msg.objects.isEmpty {
                    Text("Blender 5.3 objects: \(msg.objects.prefix(12).joined(separator: ", "))\(msg.objects.count > 12 ? " (+\(msg.objects.count - 12) more)" : "")")
                        .font(.caption2)
                        .foregroundStyle(Color.electricCyan)
                }

                if !msg.citations.isEmpty {
                    VStack(alignment: .leading, spacing: 4) {
                        ForEach(msg.citations) { cit in
                            Text("Source: \(cit.source) (\(cit.location))")
                                .font(.caption2)
                                .foregroundStyle(.secondary)
                        }
                    }
                }

                if !msg.pendingActions.isEmpty || !msg.pendingSteps.isEmpty {
                    HStack(spacing: 8) {
                        Button("Run / Apply") {
                            client.confirmPendingActions(messageId: msg.id)
                        }
                        .buttonStyle(.borderedProminent)
                        .tint(msg.isDestructive ? .orange : .cyan)
                        .controlSize(.small)

                        if msg.isDestructive && !msg.warningText.isEmpty {
                            Text(msg.warningText)
                                .font(.caption2)
                                .foregroundStyle(.orange)
                        }
                    }
                }

                if !isUser && msg.kind != "streaming" {
                    HStack(spacing: 8) {
                        if !msg.text.isEmpty {
                            Button {
                                client.copyToClipboard(msg.text)
                            } label: {
                                Label("Copy", systemImage: "doc.on.doc")
                                    .font(.caption2)
                            }
                            .buttonStyle(.bordered)
                            .controlSize(.mini)
                        }

                        if !msg.filePath.isEmpty {
                            Button {
                                client.openFile(msg.filePath)
                            } label: {
                                Label("Open File", systemImage: "arrow.up.forward.app")
                                    .font(.caption2)
                            }
                            .buttonStyle(.borderedProminent)
                            .tint(.cyan)
                            .controlSize(.mini)

                            Button {
                                client.revealInFinder(msg.filePath)
                            } label: {
                                Label("Finder", systemImage: "folder")
                                    .font(.caption2)
                            }
                            .buttonStyle(.bordered)
                            .controlSize(.mini)
                        }

                        if !msg.editId.isEmpty && !msg.filePath.isEmpty {
                            Button("Undo Edit") {
                                client.undoEdit(editId: msg.editId, filePath: msg.filePath)
                            }
                            .buttonStyle(.bordered)
                            .controlSize(.mini)
                        }

                        if msg.kind == "computer_done" && !msg.executedSteps.isEmpty {
                            Button {
                                client.saveMessageAsSkill(messageId: msg.id)
                            } label: {
                                Label(
                                    msg.savedAsSkill ? "Trained" : "Save Skill",
                                    systemImage: msg.savedAsSkill ? "checkmark.circle.fill" : "brain"
                                )
                                .font(.caption2)
                            }
                            .buttonStyle(.bordered)
                            .tint(msg.savedAsSkill ? .green : .cyan)
                            .controlSize(.mini)
                            .disabled(msg.savedAsSkill)
                        }

                        if !msg.blendPath.isEmpty {
                            Button {
                                client.openLocalPath(msg.blendPath)
                            } label: {
                                Label("Open .blend", systemImage: "cube.fill")
                                    .font(.caption2)
                            }
                            .buttonStyle(.borderedProminent)
                            .tint(.cyan)
                            .controlSize(.mini)
                        }

                        if !msg.previewImagePath.isEmpty {
                            Button {
                                client.openLocalPath(msg.previewImagePath)
                            } label: {
                                Label("Open Render", systemImage: "photo")
                                    .font(.caption2)
                            }
                            .buttonStyle(.bordered)
                            .controlSize(.mini)
                        }

                        if !msg.projectDir.isEmpty {
                            Button {
                                client.openLocalPath(msg.projectDir)
                            } label: {
                                Label("Project Folder", systemImage: "folder")
                                    .font(.caption2)
                            }
                            .buttonStyle(.bordered)
                            .controlSize(.mini)
                        }

                        if !msg.codePreview.isEmpty || !msg.diffPreview.isEmpty {
                            Button("Inspect") {
                                client.previewTitle = msg.kind == "blender_done" ? "Blender Script" : "Action / Diff"
                                client.previewText = !msg.diffPreview.isEmpty ? msg.diffPreview : msg.codePreview
                                client.previewImagePath = msg.previewImagePath
                                client.showPreviewPane = true
                            }
                            .buttonStyle(.link)
                            .font(.caption2)
                        }
                    }
                }

                if msg.needsAccessibility {
                    Button("Grant Mac Accessibility") {
                        client.requestAccessibility()
                    }
                    .buttonStyle(.borderedProminent)
                    .tint(.orange)
                    .controlSize(.small)
                }
            }

            if !isUser { Spacer(minLength: 60) }
        }
    }
}

struct TeachSkillSheet: View {
    @ObservedObject var client: BackendClient

    var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            Text("Teach MY AI a New Command")
                .font(.title3.weight(.bold))
            Text("Whenever you say the trigger phrase below, MY AI will remember and execute these exact verified steps on your Mac.")
                .font(.caption)
                .foregroundStyle(.secondary)

            VStack(alignment: .leading, spacing: 6) {
                Text("When I say:")
                    .font(.caption.weight(.semibold))
                TextField("e.g. Prepare my work setup", text: $client.teachTrigger)
                    .textFieldStyle(.roundedBorder)
            }

            VStack(alignment: .leading, spacing: 6) {
                Text("What MY AI should do:")
                    .font(.caption.weight(.semibold))
                TextField("e.g. Open Terminal and Visual Studio Code and mute volume", text: $client.teachInstruction)
                    .textFieldStyle(.roundedBorder)
            }

            HStack {
                Button("Cancel") {
                    client.showTeachSheet = false
                }
                .buttonStyle(.bordered)

                Spacer()

                Button("Train MY AI") {
                    client.teachSkill()
                }
                .buttonStyle(.borderedProminent)
                .tint(.cyan)
                .disabled(client.teachTrigger.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty || client.isBusy)
            }
            .padding(.top, 6)
        }
        .padding(20)
        .frame(width: 440)
    }
}

struct BlenderEngineSettingsSheet: View {
    @ObservedObject var client: BackendClient

    var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            HStack {
                Image(systemName: "cube.transparent.fill")
                    .foregroundStyle(Color.electricCyan)
                Text("Blender Studio Engine & Vision Critic")
                    .font(.title3.weight(.bold))
                Spacer()
            }

            Text("Optional Cloud APIs (Gemini, Claude, OpenAI) unlock multimodal 4-angle visual critique and maximum 3D quality. Leave blank for 100% offline local Ollama.")
                .font(.caption)
                .foregroundStyle(.secondary)

            HStack(spacing: 12) {
                VStack(alignment: .leading, spacing: 4) {
                    Text("Provider")
                        .font(.caption.weight(.semibold))
                    Picker("Provider", selection: $client.draftProvider) {
                        Text("MY AI Native (MLX — On-Device)").tag("myai_native")
                        Text("Auto (Cloud -> Native MLX)").tag("auto")
                        Text("Gemini").tag("gemini")
                        Text("Anthropic Claude").tag("anthropic")
                        Text("OpenAI").tag("openai")
                        Text("Local Ollama Only").tag("ollama")
                    }
                    .labelsHidden()
                }

                VStack(alignment: .leading, spacing: 4) {
                    Text("Master Build Budget")
                        .font(.caption.weight(.semibold))
                    Picker("Budget", selection: $client.draftBudgetMinutes) {
                        Text("15 min").tag(15)
                        Text("30 min").tag(30)
                        Text("1 hour").tag(60)
                        Text("2 hours").tag(120)
                    }
                    .labelsHidden()
                }
            }

            Group {
                VStack(alignment: .leading, spacing: 4) {
                    HStack {
                        Text("Gemini API Key")
                            .font(.caption.weight(.semibold))
                        Spacer()
                        if client.hasGeminiKey {
                            Text("Saved (\(client.geminiKeyHint))")
                                .font(.caption2)
                                .foregroundStyle(.green)
                            Button("Clear") { client.clearProviderKey("gemini_key") }
                                .font(.caption2)
                                .buttonStyle(.link)
                        }
                    }
                    SecureField("Paste Gemini API key (optional)", text: $client.draftGeminiKey)
                        .textFieldStyle(.roundedBorder)
                }

                VStack(alignment: .leading, spacing: 4) {
                    HStack {
                        Text("Anthropic API Key")
                            .font(.caption.weight(.semibold))
                        Spacer()
                        if client.hasAnthropicKey {
                            Text("Saved (\(client.anthropicKeyHint))")
                                .font(.caption2)
                                .foregroundStyle(.green)
                            Button("Clear") { client.clearProviderKey("anthropic_key") }
                                .font(.caption2)
                                .buttonStyle(.link)
                        }
                    }
                    SecureField("Paste Anthropic API key (optional)", text: $client.draftAnthropicKey)
                        .textFieldStyle(.roundedBorder)
                }

                VStack(alignment: .leading, spacing: 4) {
                    HStack {
                        Text("OpenAI API Key")
                            .font(.caption.weight(.semibold))
                        Spacer()
                        if client.hasOpenAIKey {
                            Text("Saved (\(client.openaiKeyHint))")
                                .font(.caption2)
                                .foregroundStyle(.green)
                            Button("Clear") { client.clearProviderKey("openai_key") }
                                .font(.caption2)
                                .buttonStyle(.link)
                        }
                    }
                    SecureField("Paste OpenAI API key (optional)", text: $client.draftOpenAIKey)
                        .textFieldStyle(.roundedBorder)
                }
            }

            HStack(spacing: 12) {
                VStack(alignment: .leading, spacing: 4) {
                    Text("Builder Model Override")
                        .font(.caption2.weight(.semibold))
                    TextField("Default (e.g. gemini-2.5-flash)", text: $client.draftBuilderModel)
                        .textFieldStyle(.roundedBorder)
                }
                VStack(alignment: .leading, spacing: 4) {
                    Text("Vision Critic Override")
                        .font(.caption2.weight(.semibold))
                    TextField("Default (e.g. gemini-2.5-flash)", text: $client.draftVisionModel)
                        .textFieldStyle(.roundedBorder)
                }
            }

            if !client.llmTestMessage.isEmpty {
                Text(client.llmTestMessage)
                    .font(.caption)
                    .foregroundStyle(client.llmTestMessage.hasPrefix("Failed") ? .red : Color.electricCyan)
            }

            HStack {
                Button("Close") {
                    client.showEngineSettingsSheet = false
                }
                .buttonStyle(.bordered)

                Button("Test Connection") {
                    client.saveEngineSettings()
                    client.testEngineConnection()
                }
                .buttonStyle(.bordered)

                Spacer()

                Button("Save") {
                    client.saveEngineSettings()
                    client.showEngineSettingsSheet = false
                }
                .buttonStyle(.borderedProminent)
                .tint(.cyan)
            }
            .padding(.top, 4)
        }
        .padding(20)
        .frame(width: 500)
    }
}

// MARK: - Inspector Pane

struct InspectorPane: View {
    @ObservedObject var client: BackendClient

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            HStack {
                Text(client.previewTitle)
                    .font(.headline)
                    .lineLimit(1)
                Spacer()
                Button {
                    client.showPreviewPane = false
                } label: {
                    Image(systemName: "xmark.circle.fill")
                        .foregroundStyle(.secondary)
                }
                .buttonStyle(.plain)
            }
            .padding(12)
            .background(Color.white.opacity(0.03))

            Divider()

            if !client.previewImagePath.isEmpty, let nsImg = NSImage(contentsOfFile: client.previewImagePath) {
                Image(nsImage: nsImg)
                    .resizable()
                    .aspectRatio(contentMode: .fit)
                    .frame(maxHeight: 220)
                    .padding(10)
                Divider()
            }

            ScrollView {
                Text(client.previewText)
                    .font(.system(.caption, design: .monospaced))
                    .textSelection(.enabled)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .padding(12)
            }

            if !client.history.isEmpty {
                Divider()
                VStack(alignment: .leading, spacing: 6) {
                    Text("RECENT FILE EDITS")
                        .font(.caption2.weight(.bold))
                        .foregroundStyle(.secondary)
                    ForEach(client.history.prefix(5)) { h in
                        HStack {
                            Text("\(h.source): \(h.summary)")
                                .font(.caption2)
                                .lineLimit(1)
                            Spacer()
                            Button("Undo") {
                                client.undoEdit(editId: h.id, filePath: h.source)
                            }
                            .buttonStyle(.bordered)
                            .controlSize(.mini)
                        }
                    }
                }
                .padding(10)
            }
        }
        .background(Color.sidebarBg)
    }
}
