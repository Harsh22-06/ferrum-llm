import AppKit
import Foundation
import UniformTypeIdentifiers

enum EngineStatus: Equatable {
    case idle
    case starting(String)
    case ready
    case failed(String)
}

@MainActor
final class EngineClient: ObservableObject {
    @Published var models: [LocalModel] = []
    @Published var selectedModelPath: String?
    @Published var status: EngineStatus = .idle
    @Published var health: EngineHealth?
    @Published var lastTelemetry: Telemetry?
    @Published var sparkHistory: [Int] = []
    @Published var raceResult: RaceResult?
    @Published var isGenerating = false
    @Published var isRacing = false

    @Published var conversations: [Conversation] = [Conversation()]
    @Published var activeConversationID: UUID
    @Published var settings = InferenceSettings()

    private var serverProcess: Process?
    private var serverPort: UInt16 = 18420
    private var streamTask: Task<Void, Never>?
    private var bootTask: Task<Void, Never>?

    private var baseURL: URL {
        URL(string: "http://127.0.0.1:\(serverPort)")!
    }

    var apiEndpointURL: String {
        "http://127.0.0.1:\(serverPort)/v1"
    }

    var modelsDirectory: URL {
        let fm = FileManager.default
        let repoModels = fm.homeDirectoryForCurrentUser.appendingPathComponent("Downloads/ferrum-llm/models")
        if fm.fileExists(atPath: repoModels.path) {
            return repoModels
        }
        let appSupport = fm.urls(for: .applicationSupportDirectory, in: .userDomainMask).first!
        return appSupport.appendingPathComponent("Ferrum/models", isDirectory: true)
    }

    init() {
        let loaded = ConversationStore.load()
        self.conversations = loaded
        self.activeConversationID = loaded[0].id
        discoverModels()
        if let preferred = defaultModel(from: models) {
            selectedModelPath = preferred.path
            startModel(preferred)
        }
    }

    var activeConversationIndex: Int {
        conversations.firstIndex(where: { $0.id == activeConversationID }) ?? 0
    }

    var activeConversation: Conversation {
        conversations[activeConversationIndex]
    }

    var selectedModel: LocalModel? {
        models.first(where: { $0.path == selectedModelPath })
    }

    private func defaultModel(from list: [LocalModel]) -> LocalModel? {
        if let coder = list.first(where: { $0.name.lowercased().contains("3b") }) {
            return coder
        }
        return list.first
    }

    func discoverModels() {
        var searchDirs: [URL] = []
        let fm = FileManager.default
        let bundleURL = Bundle.main.bundleURL
        searchDirs.append(bundleURL.deletingLastPathComponent().appendingPathComponent("models"))
        searchDirs.append(bundleURL.deletingLastPathComponent().deletingLastPathComponent().appendingPathComponent("models"))
        searchDirs.append(URL(fileURLWithPath: fm.currentDirectoryPath).appendingPathComponent("models"))
        searchDirs.append(fm.homeDirectoryForCurrentUser.appendingPathComponent("Downloads/ferrum-llm/models"))
        searchDirs.append(modelsDirectory)

        var seen = Set<String>()
        var found: [LocalModel] = []

        for dir in searchDirs {
            guard let items = try? fm.contentsOfDirectory(
                at: dir,
                includingPropertiesForKeys: [.fileSizeKey],
                options: [.skipsHiddenFiles]
            ) else { continue }

            for url in items where url.pathExtension.lowercased() == "gguf" {
                let resolved = url.resolvingSymlinksInPath().path
                guard seen.insert(resolved).inserted else { continue }
                let attrs = try? url.resourceValues(forKeys: [.fileSizeKey])
                let size = Int64(attrs?.fileSize ?? 0)
                found.append(LocalModel(name: url.lastPathComponent, path: resolved, sizeBytes: size))
            }
        }

        found.sort { $0.name.localizedCaseInsensitiveCompare($1.name) == .orderedAscending }
        models = found
    }

    private func locateBinary() -> URL? {
        let fm = FileManager.default
        var candidates: [URL] = []
        if let res = Bundle.main.resourceURL {
            candidates.append(res.appendingPathComponent("ferrum-llm"))
        }
        let bundleParent = Bundle.main.bundleURL.deletingLastPathComponent()
        candidates.append(bundleParent.appendingPathComponent("target/release/ferrum-llm"))
        candidates.append(bundleParent.deletingLastPathComponent().appendingPathComponent("target/release/ferrum-llm"))
        candidates.append(URL(fileURLWithPath: fm.currentDirectoryPath).appendingPathComponent("target/release/ferrum-llm"))
        candidates.append(fm.homeDirectoryForCurrentUser.appendingPathComponent("Downloads/ferrum-llm/target/release/ferrum-llm"))

        return candidates.first { fm.isExecutableFile(atPath: $0.path) }
    }

    func addModelFromPanel() {
        let panel = NSOpenPanel()
        panel.title = "Open GGUF Model"
        panel.canChooseFiles = true
        panel.canChooseDirectories = false
        panel.allowsMultipleSelection = false
        if let ggufType = UTType(filenameExtension: "gguf") {
            panel.allowedContentTypes = [ggufType]
        }
        guard panel.runModal() == .OK, let url = panel.url else { return }
        let resolved = url.resolvingSymlinksInPath().path
        if !models.contains(where: { $0.path == resolved }) {
            let attrs = try? url.resourceValues(forKeys: [.fileSizeKey])
            let model = LocalModel(name: url.lastPathComponent, path: resolved, sizeBytes: Int64(attrs?.fileSize ?? 0))
            models.append(model)
            models.sort { $0.name.localizedCaseInsensitiveCompare($1.name) == .orderedAscending }
        }
        if let model = models.first(where: { $0.path == resolved }) {
            switchModel(to: model)
        }
    }

    func switchModel(to model: LocalModel) {
        guard model.path != selectedModelPath || status != .ready else { return }
        selectedModelPath = model.path
        startModel(model)
    }

    func restartCurrentModel() {
        guard let model = selectedModel else { return }
        startModel(model)
    }

    func startModel(_ model: LocalModel) {
        cancelGeneration()
        bootTask?.cancel()
        stopServerProcess()

        guard let binary = locateBinary() else {
            status = .failed("ferrum-llm binary not found")
            return
        }

        status = .starting(model.shortName)
        health = nil
        lastTelemetry = nil
        sparkHistory = []
        raceResult = nil

        let chosenPort = pickPort()
        serverPort = chosenPort

        let proc = Process()
        proc.executableURL = binary
        proc.arguments = [
            "--model", model.path,
            "--device", settings.device,
            "--ctx-len", String(settings.contextLength),
            "--serve",
            "--host", "127.0.0.1",
            "--port", String(chosenPort),
            "--max-draft-len", String(settings.maxDraftLen),
        ]
        proc.standardOutput = Pipe()
        proc.standardError = Pipe()

        do {
            try proc.run()
            serverProcess = proc
        } catch {
            status = .failed("Failed to launch engine: \(error.localizedDescription)")
            return
        }

        bootTask = Task { [weak self] in
            guard let self else { return }
            let deadline = Date().addingTimeInterval(45)
            while Date() < deadline {
                if Task.isCancelled { return }
                if let p = self.serverProcess, !p.isRunning {
                    self.status = .failed("Engine exited (status \(p.terminationStatus))")
                    return
                }
                if let h = await self.fetchHealth() {
                    self.health = h
                    if !self.settings.systemPromptCustomized {
                        self.settings.systemPrompt = InferenceSettings.defaultSystemPrompt(
                            for: h.model,
                            arch: h.arch
                        )
                    }
                    self.status = .ready
                    return
                }
                try? await Task.sleep(nanoseconds: 180_000_000)
            }
            if !Task.isCancelled {
                self.status = .failed("Timed out waiting for engine")
            }
        }
    }

    private func pickPort() -> UInt16 {
        let candidate = UInt16(18420 + Int.random(in: 0..<40))
        return candidate
    }

    private func stopServerProcess() {
        if let proc = serverProcess {
            if proc.isRunning {
                proc.terminate()
                proc.waitUntilExit()
            }
            serverProcess = nil
        }
    }

    func shutdown() {
        cancelGeneration()
        bootTask?.cancel()
        stopServerProcess()
    }

    func refreshHealth() async {
        if let h = await fetchHealth() {
            health = h
        }
    }

    private func fetchHealth() async -> EngineHealth? {
        let url = baseURL.appendingPathComponent("health")
        var req = URLRequest(url: url)
        req.timeoutInterval = 1.5
        guard let (data, resp) = try? await URLSession.shared.data(for: req),
              let http = resp as? HTTPURLResponse,
              http.statusCode == 200 else {
            return nil
        }
        return try? JSONDecoder().decode(EngineHealth.self, from: data)
    }

    func newConversation() {
        cancelGeneration()
        let conv = Conversation()
        conversations.insert(conv, at: 0)
        activeConversationID = conv.id
        sparkHistory = []
        persist()
        Task { await resetContext() }
    }

    func renameConversation(_ conv: Conversation, title: String) {
        let trimmed = title.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty,
              let idx = conversations.firstIndex(where: { $0.id == conv.id }) else { return }
        conversations[idx].title = trimmed
        persist()
    }

    func deleteConversation(_ conv: Conversation) {
        if conv.id == activeConversationID {
            cancelGeneration()
        }
        conversations.removeAll { $0.id == conv.id }
        if conversations.isEmpty {
            let fresh = Conversation()
            conversations.append(fresh)
            activeConversationID = fresh.id
        } else if !conversations.contains(where: { $0.id == activeConversationID }) {
            activeConversationID = conversations[0].id
        }
        persist()
    }

    func regenerateLastAssistant() {
        guard status == .ready, !isGenerating else { return }
        let idx = activeConversationIndex
        guard let last = conversations[idx].messages.last, last.role == .assistant else { return }
        conversations[idx].messages.removeLast()
        guard let userIdx = conversations[idx].messages.lastIndex(where: { $0.role == .user }) else { return }
        let userText = conversations[idx].messages[userIdx].rawText
        conversations[idx].messages.removeSubrange(userIdx...)
        sendMessage(text: userText, attachments: [])
    }

    func editMessage(id: UUID) -> String? {
        guard !isGenerating else { return nil }
        let idx = activeConversationIndex
        guard let mIdx = conversations[idx].messages.firstIndex(where: { $0.id == id }) else { return nil }
        let text = conversations[idx].messages[mIdx].rawText
        conversations[idx].messages.removeSubrange(mIdx...)
        persist()
        return text
    }

    private func persist() {
        ConversationStore.save(conversations)
    }

    func resetContext() async {
        cancelGeneration()
        sparkHistory = []
        lastTelemetry = nil
        raceResult = nil
        guard status == .ready else { return }
        var req = URLRequest(url: baseURL.appendingPathComponent("api/reset"))
        req.httpMethod = "POST"
        _ = try? await URLSession.shared.data(for: req)
        await refreshHealth()
    }

    func resetDefaultSystemPrompt() {
        settings.systemPromptCustomized = false
        if let h = health {
            settings.systemPrompt = InferenceSettings.defaultSystemPrompt(for: h.model, arch: h.arch)
        } else {
            settings.systemPrompt = "You are a helpful, concise assistant."
        }
    }

    func cancelGeneration() {
        streamTask?.cancel()
        streamTask = nil
        isGenerating = false
    }

    func sendMessage(text: String, attachments: [AttachedFile]) {
        guard status == .ready, !isGenerating else { return }

        var parts: [String] = []
        for file in attachments {
            let ext = (file.name as NSString).pathExtension
            parts.append("File `\(file.name)`:\n```\(ext)\n\(file.content)\n```")
        }
        let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
        if !trimmed.isEmpty {
            parts.append(trimmed)
        }
        let composed = parts.joined(separator: "\n\n")
        guard !composed.isEmpty else { return }

        let convIdx = activeConversationIndex
        if conversations[convIdx].messages.isEmpty {
            let preview = (trimmed.isEmpty ? (attachments.first?.name ?? "Chat") : trimmed)
                .replacingOccurrences(of: "\n", with: " ")
            conversations[convIdx].title = String(preview.prefix(36))
        }

        conversations[convIdx].messages.append(ChatMessage(role: .user, text: composed))
        var payloadMessages: [[String: String]] = []
        let sys = settings.systemPrompt.trimmingCharacters(in: .whitespacesAndNewlines)
        if !sys.isEmpty {
            payloadMessages.append(["role": "system", "content": sys])
        }
        for msg in conversations[convIdx].messages {
            payloadMessages.append(["role": msg.role.rawValue, "content": msg.rawText])
        }

        let assistantMsg = ChatMessage(role: .assistant)
        let assistantID = assistantMsg.id
        conversations[convIdx].messages.append(assistantMsg)

        sparkHistory = []
        isGenerating = true

        let bodyDict: [String: Any] = [
            "messages": payloadMessages,
            "stream": true,
            "ferrum_trace": true,
            "mode": settings.mode,
            "max_draft_len": settings.maxDraftLen,
            "max_tokens": settings.maxTokens,
            "temperature": settings.temperature,
            "top_k": 40,
            "top_p": 0.9,
        ]

        guard let bodyData = try? JSONSerialization.data(withJSONObject: bodyDict) else {
            isGenerating = false
            return
        }

        var req = URLRequest(url: baseURL.appendingPathComponent("v1/chat/completions"))
        req.httpMethod = "POST"
        req.setValue("application/json", forHTTPHeaderField: "Content-Type")
        req.httpBody = bodyData
        req.timeoutInterval = 300

        let convID = conversations[convIdx].id
        streamTask = Task { [weak self] in
            guard let self else { return }
            var lastStep = -1
            do {
                let (bytes, response) = try await URLSession.shared.bytes(for: req)
                if let http = response as? HTTPURLResponse, http.statusCode != 200 {
                    throw URLError(.badServerResponse)
                }

                for try await line in bytes.lines {
                    if Task.isCancelled { break }
                    guard line.hasPrefix("data: ") else { continue }
                    let raw = String(line.dropFirst(6)).trimmingCharacters(in: .whitespaces)
                    if raw == "[DONE]" { break }
                    guard let data = raw.data(using: .utf8),
                          let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else {
                        continue
                    }

                    if let choices = obj["choices"] as? [[String: Any]],
                       let delta = choices.first?["delta"] as? [String: Any],
                       let content = delta["content"] as? String,
                       !content.isEmpty {
                        var origin: TokenOrigin = .standard
                        var step = 0
                        var stepEmitted = 1
                        var stepDrafted = 0
                        if let f = obj["ferrum"] as? [String: Any] {
                            if let oStr = f["origin"] as? String, let parsed = TokenOrigin(rawValue: oStr) {
                                origin = parsed
                            }
                            step = f["step"] as? Int ?? 0
                            stepEmitted = f["step_emitted"] as? Int ?? 1
                            stepDrafted = f["step_drafted"] as? Int ?? 0
                        }

                        self.mutateMessage(convID: convID, msgID: assistantID) { msg in
                            msg.append(span: TokenSpan(
                                text: content,
                                origin: origin,
                                step: step,
                                stepEmitted: stepEmitted,
                                stepDrafted: stepDrafted
                            ))
                        }

                        if step > 0 && step != lastStep {
                            self.sparkHistory.append(stepEmitted)
                            if self.sparkHistory.count > 64 {
                                self.sparkHistory.removeFirst()
                            }
                            lastStep = step
                        }
                    }

                    if let telDict = obj["ferrum_telemetry"] as? [String: Any],
                       let telData = try? JSONSerialization.data(withJSONObject: telDict),
                       let tel = try? JSONDecoder().decode(Telemetry.self, from: telData) {
                        self.lastTelemetry = tel
                        self.mutateMessage(convID: convID, msgID: assistantID) { msg in
                            msg.telemetry = tel
                        }
                    }
                }
            } catch {
                if Task.isCancelled {
                    self.mutateMessage(convID: convID, msgID: assistantID) { msg in
                        msg.stopped = true
                    }
                } else {
                    self.mutateMessage(convID: convID, msgID: assistantID) { msg in
                        msg.errorText = error.localizedDescription
                    }
                }
            }

            if Task.isCancelled {
                self.mutateMessage(convID: convID, msgID: assistantID) { msg in
                    msg.stopped = true
                }
            }
            self.isGenerating = false
            self.streamTask = nil
            self.persist()
            await self.refreshHealth()
        }
    }

    func runRace(prompt: String?) async {
        guard status == .ready, !isGenerating, !isRacing else { return }
        isRacing = true
        defer { isRacing = false }

        var payload: [String: Any] = [
            "max_tokens": min(256, settings.maxTokens),
            "max_draft_len": settings.maxDraftLen,
            "system": settings.systemPrompt,
        ]
        if let p = prompt?.trimmingCharacters(in: .whitespacesAndNewlines), !p.isEmpty {
            payload["prompt"] = p
        }
        guard let body = try? JSONSerialization.data(withJSONObject: payload) else { return }

        var req = URLRequest(url: baseURL.appendingPathComponent("api/benchmark"))
        req.httpMethod = "POST"
        req.setValue("application/json", forHTTPHeaderField: "Content-Type")
        req.httpBody = body
        req.timeoutInterval = 300

        if let (data, resp) = try? await URLSession.shared.data(for: req),
           let http = resp as? HTTPURLResponse,
           http.statusCode == 200,
           let res = try? JSONDecoder().decode(RaceResult.self, from: data) {
            raceResult = res
            lastTelemetry = res.spec
            await refreshHealth()
        }
    }

    private func mutateMessage(convID: UUID, msgID: UUID, _ body: (inout ChatMessage) -> Void) {
        guard let cIdx = conversations.firstIndex(where: { $0.id == convID }),
              let mIdx = conversations[cIdx].messages.firstIndex(where: { $0.id == msgID }) else {
            return
        }
        body(&conversations[cIdx].messages[mIdx])
    }
}
